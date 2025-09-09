#!/usr/bin/env python3
"""
CRD_ECBS.py — Centralized Reservation + Distributed Execution (Clean Rebuild)

用法：
  python CRD_ECBS.py --map <path-to-json>

说明：
- 复用现有 PureECBS.py，不修改其内部；本文件是“胶水层”：
  中央(ECBS+SIPP) → 导出许可窗口(permit windows) → 车端在窗口内本地规划(V-Hybrid A* + 可选QP) → 窗内核验。
- 可视化优先使用 visualize.py 的 AdvancedVisualizer；若缺失则回退到内置 Matplotlib 渲染。
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any
import os
import sys
import time

# 尽量晚导入，以便 CLI 友好报错
try:
    from PureECBS import (
        EfficientSIPPSpaceTimeMap,
        VHybridSIPPPlanner,
        TheoreticallyCorrectECBS,
        TrajectoryOptimizer,
        Agent,
        VehicleState,
        PlanningMode,
        load_map_from_json,
    )
except Exception as e:
    # 在 __main__ 中会再次检查并给出更友好的错误信息
    _PUREECBS_IMPORT_ERR = e
    EfficientSIPPSpaceTimeMap = object  # type: ignore
    VHybridSIPPPlanner = object  # type: ignore
    TheoreticallyCorrectECBS = object  # type: ignore
    TrajectoryOptimizer = object  # type: ignore
    Agent = object  # type: ignore
    VehicleState = object  # type: ignore
    PlanningMode = object  # type: ignore
    def load_map_from_json(path: str):  # type: ignore
        raise e

# ===== 基本类型 =====
Cell = Tuple[int, int]
TimeInterval = Tuple[float, float]  # [tin, tout]

# ===== 许可窗口数据结构 =====
@dataclass
class PermitWindow:
    cell: Cell
    interval: TimeInterval     # 允许通行时间窗 [t_in, t_out]
    lease_until: float         # 租期（容忍抖动/通信延迟）

@dataclass
class PermitCertificate:
    agent_id: int
    windows: List[PermitWindow]
    version: int               # 全局版本（每次重分配+1）
    expire_at: float           # 证书整体过期时间

# ===== Permit 分配器：把 ECBS 解 → 窗口证书 =====
class PermitAllocator:
    def __init__(self, st_map: EfficientSIPPSpaceTimeMap, merge_epsilon: float = 1e-3):
        self.st_map = st_map
        self.merge_epsilon = merge_epsilon
        self._version = 0

    # 封装多种坐标→栅格映射的兜底策略
    def _to_grid(self, x: float, y: float) -> Cell:
        # 优先：PureECBS 内部可能暴露 world->grid 的接口
        for attr in ("world_to_grid", "to_grid", "_to_grid"):
            fn = getattr(self.st_map, attr, None)
            if callable(fn):
                try:
                    c = fn(x, y)
                    if isinstance(c, (list, tuple)) and len(c) == 2:
                        return int(c[0]), int(c[1])
                except Exception:
                    pass
        # 兜底：按分辨率换算
        res = getattr(self.st_map, "resolution", 1.0)
        return int(x / max(1e-9, res)), int(y / max(1e-9, res))

    def _extract_cell_windows(self, traj: List[VehicleState]) -> Dict[Cell, List[TimeInterval]]:
        if not traj:
            return {}
        traj_sorted = sorted(traj, key=lambda s: s.t)
        windows: Dict[Cell, List[TimeInterval]] = {}
        curr_cell: Optional[Cell] = None
        t_start: Optional[float] = None
        prev_t: Optional[float] = None
        for st in traj_sorted:
            c = self._to_grid(st.x, st.y)
            if curr_cell is None:
                curr_cell, t_start, prev_t = c, st.t, st.t
                continue
            if c == curr_cell and st.t >= (prev_t if prev_t is not None else st.t):
                prev_t = st.t
            else:
                if t_start is not None and prev_t is not None:
                    windows.setdefault(curr_cell, []).append((t_start, prev_t))
                curr_cell, t_start, prev_t = c, st.t, st.t
        if curr_cell is not None and t_start is not None and prev_t is not None:
            windows.setdefault(curr_cell, []).append((t_start, prev_t))

        # 合并同 cell 相邻/重叠窗口
        for cell, ivs in list(windows.items()):
            ivs.sort(key=lambda iv: iv[0])
            merged: List[TimeInterval] = []
            for iv in ivs:
                if not merged:
                    merged.append(iv)
                else:
                    a, b = merged[-1]
                    c0, d0 = iv
                    if c0 <= b + self.merge_epsilon:
                        merged[-1] = (a, max(b, d0))
                    else:
                        merged.append(iv)
            windows[cell] = merged
        return windows

    def assign_from_ecbs(self, ecbs_result: Dict[str, Any], lease: float = 1.0) -> Dict[int, PermitCertificate]:
        if not ecbs_result or not ecbs_result.get('success'):
            raise ValueError("ECBS 结果无效或未成功")
        solution: Dict[int, List[VehicleState]] = ecbs_result['solution']  # type: ignore

        self._version += 1
        certs: Dict[int, PermitCertificate] = {}
        # expire_at：取各车最晚到达近似 + lease；如无上界则用当前时间 + lease
        max_t = 0.0
        for traj in solution.values():
            if traj:
                max_t = max(max_t, getattr(traj[-1], 't', 0.0))
        expire_at = max_t + lease

        for aid, traj in solution.items():
            cell2ivs = self._extract_cell_windows(traj)
            windows: List[PermitWindow] = []
            for cell, ivs in cell2ivs.items():
                for (tin, tout) in ivs:
                    windows.append(PermitWindow(cell=cell, interval=(tin, tout), lease_until=tout + lease))
            certs[aid] = PermitCertificate(agent_id=aid, windows=windows, version=self._version, expire_at=expire_at)
        return certs

    def verify_within_windows(self, traj: List[VehicleState], cert: PermitCertificate, time_eps: float = 1e-6) -> bool:
        if not traj:
            return False
        cell2ivs: Dict[Cell, List[TimeInterval]] = {}
        for w in cert.windows:
            cell2ivs.setdefault(w.cell, []).append(w.interval)
        for ivs in cell2ivs.values():
            ivs.sort(key=lambda iv: iv[0])

        def in_any(ts: float, ivs: List[TimeInterval]) -> bool:
            # 二分：找 ts 所在或左邻区间
            lo, hi = 0, len(ivs)
            while lo < hi:
                mid = (lo + hi) // 2
                if ts < ivs[mid][0] - time_eps:
                    hi = mid
                else:
                    lo = mid + 1
            j = max(0, lo - 1)
            if 0 <= j < len(ivs):
                a, b = ivs[j]
                if a - time_eps <= ts <= b + time_eps:
                    return True
            return False

        for st in sorted(traj, key=lambda s: s.t):
            c = self._to_grid(st.x, st.y)
            ivs = cell2ivs.get(c, [])
            if not ivs or not in_any(st.t, ivs):
                return False
        return True

# ===== 车端执行：在窗口内本地规划 + 可选QP + 核验 =====
class LocalExecutor:
    def __init__(self, st_map: EfficientSIPPSpaceTimeMap, enable_qp: bool = True):
        self.st_map = st_map
        self.enable_qp = enable_qp
        self.optimizer = TrajectoryOptimizer() if enable_qp else None

    def _verify_then_optionally_qp(self, agent: Agent, traj: List[VehicleState], cert: PermitCertificate) -> Tuple[str, Optional[List[VehicleState]], Dict[str, Any]]:
        t0 = time.time()
        alloc = PermitAllocator(self.st_map)
        # 先核验中央/本地原轨迹
        if alloc.verify_within_windows(traj, cert):
            # 再尝试QP；若越窗则回退
            if self.optimizer is not None:
                opt_in = {agent.id: traj}
                try:
                    opt_out = self.optimizer.optimize_trajectories(opt_in)
                    traj_opt = opt_out.get(agent.id, traj)
                except Exception:
                    traj_opt = traj
                if alloc.verify_within_windows(traj_opt, cert):
                    return ("ACCEPT", traj_opt, {"stage": "verify+qp", "time": time.time()-t0})
                else:
                    return ("ACCEPT", traj, {"stage": "verify+qp_rollback", "time": time.time()-t0})
            else:
                return ("ACCEPT", traj, {"stage": "verify", "time": time.time()-t0})
        else:
            return ("VIOLATE", None, {"stage": "verify_fail", "time": time.time()-t0})

    def accept_ecbs_traj_first(self, agent: Agent, ecbs_traj: List[VehicleState], cert: PermitCertificate) -> Tuple[str, Optional[List[VehicleState]], Dict[str, Any]]:
        return self._verify_then_optionally_qp(agent, ecbs_traj, cert)

    def plan_under_windows(self, agent: Agent, cert: PermitCertificate, seed_planner: Optional[VHybridSIPPPlanner] = None) -> Tuple[str, Optional[List[VehicleState]], Dict[str, Any]]:
        t0 = time.time()
        planner = seed_planner or VHybridSIPPPlanner(self.st_map)
        try:
            result = planner.plan(agent, constraints=[])
        except Exception as e:
            return ("FAIL", None, {"stage": "ll_plan_exc", "err": str(e), "time": time.time()-t0})
        if result is None or not result.get('success'):
            return ("FAIL", None, {"stage": "ll_plan", "time": time.time()-t0})
        traj: List[VehicleState] = result['trajectory']  # type: ignore
        return self._verify_then_optionally_qp(agent, traj, cert)

# ===== 顶层一次性 CRD 运行 =====
@dataclass
class CRDResult:
    accepted: Dict[int, List[VehicleState]]
    violating: List[int]
    certificates: Dict[int, PermitCertificate]
    ecbs_info: Dict[str, Any]
    exec_stats: Dict[int, Dict[str, Any]]


def run_crd_once(space_time_map: EfficientSIPPSpaceTimeMap,
                 agents: List[Agent],
                 w: float = 1.5,
                 eps_LL: float = 1.0,
                 time_limit: Optional[float] = None,
                 lease: float = 1.0,
                 enable_qp: bool = True,
                 prefer_ecbs_traj: bool = True) -> CRDResult:
    t0 = time.time()

    # 1) 中央：ECBS+SIPP 求一次联合解
    lowlevel = VHybridSIPPPlanner(space_time_map, planning_mode=PlanningMode.ECBS, eps_ll=eps_LL)
    ecbs = TheoreticallyCorrectECBS(w=w, eps_ll=eps_LL)
    ecbs_res = ecbs.solve(agents=agents, lowlevel_planner=lowlevel, w=w, eps_ll=eps_LL, time_limit=time_limit)
    if ecbs_res is None or not ecbs_res.get('success'):
        raise RuntimeError("ECBS 未能产出成功解，CRD 无法生成证书。")

    # 2) 导出窗口证书
    allocator = PermitAllocator(space_time_map)
    certs = allocator.assign_from_ecbs(ecbs_res, lease=lease)

    # 3) 车端：在窗口内本地执行（可并行；此处串行）
    executor = LocalExecutor(space_time_map, enable_qp=enable_qp)
    accepted: Dict[int, List[VehicleState]] = {}
    violating: List[int] = []
    exec_stats: Dict[int, Dict[str, Any]] = {}
    solution: Dict[int, List[VehicleState]] = ecbs_res['solution']  # type: ignore

    for ag in agents:
        cert = certs[ag.id]
        if prefer_ecbs_traj and ag.id in solution:
            flag, traj, stats = executor.accept_ecbs_traj_first(ag, solution[ag.id], cert)
            if flag in ("VIOLATE", "FAIL"):
                flag, traj, stats = executor.plan_under_windows(ag, cert, seed_planner=lowlevel)
        else:
            flag, traj, stats = executor.plan_under_windows(ag, cert, seed_planner=lowlevel)
        exec_stats[ag.id] = stats
        if flag == "ACCEPT" and traj is not None:
            accepted[ag.id] = traj
        else:
            violating.append(ag.id)

    ecbs_info = {
        'time': ecbs_res.get('time', None),
        'upper_bound': ecbs_res.get('upper_bound', None),
        'lower_bound': ecbs_res.get('lower_bound', None),
        'w': w,
        'eps_LL': eps_LL,
        'solve_walltime': time.time() - t0,
        'version': next(iter(certs.values())).version if certs else 0,
    }

    return CRDResult(
        accepted=accepted,
        violating=violating,
        certificates=certs,
        ecbs_info=ecbs_info,
        exec_stats=exec_stats,
    )

# ===== 内置可视化（回退） =====
from typing import Iterable as _Iterable  # noqa: F401

def _interp_state(traj: List[VehicleState], t: float) -> Tuple[float, float, float]:
    if not traj:
        return 0.0, 0.0, 0.0
    if t <= traj[0].t:
        s = traj[0]; return s.x, s.y, getattr(s, 'theta', 0.0)
    if t >= traj[-1].t:
        s = traj[-1]; return s.x, s.y, getattr(s, 'theta', 0.0)
    lo, hi = 0, len(traj)-1
    while lo+1 < hi:
        mid = (lo+hi)//2
        if traj[mid].t <= t:
            lo = mid
        else:
            hi = mid
    s0, s1 = traj[lo], traj[hi]
    dt = (t - s0.t) / max(1e-9, (s1.t - s0.t))
    x = s0.x + (s1.x - s0.x) * dt
    y = s0.y + (s1.y - s0.y) * dt
    th0 = getattr(s0, 'theta', 0.0); th1 = getattr(s1, 'theta', 0.0)
    th = th0 + (th1 - th0) * dt
    return x, y, th


def save_mp4(space_time_map: EfficientSIPPSpaceTimeMap, accepted: Dict[int, List[VehicleState]], out_path: str, fps: int = 15, vehicle_size: Tuple[float,float]=(2.0,1.0)) -> bool:
    if not accepted:
        print("⚠️ 无可视化轨迹，跳过保存MP4。")
        return False
    try:
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches
        from matplotlib import animation
        from matplotlib.transforms import Affine2D
    except Exception as e:
        print("⚠️ 缺少 matplotlib，无法导出MP4：", e)
        return False

    grid = getattr(space_time_map, 'grid', None)
    W = getattr(space_time_map, 'W', None) or (len(grid[0]) if grid else 100)
    H = getattr(space_time_map, 'H', None) or (len(grid) if grid else 100)

    max_t = 0.0
    for traj in accepted.values():
        if traj: max_t = max(max_t, traj[-1].t)
    duration = max_t
    frames = max(1, int(duration * fps) + 1)
    dt = duration / max(1, frames-1)

    import math
    fig, ax = plt.subplots(figsize=(min(12, W/8), min(12, H/8)))
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect('equal')
    ax.set_title('CRD Trajectories')
    ax.set_xlabel('x'); ax.set_ylabel('y')

    if grid is not None:
        for i, row in enumerate(grid):
            for j, cell in enumerate(row):
                if cell == 1:
                    ax.add_patch(patches.Rectangle((j, H-1-i), 1, 1, facecolor='black', alpha=0.8))

    for aid, traj in accepted.items():
        xs = [s.x for s in traj]; ys = [s.y for s in traj]
        ax.plot(xs, ys, linewidth=1.0, alpha=0.6)

    w,h = vehicle_size
    agents_rects: Dict[int, patches.Rectangle] = {}
    for aid, traj in accepted.items():
        if not traj: continue
        x0, y0, th0 = _interp_state(traj, 0.0)
        rect = patches.Rectangle((x0 - w/2, y0 - h/2), w, h, fill=True, alpha=0.9)
        rect.set_transform(Affine2D().rotate_around(x0, y0, th0) + ax.transData)
        ax.add_patch(rect)
        agents_rects[aid] = rect

    def update(k):
        t = k * dt
        for aid, traj in accepted.items():
            if not traj: continue
            x,y,th = _interp_state(traj, t)
            rect = agents_rects[aid]
            rect.set_xy((x - w/2, y - h/2))
            rect.set_transform(Affine2D().rotate_around(x, y, th) + ax.transData)
        return tuple(agents_rects.values())

    from matplotlib import animation as _anim
    anim = _anim.FuncAnimation(fig, update, frames=frames, interval=1000/fps, blit=True)

    try:
        Writer = _anim.writers['ffmpeg']
        writer = Writer(fps=fps, bitrate=2400)
        anim.save(out_path, writer=writer)
        print(f"🎬 已保存 MP4: {out_path}")
        import matplotlib.pyplot as plt
        plt.close(fig)
        return True
    except Exception as e:
        print("⚠️ ffmpeg 保存失败，尝试 GIF：", e)
        try:
            Writer = _anim.PillowWriter
            gif_path = os.path.splitext(out_path)[0] + '.gif'
            anim.save(gif_path, writer=Writer(fps=fps))
            print(f"🎬 已保存 GIF: {gif_path}")
            import matplotlib.pyplot as plt
            plt.close(fig)
            return True
        except Exception as e2:
            print("❌ 无法导出动画：", e2)
            import matplotlib.pyplot as plt
            plt.close(fig)
            return False

# ===== CLI =====
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run a single CRD (centralized reservation + distributed execution) round on a JSON map.")
    parser.add_argument("--map", required=True, help="Path to map JSON (same format as PureECBS.py)")
    parser.add_argument("--w", type=float, default=1.5, help="ECBS inflation factor w")
    parser.add_argument("--eps_ll", type=float, default=1.0, help="Low-level epsilon (ε_LL)")
    parser.add_argument("--lease", type=float, default=1.0, help="Permit window lease extension (s)")
    parser.add_argument("--no-qp", action="store_true", help="Disable QP smoothing at local side")
    parser.add_argument("--no-prefer-ecbs", action="store_true", help="Do not reuse ECBS trajectory first (for debugging)")
    parser.add_argument("--fps", type=int, default=15, help="FPS for animation export")
    parser.add_argument("--out", type=str, default="crd_out.gif", help="Output animation filename (default: crd_out.gif; .mp4 requires ffmpeg)")
    parser.add_argument("--no-save", action="store_true", help="Do not save animation (override default)")
    args = parser.parse_args()

    # 处理 PureECBS 导入错误
    if '._PUREECBS_IMPORT_ERR' in globals() and _PUREECBS_IMPORT_ERR is not None:  # type: ignore
        print("❌ 无法导入 PureECBS.py：", _PUREECBS_IMPORT_ERR)
        sys.exit(1)

    if not os.path.exists(args.map):
        print(f"❌ 地图文件不存在: {args.map}")
        sys.exit(1)

    # 加载地图（与 PureECBS 相同 JSON 格式）
    try:
        st_map, agents = load_map_from_json(args.map)
    except Exception as e:
        print("❌ 加载地图失败:", e)
        sys.exit(1)

    print(f"🗺️  地图加载完成；智能体数量: {len(agents)}")

    # 跑一轮 CRD
    try:
        res = run_crd_once(
            space_time_map=st_map,
            agents=agents,
            w=args.w,
            eps_LL=args.eps_ll,
            lease=args.lease,
            enable_qp=(not args.no_qp),
            prefer_ecbs_traj=(not args.no_prefer_ecbs),
        )
    except Exception as e:
        print("❌ CRD 执行失败:", e)
        sys.exit(2)

    # 简要报告
    print("================ CRD 结果 ================")
    print(f"✔️  接受轨迹车辆数: {len(res.accepted)} / {len(agents)}")
    print(f"⚠️  违约/失败车辆: {res.violating}")
    print("----------------------------------------")
    ub = res.ecbs_info.get('upper_bound')
    lb = res.ecbs_info.get('lower_bound')
    print(f"ECBS 信息: w={res.ecbs_info.get('w')}  ε_LL={res.ecbs_info.get('eps_LL')}  LB={lb}  UB={ub}")
    print(f"ECBS 用时: {res.ecbs_info.get('time')} s  整体墙钟: {res.ecbs_info.get('solve_walltime'):.3f} s  版本: {res.ecbs_info.get('version')}")

    # 每车简表（只展示前 5 台）
    shown = 0
    for aid, traj in sorted(res.accepted.items())[:5]:
        if not traj:
            continue
        t0, t1 = traj[0].t, traj[-1].t
        print(f"  - Agent {aid}: states={len(traj)}  t:[{t0:.2f} → {t1:.2f}]  Δt={t1 - t0:.2f}")
        shown += 1
    if len(res.accepted) > shown:
        print(f"  ... 其余 {len(res.accepted) - shown} 台略")

    # 可视化导出（默认开启）
    if not args.no_save and len(res.accepted) > 0:
        # 优先 visualize.py
        try:
            from visualize import AdvancedVisualizer
            viz = AdvancedVisualizer(figsize=(15, 10))
            png_path = os.path.splitext(args.out)[0] + ".png"
            try:
                viz.visualize_solution(solution=res.accepted, space_time_map=st_map, title="CRD 接受轨迹（静态）", save_path=png_path)
            except Exception as e_static:
                print("⚠️ 静态图保存失败：", e_static)
            try:
                viz.animate_solution(solution=res.accepted, space_time_map=st_map, title="CRD 动画", save_path=args.out, fps=args.fps)
                print(f"🎬 已保存动画: {args.out}")
            except Exception as e_anim:
                print("⚠️ 使用 visualize.py 动画导出失败：", e_anim)
                # 若指定 .mp4，尝试回退到内置 MP4 渲染
                root, ext = os.path.splitext(args.out)
                if ext.lower() == ".mp4":
                    ok = save_mp4(st_map, res.accepted, out_path=args.out, fps=args.fps)
                    if not ok:
                        print("⚠️ MP4 回退导出未成功，可检查是否安装 ffmpeg/matplotlib。")
        except Exception as _viz_e:
            # 回退到内置渲染
            print("⚠️ 未能导入 visualize.AdvancedVisualizer：", _viz_e)
            ok = save_mp4(st_map, res.accepted, out_path=args.out, fps=args.fps)
            if not ok:
                print("⚠️ MP4 导出未成功，可检查是否安装 ffmpeg 或 matplotlib。")

    # 退出码：仅当 0 台接受且有车辆时，视为失败
    if len(agents) > 0 and len(res.accepted) == 0:
        sys.exit(3)
    sys.exit(0)
