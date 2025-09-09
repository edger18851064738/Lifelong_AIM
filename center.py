# center.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Center Coordinator for CRD-ECBS
================================

本模块实现“集中式协调 + 分布式执行”的**集中式**一侧：
- 以 ECBS(w)（低层 V-Hybrid+SIPP）做集中求解；
- 将联合解“窗口化”为 Permit Windows，并发放**版本化证书**；
- 支持证书续租（lease renew）、撤销（revoke），并提供冲突检测与在窗核验工具；
- 通过 PureECBS.load_map_from_json 兼容多种地图JSON格式（grid/agents/point_pairs/...）。

数学正确性提要（用于论文撰写）：
命题A（窗口化可行性保持）：
  若 {P_i} 为 ECBS(w) 的联合无冲突解，按“(cell,[t_in,t_out])”逐格提取时间窗并合并，
  则任意车辆 i 的执行轨迹 P'_i 若满足 ∀(x,y,t)∈P'_i ：(cell(x,y), t) 落在该 cell 的许可窗口，
  则 {P'_i} 仍无 inter-agent 冲突（对 vertex/edge/follow 三类）。
  证明要点：窗口由 {P_i} 占用时段的子集构成，互斥性在子集上保持；边/跟驰冲突由两端窗口
  与最短飞行时间共同限制，故不引入新冲突。

命题B（w-次优界不劣化）：
  集中求解的 w-次优上界来自 ECBS；执行侧若仅做“保持在窗”的QP平滑，不改变“在窗性”，
  不破坏集中端对联合代价的上界声明。
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any, Set
import time
import bisect
import argparse
import os
import json

# ========= 依赖：与 PureECBS.py 对齐 =========
try:
    from PureECBS import (
        EfficientSIPPSpaceTimeMap,
        VHybridSIPPPlanner,
        TheoreticallyCorrectECBS,
        StrictConflictDetector,
        TrajectoryOptimizer,
        Agent, VehicleState, Interval,
        PlanningMode,
        load_map_from_json,      # ✅ 使用你现有的统一地图加载器（兼容多格式）
    )
except Exception as e:
    raise ImportError(
        f"[center.py] 需要 PureECBS.py（放在同目录或PYTHONPATH可见）。导入失败：{e}"
    )

Cell = Tuple[int, int]
TimeInterval = Tuple[float, float]


# ---------------------------------------------------------------------
# 数据契约：证书与请求/响应
# ---------------------------------------------------------------------

@dataclass
class PermitWindow:
    """许可窗口（格-时）
    cell: (gx,gy) —— 栅格坐标（与 EfficientSIPPSpaceTimeMap._to_grid 对齐）
    interval: (t_in, t_out)
    lease_until: float —— 此段窗口的租约到期（通常为 t_out + lease）
    """
    cell: Cell
    interval: TimeInterval
    lease_until: float


@dataclass
class PermitCertificate:
    """车辆的窗口证书（版本化）"""
    agent_id: int
    windows: List[PermitWindow]
    version: int
    expire_at: float  # 整体证书过期时刻（通常取 max_arrival + lease）


@dataclass
class PlanRequest:
    """集中求解请求"""
    agents: List[Agent]
    time_limit: Optional[float] = None
    w: float = 1.5
    eps_ll: float = 1.0
    lease: float = 1.0
    prefer_qp: bool = False  # 可选：中心端先做QP（通常交给车端）


@dataclass
class PlanResponse:
    success: bool
    version: int = 0
    solution: Optional[Dict[int, List[VehicleState]]] = None
    certificates: Optional[Dict[int, PermitCertificate]] = None
    lower_bound: float = 0.0
    upper_bound: float = 0.0
    time_cost: float = 0.0
    stats: Optional[Dict[str, Any]] = None
    message: str = ""


@dataclass
class LeaseRenewRequest:
    """续租（扩窗/延长证书）请求"""
    agent_id: int
    using_cert_version: int
    need_cells: Optional[List[Cell]] = None  # 预留：仅续某些cell
    delta_t: float = 0.0                     # 简化：统一延长租期
    eta: Optional[float] = None              # 预留：未来到达预测


@dataclass
class LeaseRenewResponse:
    granted: bool
    version: int
    new_windows: Optional[List[PermitWindow]] = None
    expire_at: Optional[float] = None
    message: str = ""


@dataclass
class ViolationReport:
    """越窗/执行失败等违例上报"""
    agent_id: int
    using_cert_version: int
    reason: str
    t: float
    where: Optional[Cell] = None


# ---------------------------------------------------------------------
# 内部：窗口生成与核验
# ---------------------------------------------------------------------

class _WindowBuilder:
    """把联合解轨迹 -> (cell, [t_in, t_out]) 集合，并合并相邻/重叠窗口。"""

    def __init__(self, st_map: EfficientSIPPSpaceTimeMap, merge_epsilon: float = 1e-7):
        self.st_map = st_map
        self.merge_epsilon = merge_epsilon

    def _to_grid(self, x: float, y: float) -> Cell:
        return self.st_map._to_grid(x, y)

    def _extract_cell_windows(self, traj: List[VehicleState]) -> Dict[Cell, List[TimeInterval]]:
        """将时间有序轨迹分段为“在某cell内的停留时间段”，并合并重叠/相邻段。"""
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
                # 关闭上一段
                if curr_cell is not None and t_start is not None and prev_t is not None:
                    windows.setdefault(curr_cell, []).append((t_start, prev_t))
                # 开启新区段
                curr_cell, t_start, prev_t = c, st.t, st.t

        # 收尾
        if curr_cell is not None and t_start is not None and prev_t is not None:
            windows.setdefault(curr_cell, []).append((t_start, prev_t))

        # 合并相邻/重叠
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

    def build_certificates(self,
                           solution: Dict[int, List[VehicleState]],
                           lease: float,
                           version: int) -> Dict[int, PermitCertificate]:
        """从联合解生成每车证书；expire_at = (最晚到达) + lease"""
        max_t = 0.0
        for traj in solution.values():
            if traj:
                max_t = max(max_t, getattr(traj[-1], 't', 0.0))
        expire_at = max_t + lease

        certs: Dict[int, PermitCertificate] = {}
        for aid, traj in solution.items():
            cell2ivs = self._extract_cell_windows(traj)
            windows: List[PermitWindow] = []
            for cell, ivs in cell2ivs.items():
                for (tin, tout) in ivs:
                    windows.append(PermitWindow(cell=cell,
                                                interval=(tin, tout),
                                                lease_until=tout + lease))
            certs[aid] = PermitCertificate(agent_id=aid,
                                           windows=windows,
                                           version=version,
                                           expire_at=expire_at)
        return certs

    @staticmethod
    def verify_in_cert(a_traj: List[VehicleState],
                       cert: PermitCertificate,
                       st_map: EfficientSIPPSpaceTimeMap,
                       time_eps: float = 1e-6) -> bool:
        """工程化核验（命题A）：轨迹每点映射到格-时，二分检查是否落在证书窗口内。"""
        if not a_traj:
            return True

        # cell -> sorted intervals
        cell2ivs: Dict[Cell, List[TimeInterval]] = {}
        for w in cert.windows:
            cell2ivs.setdefault(w.cell, []).append(w.interval)
        for ivs in cell2ivs.values():
            ivs.sort(key=lambda iv: iv[0])

        def in_any(ts: float, ivs_: List[TimeInterval]) -> bool:
            lo, hi = 0, len(ivs_)
            while lo < hi:
                mid = (lo + hi) // 2
                if ts < ivs_[mid][0] - time_eps:
                    hi = mid
                else:
                    lo = mid + 1
            j = max(0, lo - 1)
            if 0 <= j < len(ivs_):
                a, b = ivs_[j]
                if a - time_eps <= ts <= b + time_eps:
                    return True
            return False

        a_traj_sorted = sorted(a_traj, key=lambda s: s.t)
        for st in a_traj_sorted:
            cell = st_map._to_grid(st.x, st.y)
            ivs = cell2ivs.get(cell, [])
            if not ivs or not in_any(st.t, ivs):
                return False
        return True


# ---------------------------------------------------------------------
# 资源管理器与协调器
# ---------------------------------------------------------------------

class ResourceManager:
    """维护证书版本、联合解，以及（可选）动态占用登记。"""

    def __init__(self, st_map: EfficientSIPPSpaceTimeMap, lease: float = 1.0):
        self.st_map = st_map
        self.lease = lease
        self._version = 0
        self._last_solution: Dict[int, List[VehicleState]] = {}
        self._cert_by_agent: Dict[int, PermitCertificate] = {}
        self._conflict_detector = StrictConflictDetector()
        self._window_builder = _WindowBuilder(st_map)
        self._dynamic_registered: Set[int] = set()

    @property
    def version(self) -> int:
        return self._version

    @property
    def certificates(self) -> Dict[int, PermitCertificate]:
        return self._cert_by_agent

    def _register_dynamic_occupancy(self):
        """将当前解登记进地图（若 PureECBS 提供增量登记接口则复用）。"""
        for aid, traj in self._last_solution.items():
            try:
                # PureECBS.EfficientSIPPSpaceTimeMap.add_agent_trajectory 会先移除旧占用再添加新占用
                self.st_map.add_agent_trajectory(aid, traj, safety_radius=3.0)
                self._dynamic_registered.add(aid)
            except Exception:
                # 若底图未实现动态登记，忽略即可（不影响核心算法）
                pass

    def update_from_solution(self, solution: Dict[int, List[VehicleState]]) -> Dict[int, PermitCertificate]:
        """刷新证书与版本（原子递增）"""
        self._version += 1
        self._last_solution = solution
        certs = self._window_builder.build_certificates(solution, lease=self.lease, version=self._version)
        self._cert_by_agent = certs
        self._register_dynamic_occupancy()
        return certs

    def renew_windows(self, req: LeaseRenewRequest) -> LeaseRenewResponse:
        """最小可用版本：直接对该 agent 的所有窗口 lease_until 与整体 expire_at 延长 delta_t。"""
        cert = self._cert_by_agent.get(req.agent_id)
        if not cert:
            return LeaseRenewResponse(granted=False, version=self._version, message="no certificate")

        if req.using_cert_version != cert.version:
            # 版本落后，先让车端切换
            return LeaseRenewResponse(granted=False, version=cert.version,
                                      message="stale version; upgrade first")

        dt = max(0.0, float(req.delta_t or 0.0))
        if dt <= 1e-9:
            return LeaseRenewResponse(granted=True, version=cert.version,
                                      new_windows=cert.windows, expire_at=cert.expire_at)

        new_ws: List[PermitWindow] = [
            PermitWindow(cell=w.cell, interval=w.interval, lease_until=w.lease_until + dt)
            for w in cert.windows
        ]
        new_cert = PermitCertificate(agent_id=cert.agent_id,
                                     windows=new_ws,
                                     version=cert.version,            # 纯扩租不提升版本
                                     expire_at=cert.expire_at + dt)
        self._cert_by_agent[req.agent_id] = new_cert
        return LeaseRenewResponse(granted=True, version=new_cert.version,
                                  new_windows=new_ws, expire_at=new_cert.expire_at)


class Coordinator:
    """集中式协调器：对外 API"""

    def __init__(self,
                 st_map: EfficientSIPPSpaceTimeMap,
                 w: float = 1.5,
                 eps_ll: float = 1.0,
                 lease: float = 1.0):
        self.st_map = st_map
        self.w = w
        self.eps_ll = eps_ll
        self.lease = lease

        self.lowlevel = VHybridSIPPPlanner(st_map, planning_mode=PlanningMode.ECBS, eps_ll=eps_ll)
        
        self.ecbs = TheoreticallyCorrectECBS(w=w, eps_ll=eps_ll)
        self.rm = ResourceManager(st_map, lease=lease)
        self._optimizer = TrajectoryOptimizer()  # 可选：中心端QP

    # -------------------- 公开 API --------------------

    def post_plan(self, request: PlanRequest) -> PlanResponse:
        """联合/重规划（当前默认：全量重规划，保证一致性）"""
        t0 = time.time()

        res = self.ecbs.solve(
            agents=request.agents,
            lowlevel_planner=self.lowlevel,
            w=request.w, eps_ll=request.eps_ll,
            time_limit=request.time_limit
        )
        if not res or not res.get('success'):
            return PlanResponse(success=False, message="ECBS solve failed")

        solution: Dict[int, List[VehicleState]] = res['solution']  # type: ignore

        # （可选）中心端先做 QP，再窗口化（通常关闭）
        if request.prefer_qp:
            try:
                solution = self._optimizer.optimize_trajectories(solution)
            except Exception:
                pass

        certs = self.rm.update_from_solution(solution)
        time_cost = time.time() - t0
        return PlanResponse(
            success=True,
            version=self.rm.version,
            solution=solution,
            certificates=certs,
            lower_bound=float(res.get('lower_bound', 0.0)),
            upper_bound=float(res.get('upper_bound', 0.0)),
            time_cost=time_cost,
            stats=res.get('stats', {}),
            message=f"ECBS ok: n_agents={len(solution)}"
        )

    def post_lease_renew(self, req: LeaseRenewRequest) -> LeaseRenewResponse:
        """续租（最小实现：时间扩展；更复杂策略可触发局部重规划）"""
        return self.rm.renew_windows(req)

    def post_violation(self, report: ViolationReport) -> Dict[str, Any]:
        """收到越窗/失败上报。策略：记录并建议全量重规划（或将来改为局部重规划）。"""
        return {"ack": True, "suggest_replan": True, "reason": report.reason, "version": self.rm.version}

    def get_bulletin(self) -> Dict[str, Any]:
        """中心公告：当前版本、证书数量等"""
        return {"version": self.rm.version, "n_certs": len(self.rm.certificates)}

    # -------------------- 校验与分析工具 --------------------

    def verify_all_in_window(self, solution: Optional[Dict[int, List[VehicleState]]] = None,
                             time_eps: float = 1e-6) -> bool:
        """对一个（可能QP后）的解进行“在窗”验证（命题A 工程化形式）"""
        sol = solution if solution is not None else self.rm._last_solution
        if not sol:
            return True
        for aid, traj in sol.items():
            cert = self.rm.certificates.get(aid)
            if not cert:
                return False
            ok = _WindowBuilder.verify_in_cert(traj, cert, self.st_map, time_eps=time_eps)
            if not ok:
                return False
        return True

    def detect_conflicts(self, solution: Optional[Dict[int, List[VehicleState]]] = None) -> List[Any]:
        """调用严格冲突检测器（vertex/edge/follow）"""
        sol = solution if solution is not None else self.rm._last_solution
        if not sol:
            return []
        return self.rm._conflict_detector.detect_all_conflicts(sol)


# ---------------------------------------------------------------------
# CLI 演示：统一从 PureECBS.load_map_from_json 载图 + 集中求解 + 发证书
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="CRD-ECBS Coordinator (center)")
    parser.add_argument("map", help="地图JSON路径（兼容 grid/agents/points 等多种格式）")
    parser.add_argument("--w", type=float, default=1.5, help="ECBS 次优因子 w")
    parser.add_argument("--eps_ll", type=float, default=1.0, help="低层 ε_LL")
    parser.add_argument("--lease", type=float, default=1.0, help="窗口租期（秒）")
    parser.add_argument("--time_limit", type=float, default=60.0, help="ECBS 求解时间上限")
    parser.add_argument("--prefer_qp", action="store_true", help="中心端先做QP平滑（通常关闭）")
    args = parser.parse_args()

    if not os.path.exists(args.map):
        raise FileNotFoundError(f"地图文件不存在：{args.map}")

    # ✅ 统一地图加载器（来自 PureECBS.py）
    st_map, agents = load_map_from_json(args.map)

    # 构建协调器并集中求解
    center = Coordinator(st_map, w=args.w, eps_ll=args.eps_ll, lease=args.lease)
    resp = center.post_plan(PlanRequest(
        agents=agents, time_limit=args.time_limit, w=args.w, eps_ll=args.eps_ll,
        lease=args.lease, prefer_qp=args.prefer_qp
    ))

    # 打印摘要
    print("\n=================== CRD-ECBS 中心端结果 ===================")
    print(f"success: {resp.success}  version: {resp.version}")
    print(f"LB: {resp.lower_bound:.3f}  UB: {resp.upper_bound:.3f}  time: {resp.time_cost:.3f}s")
    if not resp.success:
        print(f"message: {resp.message}")
        return

    # 在窗核验与冲突检查（可用于回归与单元测试）
    ok_in_window = center.verify_all_in_window(resp.solution)
    print(f"in-window verify: {ok_in_window}")
    conflicts = center.detect_conflicts(resp.solution)
    print(f"detected conflicts: {len(conflicts)}")

    # 打印每车窗口数量（便于现场检查）
    n_certs = 0
    for aid, cert in (resp.certificates or {}).items():
        print(f"agent {aid}: windows={len(cert.windows)}  cert_version={cert.version}  expire_at={cert.expire_at:.3f}")
        n_certs += 1
    print(f"total certificates: {n_certs}")
    print("===========================================================\n")


if __name__ == "__main__":
    main()