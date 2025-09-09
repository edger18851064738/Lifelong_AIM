#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
R2_demo.py — Lifelong ECBS（固定心跳）+ V-HybridA* 低层 + 规划后QP轨迹优化 + 2×1矩形可视化
- 首轮按传送点数陆续进车
- 常态：每隔 5–7（随机）心跳进 1 台车
- 并发上限：默认 1.5 × 传送点数（可配）
- 轨迹：PureECBS.ECBS -> （默认）PureECBS.TrajectoryOptimizer(QP) 平滑 -> 重算朝向
"""

from __future__ import annotations
import argparse, json, math, random, time, heapq, os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import cvxpy 
# ========== 引入 PureECBS 的核心组件 ==========
from PureECBS import (
    EfficientSIPPSpaceTimeMap,
    VHybridSIPPPlanner,            # 低层: V-Hybrid A* + SIPP（理论修正版）
    TheoreticallyCorrectECBS,
    Agent, Node, VehicleState, PlanningMode,
)

# QP 轨迹优化器（可选：若 cvxpy 可用即启）
try:
    from PureECBS import TrajectoryOptimizer as _TrajectoryOptimizer
    HAS_QP = True
except Exception:
    _TrajectoryOptimizer = None  # type: ignore
    HAS_QP = False

# 可选窗口验收的冲突检测器（本文件不强依赖）
try:
    from PureECBS import StrictConflictDetector as _StrictConflictDetector
    HAS_DETECTOR = True
except Exception:
    _StrictConflictDetector = None  # type: ignore
    HAS_DETECTOR = False

# ========== 可视化 ==========
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.animation import FuncAnimation
    from matplotlib import transforms as mtransforms
    import numpy as np
    HAS_VIZ = True
except Exception:
    HAS_VIZ = False
    np = None  # type: ignore


# =========================== 配置 ===========================

@dataclass
class Config:
    # ECBS / 低层
    w: float = 1.5
    eps_ll: float = 1.0
    time_limit: float = 300.0

    # 仿真范围
    sim_end: float = 500.0
    seed: int = 0

    # 首轮入场
    spawn_initial:int = 4     # None=所有 portals
    spawn_interval: float = 0.2              # 首轮抖动（秒）

    # 常态流量：每隔 5–7 心跳随机进 1 台车（若未达并发上限且未触发停止）
    interval_spawn_min_ticks: int = 5
    interval_spawn_max_ticks: int = 7

    # 目标与停止条件（默认：累计“到达数”达 10 停止）
    target_total_vehicles: int = 15

    # 到达后是否补车与延迟（沿原入口补 1 台）
    respawn_delay: float = 0.01

    # 固定心跳（RHCR风格）
    keepalive_H: float = 1.0
    force_replan_every: int = 3

    # 温启动窗口复用（可选）
    reuse_window: float = 2.0                # 0=关闭；>0 检查 [t, t+W] 可否复用旧解
    potential_p: float = 0.5                 # 窗口潜势阈值（0~1 比例，>=1 绝对数量）

    # 并发上限；None=按 1.5×portals 自动设置
    max_active_vehicles: int = 5

    # QP 轨迹优化
    use_qp_opt: bool = True                  # 默认开启（若 cvxpy 可用）
    recalc_theta_after_qp: bool = True       # 优化后按轨迹切向重算朝向

    # 可视化
    animate: bool = True 
    playback: float = 6.0
    tail_seconds: float = 5.0
    future_preview: float = 3.0              # 预览未来规划片段（秒）；0=不画

    # 车辆绘制：2×1 矩形（网格单位：长×宽）
    rect_length: float = 2.0
    rect_width: float = 1.0
    rect_edge_alpha: float = 0.95
    rect_face_alpha: float = 0.85

    # 输出
    out_video: str = "r2_lifelong.mp4"
    dpi: int = 160
    bitrate: int = 1800


# =========================== 基础结构 ===========================

@dataclass
class Portal:
    id: int
    x: int
    y: int
    theta: float = 0.0


@dataclass(order=True)
class ScheduledSpawn:
    time: float
    portal_id: int = field(compare=False)


@dataclass(order=True)
class ScheduledArrival:
    time: float
    agent_id: int = field(compare=False)
    portal_id: int = field(compare=False)
    plan_seq: int = field(compare=False)


class GridMap:
    """静态网格；0=通行，1=障碍；仅用于构造时空图 + 可视化"""
    def __init__(self, grid: List[List[int]], resolution: float = 1.0):
        self.grid = grid
        self.H = len(grid)
        self.W = len(grid[0]) if grid else 0
        self.resolution = resolution

    def to_st_map(self) -> EfficientSIPPSpaceTimeMap:
        """
        注意：PureECBS 的 EfficientSIPPSpaceTimeMap 接口为 (width, height, resolution)
        width/height 用“世界尺寸”（米/单位），内部再根据 resolution 计算网格尺寸。
        这里把 our grid 的 WH * res 传进去，并把静态障碍用世界坐标注入。
        """
        width_world = self.W * self.resolution
        height_world = self.H * self.resolution
        st_map = EfficientSIPPSpaceTimeMap(width_world, height_world, self.resolution)
        # 注入静态障碍（世界坐标使用格子中心；注意把上左原点的行坐标翻到下左原点）
        for gy, row in enumerate(self.grid):
            for gx, cell in enumerate(row):
                if cell == 1:
                    gy_flip = (self.H - 1 - gy)
                    xw = (gx + 0.5) * self.resolution
                    yw = (gy_flip + 0.5) * self.resolution
                    st_map.add_static_obstacle(xw, yw)
        return st_map


# =========================== 地图加载 ===========================

def load_map_from_json(path: str) -> Tuple[GridMap, List[Portal]]:
    print(f"📁 加载地图: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # grid
    if "grid" in data:
        grid = data["grid"]
        resolution = float(data.get("resolution", 1.0))
    else:
        info = data.get("map_info", {})
        resolution = float(info.get("resolution", 1.0))
        W = int(data.get("width", info.get("width", 100)))
        H = int(data.get("height", info.get("height", 100)))
        grid = [[0 for _ in range(W)] for _ in range(H)]
        for obs in data.get("obstacles", []):
            x, y = int(obs["x"]), int(obs["y"])
            if 0 <= x < W and 0 <= y < H:
                grid[y][x] = 1

    gm = GridMap(grid, resolution=resolution)

    # portals
    portals: List[Portal] = []
    if "teleport_points" in data and data["teleport_points"]:
        for tp in data["teleport_points"]:
            portals.append(Portal(int(tp["id"]), int(tp["x"]), int(tp["y"]), float(tp.get("theta", 0.0))))
    elif "portals" in data and data["portals"]:
        for p in data["portals"]:
            portals.append(Portal(int(p["id"]), int(p["x"]), int(p["y"]), float(p.get("theta", 0.0))))
    else:
        # 兜底：starts/goals 中的坐标
        seen = set()
        for key in ("starts", "goals"):
            for it in data.get(key, []):
                if isinstance(it, dict) and "x" in it and "y" in it:
                    seen.add((int(it["x"]), int(it["y"])))
        for i, (x, y) in enumerate(sorted(seen)):
            portals.append(Portal(i, x, y, 0.0))

    print(f"✅ 地图尺寸: {gm.W}x{gm.H}, portals: {len(portals)}, resolution: {gm.resolution}")
    return gm, portals


# =========================== 可视化（内置） ===========================

class VizSink:
    """
    内置可视化器：存帧+事件，结尾用 Matplotlib 导出 MP4（失败兜底 GIF）。
    帧中 vehicles 需包含：{aid: {"pos":(x_grid,y_grid), "theta":..., "portal":..., "future_polyline":...}}
    """
    def __init__(self, enabled: bool, cfg: Config):
        self.enabled = enabled and HAS_VIZ
        self.cfg = cfg
        self.frames: List[Dict[str, Any]] = []
        self.events: List[Tuple[float, str, str]] = []
        self.portal_acts: Dict[int, List[Tuple[float, str, int]]] = {}  # pid -> (t, 'spawn'|'arrival', aid)

    def on_event(self, t: float, typ: str, msg: str):
        if self.enabled:
            self.events.append((t, typ, msg))

    def on_portal(self, t: float, pid: int, typ: str, aid: int):
        if not self.enabled:
            return
        self.portal_acts.setdefault(pid, []).append((t, typ, aid))

    def on_frame(self, t: float, snapshot: Dict[str, Any]):
        if self.enabled:
            self.frames.append({"t": t, **snapshot})

    def animate(self, grid_map: GridMap, portals: List[Portal]):
        if not self.enabled or not self.frames:
            if not HAS_VIZ:
                print("⚠️ Matplotlib/Numpy 不可用，跳过动画生成")
            return

        print(f"🎬 生成动画，共 {len(self.frames)} 帧")
        fig, ax = plt.subplots(figsize=(16, 12))
        H, W = grid_map.H, grid_map.W

        def draw_background():
            ax.clear()
            ax.set_aspect('equal', adjustable='box')
            ax.set_xlim(-2, W + 2)
            ax.set_ylim(-2, H + 2)
            ax.set_title("R2 Lifelong-ECBS 可视化", fontsize=14)
            # 障碍（注意行列坐标）
            for i, row in enumerate(grid_map.grid):
                y = H - 1 - i
                for j, cell in enumerate(row):
                    if cell == 1:
                        ax.add_patch(patches.Rectangle((j, y), 1, 1, facecolor='black', alpha=0.85))
            # portals
            for p in portals:
                yp = H - 1 - p.y
                ax.scatter(p.x, yp, s=80, c='cyan', edgecolor='black', zorder=2)
                ax.text(p.x + 0.5, yp + 0.5, f"P{p.id}", fontsize=10, color='white',
                        bbox=dict(facecolor='black', alpha=0.5), zorder=3)

        def draw_tail(current_t: float, aid: int):
            """绘制 aid 在最近 tail_seconds 内的运动尾迹（已统一为网格尺度）"""
            win = self.cfg.tail_seconds
            t0 = current_t - win
            xs, ys = [], []
            for f in reversed(self.frames):
                ft = f["t"]
                if ft < t0:
                    break
                vmap = f.get("vehicles", {})
                if aid in vmap:
                    x, y = vmap[aid]["pos"]
                    xs.append(x); ys.append(y)
            if len(xs) >= 2:
                ax.plot(list(reversed(xs)), list(reversed(ys)),
                        linewidth=2, alpha=0.35, zorder=1)

        def draw_future(vehicles: Dict[int, Any]):
            """绘制未来规划预览（输入已为网格坐标 polyline）"""
            if self.cfg.future_preview <= 0:
                return
            for aid, v in vehicles.items():
                pl = v.get("future_polyline", None)
                if pl and len(pl) >= 2:
                    xs = [pt[0] for pt in pl]
                    ys = [pt[1] for pt in pl]
                    ax.plot(xs, ys, linestyle="--", linewidth=1.5, alpha=0.5, zorder=2)

        def draw_portal_rings(current_t: float):
            recent_window = max(self.cfg.keepalive_H * 2.0, 2.0)
            for p in portals:
                acts = self.portal_acts.get(p.id, [])
                recent_spawn = any((current_t - t) <= recent_window and typ == "spawn" for (t, typ, _) in acts)
                recent_arrival = any((current_t - t) <= recent_window and typ == "arrival" for (t, typ, _) in acts)
                if recent_spawn:
                    ax.add_patch(patches.Circle((p.x, p.y), 2.0,
                                                fill=False, color='green', linewidth=3, alpha=0.7, zorder=2))
                if recent_arrival:
                    ax.add_patch(patches.Circle((p.x, p.y), 2.5,
                                                fill=False, color='blue', linewidth=3, alpha=0.7, zorder=2))

        def draw_vehicle_rect(center_x: float, center_y: float, theta: float, aid: int):
            """
            以 (center_x, center_y) 为中心画 2×1 车辆矩形（网格单位），旋转角 theta（弧度，y向上）
            """
            L = self.cfg.rect_length
            Wd = self.cfg.rect_width
            # 先以 (-L/2, -Wd/2) 为左下角在局部坐标放置矩形
            rect = patches.Rectangle((-L/2, -Wd/2), L, Wd,
                                     facecolor='white', edgecolor='black',
                                     linewidth=1.2, alpha=self.cfg.rect_face_alpha, zorder=4)
            # 构造以中心为原点的旋转+平移
            trans = (mtransforms.Affine2D()
                     .rotate(theta)
                     .translate(center_x, center_y)
                     + ax.transData)
            rect.set_transform(trans)
            ax.add_patch(rect)
            # 头部小三角表示前进方向
            head_len = 0.35 * L
            nose_x = L/2 - 0.05*L
            tri = patches.FancyArrow(0.0, 0.0, nose_x, 0.0, width=0.2*Wd,
                                     head_width=0.6*Wd, head_length=0.25*L,
                                     length_includes_head=True,
                                     edgecolor='black', facecolor='yellow', alpha=0.9, zorder=5)
            tri.set_transform(trans)
            ax.add_patch(tri)
            # ID
            ax.text(center_x + 0.4, center_y + 0.4, f"{aid}",
                    fontsize=8, color='white', zorder=6)

        def draw_frame(idx: int):
            draw_background()
            frame = self.frames[idx]
            t = frame["t"]
            vehicles = frame.get("vehicles", {})
            stats = (f"t = {t:.2f}s | Active={frame.get('active', 0)} "
                     f"| Spawned={frame.get('spawned', 0)} | Arrived={frame.get('arrived', 0)} "
                     f"| PlanGen={frame.get('plan_seq', 0)}")

            for aid in vehicles.keys():
                draw_tail(t, aid)
            draw_future(vehicles)

            for aid, v in vehicles.items():
                (x, y) = v["pos"]; theta = v["theta"]
                draw_vehicle_rect(x, y, theta, aid)

            draw_portal_rings(t)

            recent = [(tt, typ, msg) for (tt, typ, msg) in self.events if tt <= t]
            recent = recent[-self.cfg.tail_seconds and 7:]
            if recent:
                text = "最近事件:\n" + "\n".join([f"• {typ}: {msg}" for (_, typ, msg) in recent])
                ax.text(0.02, 0.98, text, transform=ax.transAxes, ha='left', va='top',
                        fontsize=11, bbox=dict(facecolor='black', alpha=0.5), color='white')
            ax.text(0.98, 0.98, stats, transform=ax.transAxes, ha='right', va='top',
                    fontsize=11, bbox=dict(facecolor='black', alpha=0.5), color='white')

        fps = max(1, int(round((1.0 / max(1e-6, self.cfg.keepalive_H)) * self.cfg.playback)))
        ani = FuncAnimation(fig, draw_frame, frames=len(self.frames), interval=1000 // fps, blit=False)

        out = self.cfg.out_video
        try:
            print(f"💾 保存 MP4: {out} (fps={fps}, dpi={self.cfg.dpi}, bitrate={self.cfg.bitrate})")
            ani.save(out, writer="ffmpeg", fps=fps, dpi=self.cfg.dpi, bitrate=self.cfg.bitrate)
        except Exception as e:
            print(f"⚠️ MP4保存失败: {e}")
            alt = os.path.splitext(out)[0] + ".gif"
            try:
                print(f"📼 保存 GIF: {alt}")
                ani.save(alt, writer="pillow", fps=min(10, fps))
            except Exception as e2:
                print(f"❌ GIF 也失败: {e2}")
        plt.close(fig)


# =========================== Lifelong 主体 ===========================

class LifelongECBS:
    """
    固定心跳 H：
      - 每个心跳：处理到期 spawn/arrival，检查停止条件，必要时重规划，输出可视化帧
      - 新车只入队，统一到“下一个心跳”与全体一起规划
      - 到达后按 respawn_delay 同入口补车；但一旦触发停止阈值，不再补车/不再 spawn
    """

    def __init__(self, grid_map: GridMap, portals: List[Portal], cfg: Config):
        self.cfg = cfg
        self.grid_map = grid_map
        self.portals = portals

        # ST + 低层 + ECBS
        self.st_map = grid_map.to_st_map()
        self.lowlevel = VHybridSIPPPlanner(self.st_map, planning_mode=PlanningMode.ECBS, eps_ll=cfg.eps_ll)
        self.ecbs = TheoreticallyCorrectECBS(w=cfg.w, eps_ll=cfg.eps_ll)

        # QP 优化器（若可用且配置打开）
        self.optimizer = _TrajectoryOptimizer() if (HAS_QP and cfg.use_qp_opt) else None

        # 温启动窗口验收（可选）
        if HAS_DETECTOR:
            try:
                sd = getattr(self.ecbs, "conflict_detector", None)
                sd = getattr(sd, "safety_distance", 2.0) if sd else 2.0
                gr = getattr(self.ecbs, "conflict_detector", None)
                gr = getattr(gr, "grid_resolution", 1.0) if gr else 1.0
                self.detector = _StrictConflictDetector(safety_distance=sd, grid_resolution=gr)  # type: ignore
            except Exception:
                self.detector = None
        else:
            self.detector = None

        # 时钟
        self.t: float = 0.0
        self.tick_idx: int = 0

        # 状态
        self.next_aid: int = 0
        self.active: Dict[int, Dict[str, Any]] = {}     # aid -> {start:(x_grid,y_grid), goal:(x_grid,y_grid), portal:int}
        self.trajs: Dict[int, List[VehicleState]] = {}  # aid -> VehicleState[] (world coords)
        self.plan_epoch: float = 0.0
        self.plan_seq: int = 0
        self.last_plan_tick: int = -10**9

        self.total_spawned: int = 0
        self.total_arrived: int = 0
        self.stop_requested: bool = False     # ✅ 达标后立即置位，阻止补车/新车

        self.spawn_q: List[ScheduledSpawn] = []
        self.arrival_q: List[ScheduledArrival] = []

        self.pending_change: bool = False

        # 每隔 5–7 心跳随机进车的计数器
        self._next_interval_ticks: int = self._sample_interval_ticks()

        
        
        self.cfg.max_active_vehicles = 6
        print(f"🚦 并发上限: {self.cfg.max_active_vehicles} (Portals={len(self.portals)})")

        self.viz = VizSink(enabled=cfg.animate, cfg=cfg)
        random.seed(cfg.seed)

    # ---------- 入口 ----------

    def schedule_initial_spawns(self):
        n0 = self.cfg.spawn_initial if self.cfg.spawn_initial is not None else len(self.portals) -2
        n0 = max(0, min(n0, len(self.portals)))
        print(f"🚦 首轮进场: {n0} 辆, 抖动={self.cfg.spawn_interval}s")
        for i, p in enumerate(self.portals[:n0]):
            t = i * self.cfg.spawn_interval
            heapq.heappush(self.spawn_q, ScheduledSpawn(time=t, portal_id=p.id))

    # ---------- 主循环 ----------

    def run(self):
        H = self.cfg.keepalive_H
        assert H > 0, "keepalive_H 必须 > 0"

        while self.t < self.cfg.sim_end:
            # 0) 间隔进车：每隔 5–7 tick 进 1 台（未达标且未超并发上限）
            if (not self.stop_requested) and (self._interval_due()):
                self._interval_spawn_one()
                self.pending_change = True

            # 1) 到期 spawn
            while self.spawn_q and self.spawn_q[0].time <= self.t:
                sp = heapq.heappop(self.spawn_q)
                self._do_spawn(sp.portal_id)
                self.pending_change = True

            # 2) 到期 arrival
            while self.arrival_q and self.arrival_q[0].time <= self.t:
                ar = heapq.heappop(self.arrival_q)
                self._do_arrival(ar)

            # 2.5) ✅ 停止条件（以“累计到达数”判定）
            if not self.stop_requested and self.total_arrived >= self.cfg.target_total_vehicles:
                self.stop_requested = True
                self.viz.on_event(self.t, "stop", f"到达 {self.total_arrived}/{self.cfg.target_total_vehicles}，准备收尾")

            # 已达标：本心跳输出帧并退出（不再 replan/spawn）
            if self.stop_requested:
                self._emit_frame()
                break

            # 3) 重规划判定
            need_replan = self._should_replan()
            if need_replan:
                did = self._plan_once()
                if did:
                    self.last_plan_tick = self.tick_idx
                    self.pending_change = False

            # 4) 输出帧
            self._emit_frame()

            # 5) 下一心跳
            self.t += H
            self.tick_idx += 1

        # 收尾：可视化导出
        self.viz.animate(self.grid_map, self.portals)

    def report(self):
        print("============================================================")
        print("📊 R2 Lifelong-ECBS 报告")
        print("------------------------------------------------------------")
        print(f"总时间: {self.t:.2f}s, 心跳: {self.tick_idx}")
        print(f"活跃车辆: {len(self.active)}")
        print(f"累计进场: {self.total_spawned}, 累计到达: {self.total_arrived}")
        print(f"最近规划世代: {self.plan_seq} @ t={self.plan_epoch:.2f}s (tick={self.last_plan_tick})")
        print("============================================================")

    # ---------- 计划与验收 ----------

    def _should_replan(self) -> bool:
        if self.pending_change:
            return True
        if (self.tick_idx - self.last_plan_tick) >= self.cfg.force_replan_every:
            return True
        if self.cfg.reuse_window > 1e-9 and self.trajs and self.detector is not None:
            if self._window_safe_and_potential_ok(self.cfg.reuse_window):
                self.viz.on_event(self.t, "reuse", f"窗口 {self.cfg.reuse_window:.2f}s 复用通过")
                return False
        return True

    def _plan_once(self) -> bool:
        if not self.active:
            return False

        res = self.grid_map.resolution

        def world_to_grid(xw: float, yw: float) -> Tuple[int, int]:
            return int(round(xw / res)), int(round(yw / res))

        agents: List[Agent] = []
        for aid, info in self.active.items():
            sx_g, sy_g = info["start"]
            gx_g, gy_g = info["goal"]

            # 门户坐标来自“数组系(左上原点)”，规划/时空图使用“世界系(左下原点)” → 只对门户坐标做一次 y 翻转
            H = self.grid_map.H
            sy_g = H - 1 - sy_g
            gy_g = H - 1 - gy_g

            # 温启动（如有旧解，使用世界坐标插值后再 world→grid，不再做翻转）
            if aid in self.trajs and self.plan_epoch <= self.t:
                local_t = self.t - self.plan_epoch
                pose = self._interp_pose(self.trajs[aid], local_t)  # (xw,yw,theta) in world
                if pose is not None:
                    xw, yw, _ = pose
                    sx_g, sy_g = world_to_grid(xw, yw)
            agents.append(Agent(id=aid, start=Node(int(sx_g), int(sy_g)), goal=Node(int(gx_g), int(gy_g))))

        self.viz.on_event(self.t, "plan", f"一次性 ECBS：n={len(agents)}")
        t0 = time.time()
        result = self.ecbs.solve(
            agents, self.lowlevel, w=self.cfg.w, eps_ll=self.cfg.eps_ll, time_limit=self.cfg.time_limit
        )
        dt = time.time() - t0

        if not result or not result.get("success", False):
            print(f"❌ ECBS 失败/超时（{dt:.2f}s）— 继续沿用旧解（若有）")
            self.viz.on_event(self.t, "plan_fail", f"耗时 {dt:.2f}s")
            return False

        new_trajs: Dict[int, List[VehicleState]] = result["solution"]   # world coords

        # —— 可选：QP 轨迹优化（默认开启；cvxpy 可用时执行）——
        if self.optimizer is not None:
            try:
                new_trajs = self.optimizer.optimize_trajectories(new_trajs)  # type: ignore
            except Exception as e:
                print(f"⚠️ QP优化失败，回退原始轨迹：{e}")

        # —— 优化后（或原始）重算朝向（让 2×1 车体方向与运行方向一致）——
        if self.cfg.recalc_theta_after_qp:
            for aid, traj in new_trajs.items():
                self._recalc_heading_inplace(traj)

        self.trajs = {aid: traj for aid, traj in new_trajs.items() if traj}
        self.plan_epoch = self.t
        self.plan_seq += 1

        # 基于新解安排到达
        self._rebuild_arrivals()

        print(f"✅ ECBS 成功: 规划{len(agents)}车，用时{dt:.2f}s | 世代#{self.plan_seq}")
        return True

    def _window_safe_and_potential_ok(self, W: float) -> bool:
        if self.detector is None or not self.trajs:
            return False
        tau = max(0.0, self.t - self.plan_epoch)
        windowed: Dict[int, List[VehicleState]] = {}
        for aid, traj in self.trajs.items():
            cut = self._slice_window(traj, tau, W)
            if cut:
                windowed[aid] = cut
        conflicts = self.detector.detect_all_conflicts(windowed)  # type: ignore[attr-defined]
        if conflicts:
            return False
        finished = sum(1 for traj in self.trajs.values() if traj and traj[-1].t <= tau + W + 1e-6)
        need = int(math.ceil(self.cfg.potential_p * max(1, len(self.active)))) if self.cfg.potential_p <= 1.0 else int(self.cfg.potential_p)
        return finished >= need

    def _slice_window(self, traj: List[VehicleState], tau: float, W: float) -> List[VehicleState]:
        a, b = tau, tau + W
        if not traj or traj[-1].t < a:
            return []
        out: List[VehicleState] = []

        def lerp(s0: VehicleState, s1: VehicleState, t: float) -> VehicleState:
            if abs(s1.t - s0.t) < 1e-9:
                return VehicleState(s0.x, s0.y, s0.theta, s0.v, t - tau, s0.steer, s0.acceleration)
            r = (t - s0.t) / (s1.t - s0.t)
            x = s0.x + r * (s1.x - s0.x)
            y = s0.y + r * (s1.y - s0.y)
            th = s0.theta + r * (s1.theta - s0.theta)
            v = s0.v + r * (s1.v - s0.v)
            return VehicleState(x, y, th, v, t - tau, s0.steer, s0.acceleration)

        if a <= traj[0].t:
            s = traj[0]
            out.append(VehicleState(s.x, s.y, s.theta, s.v, s.t - tau, s.steer, s.acceleration))
        else:
            for i in range(len(traj) - 1):
                if traj[i].t <= a <= traj[i+1].t:
                    out.append(lerp(traj[i], traj[i+1], a)); break
        for s in traj:
            if a < s.t < b:
                out.append(VehicleState(s.x, s.y, s.theta, s.v, s.t - tau, s.steer, s.acceleration))
        if traj[-1].t <= b:
            s = traj[-1]
            out.append(VehicleState(s.x, s.y, s.theta, s.v, s.t - tau, s.steer, s.acceleration))
        else:
            for i in range(len(traj) - 1):
                if traj[i].t <= b <= traj[i+1].t:
                    out.append(lerp(traj[i], traj[i+1], b)); break

        cleaned: List[VehicleState] = []
        lt: Optional[float] = None
        for s in out:
            if lt is None or abs(s.t - lt) > 1e-9:
                cleaned.append(s); lt = s.t
        return cleaned

    # ---------- 事件处理 ----------

    def _do_spawn(self, portal_id: int):
        """加入活跃集；若达到并发上限/已触发停止则忽略"""
        if self.stop_requested:
            return
        if self.cfg.max_active_vehicles is not None and len(self.active) >= self.cfg.max_active_vehicles:
            return

        p = self._get_portal(portal_id)
        if p is None:
            return
        cands = [q for q in self.portals if q.id != portal_id]
        if not cands:
            return
        g = random.choice(cands)

        aid = self.next_aid; self.next_aid += 1
        self.active[aid] = {"start": (p.x, p.y), "goal": (g.x, g.y), "portal": portal_id}
        self.total_spawned += 1

        self.viz.on_event(self.t, "spawn", f"车辆 {aid} 进入 (P{portal_id} -> {g.x},{g.y})")
        self.viz.on_portal(self.t, portal_id, "spawn", aid)

    def _do_arrival(self, ar: ScheduledArrival):
        """处理到达（仅接受当前世代）并按需补车"""
        if ar.plan_seq != self.plan_seq:
            return
        aid = ar.agent_id; pid = ar.portal_id
        if aid in self.active:
            del self.active[aid]
            self.total_arrived += 1

            self.viz.on_event(self.t, "arrival", f"车辆 {aid} 到达 (P{pid})")
            self.viz.on_portal(self.t, pid, "arrival", aid)

            # 若已满足停止阈值，不再补车
            if not self.stop_requested and self.total_arrived < self.cfg.target_total_vehicles:
                heapq.heappush(self.spawn_q, ScheduledSpawn(time=self.t + self.cfg.respawn_delay, portal_id=pid))
                self.pending_change = True
            else:
                self.stop_requested = True

    def _rebuild_arrivals(self):
        """根据新解重建到达队列"""
        self.arrival_q.clear()
        for aid, traj in self.trajs.items():
            if not traj: continue
            T = traj[-1].t
            pid = self.active[aid]["portal"] if aid in self.active else -1
            heapq.heappush(self.arrival_q, ScheduledArrival(
                time=self.plan_epoch + T, agent_id=aid, portal_id=pid, plan_seq=self.plan_seq
            ))

    # ---------- 工具 ----------

    def _get_portal(self, pid: int) -> Optional[Portal]:
        for p in self.portals:
            if p.id == pid:
                return p
        return None

    def _interp_pose(self, traj: List[VehicleState], t_local: float) -> Optional[Tuple[float, float, float]]:
        """从 VehicleState 轨迹按时间插值（返回世界坐标）"""
        if not traj:
            return None
        if t_local <= traj[0].t:
            s = traj[0]; return (s.x, s.y, s.theta)
        if t_local >= traj[-1].t:
            s = traj[-1]; return (s.x, s.y, s.theta)
        for i in range(len(traj) - 1):
            a, b = traj[i], traj[i+1]
            if a.t <= t_local <= b.t:
                r = (t_local - a.t) / (b.t - a.t + 1e-9)
                x = a.x + r * (b.x - a.x); y = a.y + r * (b.y - a.y)
                th = math.atan2(b.y - a.y, b.x - a.x)  # 可视化更贴切
                return (x, y, th)
        return None

    def _emit_frame(self):
        """每个心跳输出一帧；把世界坐标转换为网格坐标用于绘图"""
        if not self.cfg.animate or not HAS_VIZ:
            return
        res = self.grid_map.resolution
        local_t = max(0.0, self.t - self.plan_epoch)

        def world_to_grid_xy(xw: float, yw: float) -> Tuple[float, float]:
            return (xw / res, yw / res)

        vehicles: Dict[int, Dict[str, Any]] = {}
        for aid in self.active:
            if aid in self.trajs:
                pose = self._interp_pose(self.trajs[aid], local_t)  # 世界坐标
                if pose:
                    xg, yg = world_to_grid_xy(pose[0], pose[1])
                    th = pose[2]
                else:
                    xg, yg = self.active[aid]["start"]
                    th = 0.0
                # 未来预览（转换为网格坐标）
                future_poly = None
                if self.cfg.future_preview > 0 and aid in self.trajs:
                    future_poly = []
                    t0 = local_t; t1 = min(local_t + self.cfg.future_preview, self.trajs[aid][-1].t)
                    s = t0
                    while s <= t1 + 1e-9:
                        p2 = self._interp_pose(self.trajs[aid], s)
                        if p2:
                            xg2, yg2 = world_to_grid_xy(p2[0], p2[1])
                            future_poly.append((xg2, yg2))
                        s += max(0.2, self.cfg.keepalive_H / 5.0)
                vehicles[aid] = {"pos": (xg, yg), "theta": th,
                                 "portal": self.active[aid]["portal"],
                                 "future_polyline": future_poly}
            else:
                xg, yg = self.active[aid]["start"]; th = 0.0
                vehicles[aid] = {"pos": (xg, yg), "theta": th,
                                 "portal": self.active[aid]["portal"]}

        snap = {
            "active": len(self.active),
            "spawned": self.total_spawned,
            "arrived": self.total_arrived,
            "plan_seq": self.plan_seq,
            "vehicles": vehicles
        }
        self.viz.on_frame(self.t, snap)

    # —— 朝向重算：用相邻点差分成切向角 —— 
    def _recalc_heading_inplace(self, traj: List[VehicleState]) -> None:
        if not traj or len(traj) < 2:
            return
        n = len(traj)
        for i in range(n):
            if i == 0:
                dx = traj[i+1].x - traj[i].x
                dy = traj[i+1].y - traj[i].y
            else:
                dx = traj[i].x - traj[i-1].x
                dy = traj[i].y - traj[i-1].y
            theta = math.atan2(dy, dx)
            traj[i].theta = theta

    # —— 每隔 5–7 心跳随机进车 —— 
    def _sample_interval_ticks(self) -> int:
        a = min(self.cfg.interval_spawn_min_ticks, self.cfg.interval_spawn_max_ticks)
        b = max(self.cfg.interval_spawn_min_ticks, self.cfg.interval_spawn_max_ticks)
        return random.randint(a, b)

    def _interval_due(self) -> bool:
        if self.stop_requested:
            return False
        # 达并发上限则不触发
        if self.cfg.max_active_vehicles is not None and len(self.active) >= self.cfg.max_active_vehicles:
            return False
        if self._next_interval_ticks <= 0:
            return True
        else:
            self._next_interval_ticks -= 1
            return False

    def _interval_spawn_one(self):
        # 选择一个入口：均匀随机
        if not self.portals:
            return
        pid = random.choice(self.portals).id
        heapq.heappush(self.spawn_q, ScheduledSpawn(time=self.t, portal_id=pid))
        # 重采样下一次间隔
        self._next_interval_ticks = self._sample_interval_ticks()

# =========================== CLI ===========================

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--map", type=str, default="map.json", help="地图 JSON 文件")
    ap.add_argument("--animate", action="store_true", help="开启动画输出")
    ap.add_argument("--sim_end", type=float, default=180.0, help="仿真时长")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--w", type=float, default=1.5)
    ap.add_argument("--eps_ll", type=float, default=1.0)
    ap.add_argument("--H", type=float, default=1.0, help="心跳间隔")
    ap.add_argument("--target", type=int, default=15, help="累计到达阈值")
    ap.add_argument("--spawn_initial", type=int, default=4, help="-1=按 portals 全部；>=0 指定首轮数量")
    ap.add_argument("--cap", type=int, default=5, help="-1=1.5×portals；>=0 并发上限")
    ap.add_argument("--qp_off", action="store_true", help="关闭 QP 轨迹优化（默认开启）")
    ap.add_argument("--video", type=str, default="r2_lifelong.mp4")
    return ap.parse_args()

def main():
    args = parse_args()
    gm, portals = load_map_from_json(args.map)
    cfg = Config()
    cfg.animate = args.animate
    cfg.sim_end = args.sim_end
    cfg.seed = args.seed
    cfg.w = args.w
    cfg.eps_ll = args.eps_ll
    cfg.keepalive_H = args.H
    cfg.target_total_vehicles = args.target
    cfg.spawn_initial = (None if args.spawn_initial < 0 else args.spawn_initial)
    cfg.use_qp_opt = (not args.qp_off)
    cfg.out_video = args.video
    if args.cap >= 0:
        cfg.max_active_vehicles = args.cap

    runner = LifelongECBS(gm, portals, cfg)
    runner.schedule_initial_spawns()
    runner.run()
    runner.report()

if __name__ == "__main__":
    main()
