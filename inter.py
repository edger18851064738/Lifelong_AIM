# R2_demo.py
# -*- coding: utf-8 -*-
"""
R2 Demo: CRD (Heartbeat—Lease + RHCR) + PureECBS on a teleport-portal grid map.

完整集成版本：
1) 实现了完整的PreciseECBSWindowPlanner替代LocalPureECBSPlanner
2) 完善了SpaceTimeMapAPI与PureECBS的无缝对接
3) 保持了原有的地图JSON结构不变
4) 添加了完整的智能体生成和目标解析

场景 JSON（示例/兼容字段）：
{
  "map_name": "demo",
  "resolution": 1.0,
  "width": 20, "height": 20,               // 或 "map_info": {"resolution":1.0, "width":20, "height":20}
  "grid": [[0,0,...],[...]],               // 可选；否则由 obstacles 构造 
  "obstacles": [{"x":5,"y":6}, ...],       // 可选，仅当未提供 grid 时
  "teleport_points": [{"id":0,"x":2,"y":2,"theta":0.0}, ...], // 或 "portals":[...]
  "spawn_schedule": [{"tick":0,"agent_id":1,"portal_id":0}, ...],
  "goals": { "1": {"goal_type":"point","data":{"x":18,"y":2}} }  // x,y 默认栅格坐标（世界坐标自行改）
}
"""

from __future__ import annotations
import os
import sys
import json
import time
import math
import argparse
import logging
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Tuple, Optional, Any

# --- Import your core modules -------------------------------------------------
try:
    import PureECBS  # 你的规划内核（不改）
    from PureECBS import (
        EfficientSIPPSpaceTimeMap, AdvancedECBSPlanner, 
        VHybridSIPPPlanner, PreciseKinematicModel,
        Agent, Node, VehicleState, PlanningMode
    )
except Exception as e:
    print(f"[R2_demo] Failed to import PureECBS: {e}", file=sys.stderr)
    raise

try:
    from crd import (
        CRDEngine, CRDConfig, WindowPlanner, TrajPoint, 
        create_integrated_crd_system, simulate_crd_execution,
        LeaseBundle, Lease, Interval, ResourceKey
    )
    try:
        from crd import PreciseECBSWindowPlanner  # 如果 crd 已提供适配器，优先使用
        HAS_INTEGRATED_PLANNER = True
    except Exception:
        HAS_INTEGRATED_PLANNER = False
except Exception as e:
    print(f"[R2_demo] Failed to import crd: {e}", file=sys.stderr)
    raise

# =========================
# 基础数据结构 / Map 包装
# =========================

@dataclass
class Portal:
    id: int
    x: int
    y: int
    theta: float = 0.0

@dataclass
class GridMap:
    grid: List[List[int]]
    resolution: float = 1.0
    def __post_init__(self):
        self.H = len(self.grid)
        self.W = len(self.grid[0]) if self.H > 0 else 0
    def in_bounds(self, gx: int, gy: int) -> bool:
        return 0 <= gx < self.W and 0 <= gy < self.H
    def is_obstacle(self, gx: int, gy: int) -> bool:
        return not self.in_bounds(gx, gy) or (self.grid[gy][gx] != 0)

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
        # 兜底：从 starts/goals 中提取去重坐标
        seen = set()
        for key in ("starts", "goals"):
            for it in data.get(key, []):
                if isinstance(it, dict) and "x" in it and "y" in it:
                    seen.add((int(it["x"]), int(it["y"])))
        for i, (x, y) in enumerate(sorted(seen)):
            portals.append(Portal(i, x, y, 0.0))

    print(f"✅ 地图尺寸: {gm.W}x{gm.H}, portals: {len(portals)}, resolution: {gm.resolution}")
    return gm, portals

# 可选：从 JSON 读取出生计划与目标
def load_spawn_schedule_from_json(path: str) -> List[Tuple[int, int, int]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        sched = []
        for it in data.get("spawn_schedule", []):
            sched.append((int(it["tick"]), int(it["agent_id"]), int(it["portal_id"])))
        return sorted(sched)
    except Exception:
        return []

def load_goals_from_json(path: str) -> Dict[int, Any]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        out: Dict[int, Any] = {}
        for k, v in (data.get("goals", {}) or {}).items():
            out[int(k)] = v
        return out
    except Exception:
        return {}

# 完善的SpaceTimeMapAPI包装层 - 对接PureECBS
class SpaceTimeMapAPI:
    """完整的时空地图API包装，无缝对接PureECBS的EfficientSIPPSpaceTimeMap"""
    
    def __init__(self, gm: GridMap, portals: List[Portal]) -> None:
        self.gm = gm
        self.portals = {p.id: p for p in portals}
        self.resolution = gm.resolution
        self.width = gm.W * gm.resolution  # 世界坐标宽度
        self.height = gm.H * gm.resolution  # 世界坐标高度
        
        # 创建PureECBS的EfficientSIPPSpaceTimeMap
        self._sipp_map = EfficientSIPPSpaceTimeMap(
            width=int(self.width), 
            height=int(self.height), 
            resolution=self.resolution
        )
        
        # 添加静态障碍物到SIPP地图
        self._load_static_obstacles()
        
        # 保存网格访问
        self._grid_width = gm.W
        self._grid_height = gm.H

    def _load_static_obstacles(self):
        """将GridMap的障碍物加载到SIPP地图中"""
        for gy in range(self.gm.H):
            for gx in range(self.gm.W):
                if self.gm.is_obstacle(gx, gy):
                    # 转换为世界坐标
                    world_x = (gx + 0.5) * self.resolution
                    world_y = (gy + 0.5) * self.resolution
                    self._sipp_map.add_static_obstacle(world_x, world_y)

    def get_sipp_map(self) -> EfficientSIPPSpaceTimeMap:
        """获取底层的SIPP地图实例，供规划器使用"""
        return self._sipp_map

    def to_grid(self, x: float, y: float) -> Tuple[int, int]:
        gx = int(round(x / self.resolution))
        gy = int(round(y / self.resolution))
        return gx, gy

    def to_world_center(self, gx: int, gy: int) -> Tuple[float, float]:
        # 取格心；如果你在系统中用格点，请自行改为 (gx, gy) * resolution
        return (gx + 0.5) * self.resolution, (gy + 0.5) * self.resolution

    def in_bounds(self, gx: int, gy: int) -> bool:
        return self.gm.in_bounds(gx, gy)

    def is_obstacle(self, gx: int, gy: int) -> bool:
        return self.gm.is_obstacle(gx, gy)

    def add_agent_trajectory(self, agent_id: int, trajectory: List[VehicleState], safety_radius: float = 3.0):
        """添加智能体轨迹到时空地图"""
        self._sipp_map.add_agent_trajectory(agent_id, trajectory, safety_radius)
    
    def get_safe_intervals(self, x: float, y: float, t_start: float = 0.0, 
                          t_end: float = float('inf')):
        """获取安全时间间隔"""
        return self._sipp_map.get_safe_intervals(x, y, t_start, t_end)

# =========================
# CRD 配置/引擎与 完整的WindowPlanner实现
# =========================

@dataclass
class DemoConfig:
    # Timebase - 分离底层规划时间步和协调心跳
    dt: float = 0.4                      # 底层搜索精度
    heartbeat_interval: float = 1.2      # CRD协调心跳 (3*dt)
    W: float = 7.2                       # 窗口长度 (6个心跳间隔)
    H: float = 2.4                       # 滚动周期 (2个心跳间隔)  
    time_round: int = 6
    # Planner
    w_subopt: float = 1.2                # 与PureECBS一致
    eps_ll: float = 1.0                  # 与PureECBS一致
    time_limit: float = 0.5
    # Lease robustness  
    safety_radius: float = 3.0           # 与PureECBS一致
    grid_resolution: float = 1.0         # 网格分辨率
    time_margin: float = 0.15
    space_margin: float = 0.30           # CRD内部容错
    renew_delta: float = 0.8
    # Deviation triggers
    dev_thresh_space: float = 0.5
    dev_thresh_time: float = 0.3
    # Simulation
    max_ticks: int = 2000
    seed: int = 42
    log_level: str = "INFO"
    # IO
    scenario_path: Optional[str] = None
    out_dir: str = "./r2_outputs"
    save_json: bool = True
    save_csv: bool = False
    save_mp4: bool = False

    def to_crd_config(self) -> CRDConfig:
        return CRDConfig(
            dt=self.dt, 
            heartbeat_interval=self.heartbeat_interval,
            W=self.W, H=self.H, 
            time_round=self.time_round,
            w_subopt=self.w_subopt, 
            eps_ll=self.eps_ll,
            time_limit=self.time_limit,
            safety_radius=self.safety_radius,
            grid_resolution=self.grid_resolution,
            time_margin=self.time_margin, 
            space_margin=self.space_margin,
            renew_delta=self.renew_delta,
            dev_thresh_space=self.dev_thresh_space, 
            dev_thresh_time=self.dev_thresh_time,
            log_level=getattr(logging, self.log_level.upper(), logging.INFO),
        )

# 完整实现的WindowPlanner - 替代原来的占位符
class CompletePureECBSPlanner(WindowPlanner):
    """完整的PureECBS窗口规划器实现，替代LocalPureECBSPlanner占位符"""
    
    def __init__(self, cfg: CRDConfig, st_map: SpaceTimeMapAPI, logger: Optional[logging.Logger] = None) -> None:
        self.cfg = cfg
        self.st_map = st_map
        self.logger = logger or logging.getLogger("R2.CompletePureECBSPlanner")
        
        # 获取底层SIPP地图
        self.sipp_map = st_map.get_sipp_map()
        
        # ✅ 与 PureECBS 参数完全一致的构造
        self.lowlevel_planner = VHybridSIPPPlanner(
            space_time_map=self.sipp_map,
            planning_mode=PlanningMode.ECBS,
            eps_ll=cfg.eps_ll                 # ✅ 不要再写死 1.0
        )
        
        self.ecbs_planner = AdvancedECBSPlanner(
            space_time_map=self.sipp_map,
            w=cfg.w_subopt,                   # ✅ w_subopt 统一
            eps_LL=cfg.eps_ll                 # ✅ 与低层一致
        )
        
        self.kinematic_model = PreciseKinematicModel(wheelbase=2.8)
        
        self.logger.info(f"[CompletePureECBSPlanner] 初始化完成: w={cfg.w_subopt}, eps_ll={cfg.eps_ll}")

    def plan(
        self,
        t0: float,
        W: float,
        active_agents: List[int],
        starts: Dict[int, TrajPoint],
        goals: Dict[int, Any],
        warm_start: Optional[Any] = None,
        time_limit: Optional[float] = None,
        w_subopt: float = 1.5,
        eps_ll: Optional[float] = None,                      # ✅ 新增
        frozen_occupancies: Optional[Dict[int, List[VehicleState]]] = None
    ) -> Tuple[Dict[int, List[TrajPoint]], Dict[int, Any]]:
        """
        完整的窗口规划实现
        返回：
          ref_by_agent: Dict[aid, List[TrajPoint]]  绝对时标、严格单调
          bundle_by_agent: Dict[aid, LeaseBundle]   含 commit_end/valid_until/leases（互斥）
        """
        if not active_agents:
            return {}, {}
        
        if eps_ll is None:
            eps_ll = self.cfg.eps_ll
        
        # 确保运行时参数一致
        self.ecbs_planner.w = w_subopt
        self.ecbs_planner.eps_LL = eps_ll
        self.lowlevel_planner.eps_ll = eps_ll
        
        self.logger.info(f"[CompletePureECBSPlanner] 开始窗口规划: t0={t0:.3f}, agents={len(active_agents)}, w={w_subopt}, eps_ll={eps_ll}")
        
        try:
            # 1. 转换为PureECBS Agent格式
            ecbs_agents = self._convert_to_ecbs_agents(active_agents, starts, goals)
            if not ecbs_agents:
                self.logger.warning("没有有效的智能体可以规划")
                return {}, {}
            
            # 2. 处理frozen_occupancies (续租智能体的轨迹约束)
            if frozen_occupancies:
                self._add_frozen_occupancies(frozen_occupancies, t0)
            
            # 3. 调用PureECBS进行多智能体规划
            planning_result = self.ecbs_planner.plan_multi_agent(ecbs_agents)
            
            if not planning_result or not planning_result.get('success', False):
                self.logger.warning("ECBS规划失败")
                return {}, {}
            
            # 4. 转换结果为CRD格式
            ref_by_agent = self._convert_to_crd_trajectories(
                planning_result['solution'], t0, active_agents)
            
            # 5. ✅ 关键修复：生成非空租约束包
            bundle_by_agent = self._generate_lease_bundles(
                planning_result['solution'], t0, W, active_agents)
            
            self.logger.info(f"[CompletePureECBSPlanner] 规划成功: cost={planning_result.get('cost', 0):.3f}")
            
            return ref_by_agent, bundle_by_agent
        
        except Exception as e:
            self.logger.error(f"[CompletePureECBSPlanner] 规划异常: {e}")
            return {}, {}

    def _generate_lease_bundles(self, ecbs_solution: Dict[int, List[VehicleState]], 
                              t0: float, W: float, agent_ids: List[int]) -> Dict[int, Any]:
        """✅ 生成非空租约束包 - 关键修复"""

        def encode_resource_key(gx: int, gy: int):
            """✅ 与 CRD 端 SpaceTimeMapAPI.encode_resource_key(...) 同一编码规则"""
            return ("grid_cell", gx * 1000 + gy)

        res = {}
        horizon_end = t0 + W
        reso = self.st_map.resolution
        r_cells = max(1, int(math.ceil(self.cfg.safety_radius / reso)))  # 栅格半径

        for aid in agent_ids:
            traj: List[VehicleState] = ecbs_solution.get(aid, [])
            if not traj:
                # 空轨迹也要给 bundle，避免后续 KeyError
                res[aid] = LeaseBundle(agent_id=aid, version=1,
                                      valid_until=horizon_end, commit_end=horizon_end,
                                      leases=[], time_margin=self.cfg.time_margin,
                                      space_margin=self.cfg.space_margin)
                continue

            # 绝对时间轨迹（与 _convert_to_crd_trajectories 相同基准）
            abs_pts = [(t0 + float(s.t), float(s.x), float(s.y), float(s.theta), float(s.v)) for s in traj]
            abs_pts.sort(key=lambda p: p[0])

            # 只取窗口内
            abs_pts = [p for p in abs_pts if p[0] <= horizon_end]
            if len(abs_pts) < 2:
                res[aid] = LeaseBundle(agent_id=aid, version=1,
                                      valid_until=horizon_end, commit_end=horizon_end,
                                      leases=[], time_margin=self.cfg.time_margin,
                                      space_margin=self.cfg.space_margin)
                continue

            # 资源 -> 原始时间段列表
            occ: Dict[Tuple[str, int], List[Tuple[float, float]]] = {}

            # 逐段采样：每段按 dt 切分，取每个采样点的圆形足迹
            dt_samp = max(0.1, min(self.cfg.dt, 0.4))  # 采样不必太密；与低层 dt 同量级
            for i in range(len(abs_pts) - 1):
                t1, x1, y1, *_ = abs_pts[i]
                t2, x2, y2, *_ = abs_pts[i + 1]
                if t2 <= t1:
                    continue
                k = max(1, int(math.ceil((t2 - t1) / dt_samp)))
                for j in range(k + 1):
                    tj = min(horizon_end, t1 + (t2 - t1) * j / k)
                    xj = x1 + (x2 - x1) * j / k
                    yj = y1 + (y2 - y1) * j / k

                    gx = int(round(xj / reso))
                    gy = int(round(yj / reso))

                    # 圆形足迹
                    for dx in range(-r_cells, r_cells + 1):
                        for dy in range(-r_cells, r_cells + 1):
                            if dx*dx + dy*dy > r_cells*r_cells:
                                continue
                            gxx, gyy = gx + dx, gy + dy
                            # 越界忽略（你也可以用 self.st_map.in_bounds 校验）
                            if gxx < 0 or gyy < 0:
                                continue
                            rk = encode_resource_key(gxx, gyy)
                            occ.setdefault(rk, []).append((tj, tj + dt_samp))

            # 合并时间段
            leases: List[Lease] = []
            for rk, segs in occ.items():
                segs.sort()
                merged: List[Interval] = []
                cur_s, cur_e = segs[0]
                for s, e in segs[1:]:
                    if s <= cur_e + 1e-6:           # 允许接触合并
                        cur_e = max(cur_e, e)
                    else:
                        merged.append(Interval(t_start=cur_s, t_end=min(cur_e, horizon_end)))
                        cur_s, cur_e = s, e
                merged.append(Interval(t_start=cur_s, t_end=min(cur_e, horizon_end)))

                # 丢掉异常零宽段
                merged = [iv for iv in merged if iv.t_end - iv.t_start > 1e-6]
                if merged:
                    leases.append(Lease(resource=rk, intervals=merged))

            # commit_end：轨迹末尾或窗口末尾
            commit_end = min(horizon_end, abs_pts[-1][0])

            res[aid] = LeaseBundle(
                agent_id=aid, version=1,
                valid_until=horizon_end, commit_end=commit_end,
                leases=leases,
                time_margin=self.cfg.time_margin,
                space_margin=self.cfg.space_margin
            )

        self.logger.info(f"生成了 {len(res)} 个租约束包，其中有效租约: {sum(1 for b in res.values() if b.leases)}")
        return res
    
    def _convert_to_ecbs_agents(self, agent_ids: List[int], starts: Dict[int, TrajPoint], 
                               goals: Dict[int, Any]) -> List[Agent]:
        """转换为PureECBS的Agent格式"""
        ecbs_agents = []
        
        for aid in agent_ids:
            if aid not in starts:
                continue
                
            start_traj_point = starts[aid]
            goal_spec = goals.get(aid, {})
            
            # 解析目标位置
            goal_x, goal_y = self._parse_goal_position(goal_spec, start_traj_point)
            
            # 转换为网格坐标
            start_gx, start_gy = self.st_map.to_grid(start_traj_point.x, start_traj_point.y)
            goal_gx, goal_gy = self.st_map.to_grid(goal_x, goal_y)
            
            # 创建PureECBS Agent
            ecbs_agent = Agent(
                start=Node(start_gx, start_gy),
                goal=Node(goal_gx, goal_gy),
                id=aid,
                priority=1.0,
                max_speed=6.0,
                max_accel=2.0,
                max_steer=0.6,
                wheelbase=2.8,
                length=5.0,
                width=2.5
            )
            
            ecbs_agents.append(ecbs_agent)
            
        self.logger.debug(f"转换了 {len(ecbs_agents)} 个ECBS智能体")
        return ecbs_agents
    
    def _parse_goal_position(self, goal_spec: Any, start_point: TrajPoint) -> Tuple[float, float]:
        """解析目标位置，支持多种格式"""
        if isinstance(goal_spec, dict):
            if "goal_type" in goal_spec and goal_spec["goal_type"] == "point":
                data = goal_spec.get("data", {})
                # 默认为网格坐标，转换为世界坐标
                gx, gy = int(data.get("x", 0)), int(data.get("y", 0))
                return self.st_map.to_world_center(gx, gy)
            elif "goal_type" in goal_spec and goal_spec["goal_type"] == "point_world":
                data = goal_spec.get("data", {})
                return float(data.get("x", start_point.x)), float(data.get("y", start_point.y))
            elif "x" in goal_spec and "y" in goal_spec:
                # 直接坐标格式
                return float(goal_spec["x"]), float(goal_spec["y"])
        elif isinstance(goal_spec, (list, tuple)) and len(goal_spec) >= 2:
            return float(goal_spec[0]), float(goal_spec[1])
        
        # 默认返回起点位置
        return start_point.x, start_point.y
    
    def _add_frozen_occupancies(self, frozen_occupancies: Dict[int, List[VehicleState]], t0: float):
        """添加frozen占用（续租智能体的轨迹约束）"""
        for agent_id, trajectory in frozen_occupancies.items():
            # 转换为绝对时间
            abs_trajectory = []
            for state in trajectory:
                abs_state = VehicleState(
                    x=state.x, y=state.y, theta=state.theta,
                    v=state.v, t=t0 + state.t,  # 转换为绝对时间
                    steer=state.steer, acceleration=state.acceleration
                )
                abs_trajectory.append(abs_state)
            
            # 添加到时空地图
            self.st_map.add_agent_trajectory(agent_id, abs_trajectory, safety_radius=3.0)
            
        self.logger.debug(f"添加了 {len(frozen_occupancies)} 个续租智能体的占用约束")
    
    def _convert_to_crd_trajectories(self, ecbs_solution: Dict[int, List[VehicleState]], 
                                   t0: float, agent_ids: List[int]) -> Dict[int, List[TrajPoint]]:
        """转换ECBS解为CRD轨迹格式"""
        ref_by_agent = {}
        
        for aid in agent_ids:
            if aid not in ecbs_solution:
                continue
                
            ecbs_traj = ecbs_solution[aid]
            crd_traj = []
            
            for state in ecbs_traj:
                # 转换为绝对时间和世界坐标
                traj_point = TrajPoint(
                    x=float(state.x),
                    y=float(state.y), 
                    theta=float(state.theta),
                    v=float(state.v),
                    t=t0 + float(state.t)  # 转换为绝对时间
                )
                crd_traj.append(traj_point)
            
            # 确保时间严格递增
            crd_traj.sort(key=lambda p: p.t)
            ref_by_agent[aid] = crd_traj
            
        self.logger.debug(f"转换了 {len(ref_by_agent)} 条CRD轨迹")
        return ref_by_agent


def build_engine(cfg: DemoConfig, st_map: SpaceTimeMapAPI, logger: logging.Logger) -> CRDEngine:
    crd_cfg = cfg.to_crd_config()
    
    # 优先使用CRD模块自带的PreciseECBSWindowPlanner
    if HAS_INTEGRATED_PLANNER:
        try:
            # ✅ 规划器参数与 PureECBS 对齐
            planner = PreciseECBSWindowPlanner(
                space_time_map=st_map.get_sipp_map(),
                w_subopt=crd_cfg.w_subopt,
                eps_ll=crd_cfg.eps_ll,                # ✅ 透传 eps_ll
                safety_radius=crd_cfg.safety_radius   # ✅ 不要再传 space_margin
            )
            logger.info("[R2] 使用CRD模块的PreciseECBSWindowPlanner")
        except Exception as e:
            logger.warning(f"[R2] CRD的PreciseECBSWindowPlanner初始化失败: {e}")
            logger.info("[R2] 回退到本地实现的CompletePureECBSPlanner")
            planner = CompletePureECBSPlanner(crd_cfg, st_map, logger=logger)
    else:
        planner = CompletePureECBSPlanner(crd_cfg, st_map, logger=logger)
        logger.info("[R2] 使用本地实现的CompletePureECBSPlanner")
    
    # 创建CRDEngine，传入SIPP地图
    engine = CRDEngine(crd_cfg, planner, st_map.get_sipp_map())
    return engine

# =========================
# 露天矿路口仿真逻辑
# =========================

def initial_pose_from_portal(st_map: SpaceTimeMapAPI, portal_id: int, goal_portal_id: int, t0: float) -> TrajPoint:
    """根据起点和终点Portal计算初始车辆姿态，朝向角指向目标"""
    start_portal = st_map.portals[portal_id]
    goal_portal = st_map.portals[goal_portal_id]
    
    # 起点世界坐标
    xw, yw = st_map.to_world_center(start_portal.x, start_portal.y)
    
    # 计算朝向角：从起点指向终点
    goal_xw, goal_yw = st_map.to_world_center(goal_portal.x, goal_portal.y)
    dx = goal_xw - xw
    dy = goal_yw - yw
    
    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        theta = 0.0  # 起终点重合，默认朝向
    else:
        theta = math.atan2(dy, dx)
    
    return TrajPoint(x=xw, y=yw, theta=theta, v=1.0, t=t0)  # 初始速度1.0m/s

@dataclass
class IntersectionState:
    """路口状态管理"""
    active_vehicles: int = 0        # 当前路口内车辆数
    departed_vehicles: int = 0      # 累计离开车辆数
    next_spawn_tick: int = 0        # 下次生成车辆的tick
    next_vehicle_id: int = 1        # 下个车辆ID
    spawn_interval_range: Tuple[int, int] = (5, 7)  # 生成间隔范围
    max_concurrent: int = 5         # 最大并发车辆数
    total_target: int = 12          # 目标总车辆数

def should_spawn_vehicle(intersection: IntersectionState, current_tick: int) -> bool:
    """判断是否应该生成新车辆"""
    # 第一轮特殊处理：同时生成4台车
    if current_tick == 0:
        return intersection.active_vehicles == 0 and intersection.departed_vehicles < intersection.total_target
    
    # 后续按正常间隔生成
    return (current_tick >= intersection.next_spawn_tick and 
            intersection.active_vehicles < intersection.max_concurrent and
            intersection.departed_vehicles < intersection.total_target)

def select_random_portals(portals: List[Portal]) -> Tuple[int, int]:
    """随机选择起点和终点Portal（确保不同）"""
    import random
    
    if len(portals) < 2:
        raise ValueError("至少需要2个Portal才能进行仿真")
    
    start_idx = random.randint(0, len(portals) - 1)
    available_goals = [i for i in range(len(portals)) if i != start_idx]
    goal_idx = random.choice(available_goals)
    
    return portals[start_idx].id, portals[goal_idx].id

def select_initial_vehicle_pairs(portals: List[Portal]) -> List[Tuple[int, int]]:
    """为第一轮生成4台车辆选择不重复的起点-终点对"""
    import random
    
    if len(portals) < 4:
        # 如果Portal不足4个，允许部分重复但起终点不同
        pairs = []
        for _ in range(4):
            start_id, goal_id = select_random_portals(portals)
            pairs.append((start_id, goal_id))
        return pairs
    
    # Portal充足时，尽量避免重复起点
    portal_ids = [p.id for p in portals]
    random.shuffle(portal_ids)
    
    pairs = []
    used_starts = set()
    
    for i in range(4):
        # 选择未使用的起点
        available_starts = [pid for pid in portal_ids if pid not in used_starts]
        if not available_starts:
            available_starts = portal_ids  # 重置，允许重复
        
        start_id = random.choice(available_starts)
        used_starts.add(start_id)
        
        # 选择不同的终点
        available_goals = [pid for pid in portal_ids if pid != start_id]
        goal_id = random.choice(available_goals)
        
        pairs.append((start_id, goal_id))
    
    return pairs

def spawn_vehicle_if_needed(engine: CRDEngine, st_map: SpaceTimeMapAPI, 
                           portals: List[Portal], intersection: IntersectionState,
                           current_tick: int, logger: logging.Logger) -> None:
    """根据路口状态动态生成车辆"""
    
    if not should_spawn_vehicle(intersection, current_tick):
        return
    
    try:
        # 第一轮特殊处理：同时生成4台车
        if current_tick == 0:
            logger.info("[路口仿真] 第一轮：同时生成4台车辆进入路口")
            
            # 生成4个不重复的起点-终点对
            vehicle_pairs = select_initial_vehicle_pairs(portals)
            
            for i, (start_portal_id, goal_portal_id) in enumerate(vehicle_pairs):
                # 创建车辆初始状态
                pose0 = initial_pose_from_portal(st_map, start_portal_id, goal_portal_id, engine.timebase.t_global)
                
                # 设置目标
                goal_portal = st_map.portals[goal_portal_id]
                goal_spec = {
                    "goal_type": "point_world",
                    "data": {
                        "x": float(goal_portal.x * st_map.resolution + 0.5 * st_map.resolution),
                        "y": float(goal_portal.y * st_map.resolution + 0.5 * st_map.resolution)
                    }
                }
                
                # 添加车辆到CRD系统
                vehicle_id = intersection.next_vehicle_id
                engine.add_agent(vehicle_id, pose0, goal_spec)
                
                # 更新路口状态
                intersection.active_vehicles += 1
                intersection.next_vehicle_id += 1
                
                logger.info(f"[路口仿真] 车辆{vehicle_id}进入路口: Portal{start_portal_id} -> Portal{goal_portal_id} @ t={pose0.t:.2f}s")
            
            # 设置下次生成时间
            import random
            interval = random.randint(*intersection.spawn_interval_range)
            intersection.next_spawn_tick = current_tick + interval
            
            logger.info(f"[路口状态] 第一轮完成：当前车辆:{intersection.active_vehicles}/{intersection.max_concurrent}, 已离开:{intersection.departed_vehicles}/{intersection.total_target}")
        
        else:
            # 后续正常单车生成
            # 随机选择起点和终点Portal
            start_portal_id, goal_portal_id = select_random_portals(portals)
            
            # 创建车辆初始状态
            pose0 = initial_pose_from_portal(st_map, start_portal_id, goal_portal_id, engine.timebase.t_global)
            
            # 设置目标
            goal_portal = st_map.portals[goal_portal_id]
            goal_spec = {
                "goal_type": "point_world",
                "data": {
                    "x": float(goal_portal.x * st_map.resolution + 0.5 * st_map.resolution),
                    "y": float(goal_portal.y * st_map.resolution + 0.5 * st_map.resolution)
                }
            }
            
            # 添加车辆到CRD系统
            vehicle_id = intersection.next_vehicle_id
            engine.add_agent(vehicle_id, pose0, goal_spec)
            
            # 更新路口状态
            intersection.active_vehicles += 1
            intersection.next_vehicle_id += 1
            
            # 设置下次生成时间（随机间隔）
            import random
            interval = random.randint(*intersection.spawn_interval_range)
            intersection.next_spawn_tick = current_tick + interval
            
            logger.info(f"[路口仿真] 车辆{vehicle_id}进入路口: Portal{start_portal_id} -> Portal{goal_portal_id} @ t={pose0.t:.2f}s")
            logger.info(f"[路口状态] 当前车辆:{intersection.active_vehicles}/{intersection.max_concurrent}, 已离开:{intersection.departed_vehicles}/{intersection.total_target}")
        
    except Exception as e:
        logger.error(f"[路口仿真] 车辆生成失败: {e}")

def update_intersection_state(engine: CRDEngine, intersection: IntersectionState, 
                            logger: logging.Logger) -> None:
    """更新路口状态，处理离开的车辆"""
    
    arrived_count = sum(1 for agent_state in engine.agents.values() if agent_state.arrived)
    departed_this_step = arrived_count - intersection.departed_vehicles
    
    if departed_this_step > 0:
        intersection.departed_vehicles = arrived_count
        intersection.active_vehicles = len(engine.agents) - arrived_count
        
        logger.info(f"[路口状态] {departed_this_step}台车辆离开路口")
        logger.info(f"[路口状态] 当前车辆:{intersection.active_vehicles}/{intersection.max_concurrent}, 已离开:{intersection.departed_vehicles}/{intersection.total_target}")

def check_agent_arrivals(engine: CRDEngine, st_map: SpaceTimeMapAPI, 
                        intersection: IntersectionState, logger: logging.Logger) -> None:
    """检查智能体是否到达目标并标记为已离开路口"""
    
    arrival_tolerance = 2.0  # 到达容忍距离（米）
    
    for agent_id, agent_state in engine.agents.items():
        if agent_state.arrived:
            continue
            
        # 获取当前位置
        current_pos = agent_state.pose
        
        # 获取目标位置
        goal_spec = agent_state.goal
        
        # 解析目标坐标
        if isinstance(goal_spec, dict):
            if goal_spec.get('goal_type') == 'point_world':
                goal_x = float(goal_spec['data']['x'])
                goal_y = float(goal_spec['data']['y'])
            else:
                goal_x = float(goal_spec.get('x', current_pos.x))
                goal_y = float(goal_spec.get('y', current_pos.y))
        else:
            continue  # 无法解析的目标格式
        
        # 计算距离
        distance = math.sqrt((current_pos.x - goal_x)**2 + (current_pos.y - goal_y)**2)
        
        # 检查是否到达
        if distance <= arrival_tolerance:
            engine.mark_arrived(agent_id)
            logger.info(f"[路口仿真] 车辆{agent_id}到达目标并离开路口: 距离={distance:.2f}m")
            
            # 找到对应的Portal ID用于日志
            arrived_portal_id = None
            for portal_id, portal in st_map.portals.items():
                portal_world_x, portal_world_y = st_map.to_world_center(portal.x, portal.y)
                if abs(portal_world_x - goal_x) < 1.0 and abs(portal_world_y - goal_y) < 1.0:
                    arrived_portal_id = portal_id
                    break
            
            if arrived_portal_id is not None:
                logger.info(f"[路口仿真] 车辆{agent_id}到达Portal{arrived_portal_id}")
        elif distance > 100.0:  # 调试：如果距离过大，输出信息
            logger.debug(f"[调试] 车辆{agent_id} 当前位置:({current_pos.x:.2f},{current_pos.y:.2f}) 目标:({goal_x:.2f},{goal_y:.2f}) 距离:{distance:.2f}m")

def goal_from_json(goal_entry: Any, st_map: SpaceTimeMapAPI) -> Any:
    """
    将 JSON 中的目标转换成 PureECBS 低层期望的目标对象。
    默认把 (x,y) 当作栅格坐标并转换为世界坐标；如需保持栅格系，请自行改动。
    """
    if isinstance(goal_entry, dict) and goal_entry.get("goal_type") == "point":
        gx, gy = int(goal_entry["data"]["x"]), int(goal_entry["data"]["y"])
        xw, yw = st_map.to_world_center(gx, gy)
        return {"goal_type": "point_world", "data": {"x": xw, "y": yw}}
    return goal_entry  # 其他类型保持原样（由 PureECBS 解释）

def spawn_agents_according_to_schedule(engine: CRDEngine,
                                       st_map: SpaceTimeMapAPI,
                                       portals: List[Portal],
                                       spawn_schedule: List[Tuple[int, int, int]],
                                       goals_by_agent: Dict[int, Any],
                                       tick: int,
                                       logger: logging.Logger) -> None:
    for (t_sp, aid, pid) in spawn_schedule:
        if t_sp == tick:
            pose0 = initial_pose_from_portal(st_map, pid, engine.timebase.t_global)
            goal_spec = goal_from_json(goals_by_agent.get(aid, {"goal_type":"point","data":{"x": portals[pid].x, "y": portals[pid].y}}), st_map)
            engine.add_agent(aid, pose0, goal_spec)
            logger.info(f"[R2] Spawned agent {aid} at portal {pid} @ t={pose0.t:.2f}")

# =========================
# 命令行参数解析
# =========================

def run(cfg: DemoConfig) -> None:
    logging.basicConfig(
        level=getattr(logging, cfg.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("R2")

    if cfg.scenario_path is None or not os.path.exists(cfg.scenario_path):
        raise FileNotFoundError("请提供 --scenario 场景 JSON 路径。")

    # 加载地图和Portal
    gm, portals = load_map_from_json(cfg.scenario_path)
    
    if len(portals) < 2:
        raise ValueError("路口仿真至少需要2个Portal")
    
    # 构建时空地图和CRD引擎
    st_map = SpaceTimeMapAPI(gm, portals)
    engine = build_engine(cfg, st_map, logger)
    
    # 初始化路口仿真状态
    intersection = IntersectionState(
        max_concurrent=5,    # 路口最大并发车辆数
        total_target=12,     # 目标总离开车辆数
        spawn_interval_range=(5, 7)  # 生成间隔5-7个心跳
    )
    
    logger.info("[露天矿路口仿真] 仿真开始")
    logger.info(f"[仿真参数] 最大并发:{intersection.max_concurrent}台, 目标车辆:{intersection.total_target}台")
    logger.info(f"[仿真参数] Portal数量:{len(portals)}, 生成间隔:{intersection.spawn_interval_range[0]}-{intersection.spawn_interval_range[1]}心跳")
    
    # 设置随机种子以便复现
    import random
    random.seed(cfg.seed)
    
    # 主仿真循环
    t0_wall = time.time()
    for tick in range(cfg.max_ticks):
        # 1. 动态生成车辆
        spawn_vehicle_if_needed(engine, st_map, portals, intersection, tick, logger)
        
        # 2. 执行一个心跳的CRD协调
        engine.step()
        
        # 3. 检查车辆到达情况
        check_agent_arrivals(engine, st_map, intersection, logger)
        
        # 4. 更新路口状态（处理离开的车辆）
        update_intersection_state(engine, intersection, logger)
        
        # 5. 检查仿真完成条件
        if check_simulation_complete(intersection):
            logger.info(f"[露天矿路口仿真] 仿真完成! 累计{intersection.departed_vehicles}台车辆安全离开路口")
            break
        
        # 6. 调试输出智能体状态
        if tick % 5 == 0:  # 每5个tick输出一次调试信息
            debug_agent_states(engine, st_map, logger)
        
        # 7. 定期输出仿真状态
        if tick % 20 == 0 or tick < 10:
            current_time = engine.timebase.t_global
            logger.info(f"[仿真进度] Tick={tick}, t={current_time:.1f}s, 活跃车辆:{intersection.active_vehicles}, 已离开:{intersection.departed_vehicles}")
            
            # 输出当前活跃车辆的详细状态
            active_agents = [aid for aid, st in engine.agents.items() if not st.arrived]
            if active_agents:
                logger.info(f"[活跃车辆] {active_agents}")
                for aid in active_agents[:3]:  # 只显示前3个，避免日志过长
                    agent = engine.agents[aid]
                    logger.info(f"  车辆{aid}: 位置({agent.pose.x:.1f},{agent.pose.y:.1f}), 速度{agent.pose.v:.1f}m/s, 轨迹长度{len(agent.ref_traj)}")
    
    else:
        # 达到最大tick数但未完成目标
        logger.warning(f"[露天矿路口仿真] 达到最大仿真时长 {cfg.max_ticks} ticks")
        logger.warning(f"[最终状态] 已离开:{intersection.departed_vehicles}/{intersection.total_target}, 活跃:{intersection.active_vehicles}")

    simulation_time = time.time() - t0_wall
    logger.info(f"[仿真统计] 总仿真时间: {simulation_time:.2f}s, 仿真tick数: {tick+1}")
    
    # 输出详细统计
    dump_simulation_results(cfg, engine, intersection, simulation_time, logger)

def check_simulation_complete(intersection: IntersectionState) -> bool:
    """检查仿真是否完成"""
    return intersection.departed_vehicles >= intersection.total_target

def debug_agent_states(engine: CRDEngine, st_map: SpaceTimeMapAPI, logger: logging.Logger) -> None:
    """调试输出智能体状态信息"""
    if logger.level > logging.DEBUG:
        return
        
    for agent_id, agent_state in engine.agents.items():
        if agent_state.arrived:
            continue
            
        current_pos = agent_state.pose
        goal_spec = agent_state.goal
        
        # 解析目标
        if isinstance(goal_spec, dict):
            if goal_spec.get('goal_type') == 'point_world':
                goal_x = float(goal_spec['data']['x'])
                goal_y = float(goal_spec['data']['y'])
                goal_str = f"({goal_x:.1f},{goal_y:.1f})"
            else:
                goal_str = str(goal_spec)
        else:
            goal_str = str(goal_spec)
        
        logger.debug(f"[状态] 车辆{agent_id}: 位置({current_pos.x:.1f},{current_pos.y:.1f}) -> 目标{goal_str}, 轨迹长度={len(agent_state.ref_traj)}")

def dump_simulation_results(cfg: DemoConfig, engine: CRDEngine, intersection: IntersectionState, 
                          simulation_time: float, logger: logging.Logger) -> None:
    """输出仿真结果和统计数据"""
    os.makedirs(cfg.out_dir, exist_ok=True)
    
    # CRD轨迹数据
    trajs = engine.dump()
    metrics = engine.metrics()
    
    # 路口仿真统计
    intersection_stats = {
        "simulation_time_seconds": simulation_time,
        "total_vehicles_departed": intersection.departed_vehicles,
        "target_vehicles": intersection.total_target,
        "max_concurrent_vehicles": intersection.max_concurrent,
        "final_active_vehicles": intersection.active_vehicles,
        "completion_rate": intersection.departed_vehicles / intersection.total_target,
        "average_throughput_per_minute": (intersection.departed_vehicles / (simulation_time / 60)) if simulation_time > 0 else 0
    }
    
    if cfg.save_json:
        # 保存CRD轨迹
        with open(os.path.join(cfg.out_dir, "trajectories.json"), "w", encoding="utf-8") as f:
            json.dump({str(k): [asdict(p) for p in v] for k, v in trajs.items()}, f, ensure_ascii=False, indent=2)
        
        # 保存CRD性能指标
        with open(os.path.join(cfg.out_dir, "crd_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(metrics, f, ensure_ascii=False, indent=2)
        
        # 保存路口仿真统计
        with open(os.path.join(cfg.out_dir, "intersection_stats.json"), "w", encoding="utf-8") as f:
            json.dump(intersection_stats, f, ensure_ascii=False, indent=2)
            
        logger.info(f"[仿真输出] 结果已保存到 {cfg.out_dir}")
    
    # 输出关键统计到控制台
    logger.info("=" * 50)
    logger.info("露天矿路口仿真最终统计")
    logger.info("=" * 50)
    logger.info(f"仿真总时长: {simulation_time:.2f}秒")
    logger.info(f"车辆通过情况: {intersection.departed_vehicles}/{intersection.total_target} ({intersection_stats['completion_rate']*100:.1f}%)")
    logger.info(f"平均通行效率: {intersection_stats['average_throughput_per_minute']:.2f} 车辆/分钟")
    logger.info(f"CRD性能指标:")
    logger.info(f"  - 总续租请求: {metrics.get('total_renewals', 0)}")
    logger.info(f"  - 局部修复次数: {metrics.get('total_repairs', 0)}")
    logger.info(f"  - 安全干预次数: {metrics.get('total_cbf_interventions', 0)}")
    logger.info("=" * 50)

def parse_args(argv: Optional[List[str]] = None) -> DemoConfig:
    p = argparse.ArgumentParser(description="R2 Demo for CRD + PureECBS on teleport-portal maps (Enhanced Timing)")
    p.add_argument("--scenario", type=str, required=True, help="Path to scenario JSON")
    p.add_argument("--out", type=str, default="./r2_outputs")
    p.add_argument("--ticks", type=int, default=2000)
    
    # 分离的时间参数
    p.add_argument("--dt", type=float, default=0.4, help="Planning time step (search granularity)")
    p.add_argument("--heartbeat", type=float, default=1.2, help="CRD coordination interval (3*dt)")
    p.add_argument("--W", type=float, default=7.2, help="Window length (6 heartbeats)")
    p.add_argument("--H", type=float, default=2.4, help="Rolling period (2 heartbeats)")
    
    # 统一的规划参数
    p.add_argument("--w", type=float, default=1.2, help="ECBS suboptimality bound")
    p.add_argument("--eps_ll", type=float, default=1.0, help="Low-level epsilon")
    p.add_argument("--safety_radius", type=float, default=3.0, help="Vehicle safety radius")
    p.add_argument("--time_limit", type=float, default=0.5)
    p.add_argument("--log", type=str, default="INFO")
    p.add_argument("--save_json", action="store_true")
    p.add_argument("--save_csv", action="store_true")
    p.add_argument("--save_mp4", action="store_true")
    
    args = p.parse_args(argv)
    return DemoConfig(
        scenario_path=args.scenario,
        out_dir=args.out,
        max_ticks=args.ticks,
        dt=args.dt,
        heartbeat_interval=args.heartbeat,
        W=args.W, H=args.H,
        w_subopt=args.w, 
        eps_ll=args.eps_ll,
        safety_radius=args.safety_radius,
        time_limit=args.time_limit,
        log_level=args.log,
        save_json=args.save_json, 
        save_csv=args.save_csv, 
        save_mp4=args.save_mp4,
    )

if __name__ == "__main__":
    run(parse_args())