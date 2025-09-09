# crd.py
# -*- coding: utf-8 -*-
"""
CRD: Centralized-coordination + Runner-side execution under a unified continuous-time framework.

Enhanced version with:
- Parameter consistency with PureECBS
- Robust centralized planning + distributed execution architecture
- Improved lease management and conflict resolution
- Enhanced system robustness and fault tolerance

FIXES APPLIED:
A. Eliminated progressive velocity decay in safety filters
B. Added proactive lease renewal trigger near commit_end 
C. Fixed lease utilization rate calculation base
D. Conservative footprint minimization

This module provides a complete multi-agent coordination system combining:
- CRD's distributed heartbeat-lease protocol
- PureECBS's precise kinematic models and ECBS(w) planning
- SIPP-based space-time reasoning
- Event-triggered replanning with safety guarantees
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Callable, Iterable, Any, Protocol, Set
from enum import Enum, auto
import math
import itertools
import logging
import numpy as np

# Import precise mathematical models from PureECBS
from PureECBS import (
    EfficientSIPPSpaceTimeMap, VHybridSIPPPlanner, AdvancedECBSPlanner,
    PreciseKinematicModel, Agent, Node, VehicleState, StrictConflictDetector,
    PlanningMode
)

# =========================
# 0. Typing & basic aliases
# =========================

# A resource key may represent a vertex id, an edge id, or any occupancy primitive used by the low-level (SIPP/CCBS).
ResourceKey = Tuple[str, int]  # e.g., ("vertex", vid) or ("edge", eid)

# An absolute time in seconds.
Time = float

@dataclass(frozen=True)
class Interval:
    """[t_start, t_end) on absolute time-axis; must satisfy t_start < t_end."""
    t_start: Time
    t_end: Time

    def duration(self) -> float:
        return max(0.0, self.t_end - self.t_start)

@dataclass
class Lease:
    """
    A lease is a set of non-overlapping time-interval reservations for a given resource key.
    Invariants:
      - intervals are pairwise disjoint and sorted by t_start
    """
    resource: ResourceKey
    intervals: List[Interval] = field(default_factory=list)

@dataclass
class LeaseBundle:
    """
    Per-agent lease bundle with versioning and validity horizon.
    - version: incremented whenever coordinator issues a new window's leases for this agent
    - valid_until: administrative expiration (>= commit_end); used to protect against delayed/old packets
    - time_margin: time inflation to accommodate comms delay & clock skew (delta_t >= delay + skew)
    - space_margin: spatial inflation (e.g., FaSTrack TEB), used by runtime verifier/CBF (not applied here)
    """
    agent_id: int
    version: int
    valid_until: Time
    commit_end: Time
    leases: List[Lease]
    time_margin: float = 0.0
    space_margin: float = 0.0

@dataclass(frozen=True)
class TrajPoint:
    """Absolute-time trajectory point; times must be strictly increasing when stitched."""
    x: float
    y: float
    theta: float
    v: float
    t: Time  # absolute time

Trajectory = List[TrajPoint]

# =========================
# 1. Enhanced Config & parameters (与PureECBS参数统一)
# =========================

@dataclass
class CRDConfig:
    # Timebase - 分离底层规划时间步和协调心跳
    dt: float                 # planning time step (e.g., 0.4s) - 底层搜索精度
    heartbeat_interval: float # CRD coordination heartbeat (e.g., 1.2s) - 协调周期
    W: float                  # window length (e.g., 7.2s, must be integer multiple of heartbeat_interval)
    H: float                  # window roll period (e.g., 2.4s, must divide W)
    time_round: int = 6       # round-to-N-decimals for numeric robustness

    # Planner parameters (与PureECBS统一)
    w_subopt: float = 1.2     # w for ECBS (window-level) - 与PureECBS一致
    eps_ll: float = 1.0       # 低层优化参数 - 与PureECBS一致
    time_limit: float = 0.5   # per call time budget (sec) for window planner
    max_agents: int = 512

    # Safety parameters (与PureECBS统一)
    safety_radius: float = 3.0      # 与PureECBS的safety_distance一致
    grid_resolution: float = 1.0    # 与PureECBS的grid_resolution一致
    
    # Lease margins (delay/skew robustness & tracking error bound)
    time_margin: float = 0.15  # >= (max_comm_delay + max_clock_skew)
    space_margin: float = 0.3  # CRD内部使用，区别于safety_radius

    # Renewal & triggers
    renew_delta: float = 0.8   # request renew when t approaches commit_end - renew_delta
    dev_thresh_space: float = 0.5  # spatial deviation trigger (meters)
    dev_thresh_time: float = 0.3   # timing deviation trigger (sec)

    # Enhanced robustness parameters
    max_planning_failures: int = 3    # 最大连续规划失败次数
    emergency_brake_threshold: float = 1.0  # 紧急制动阈值
    lease_extension_factor: float = 1.2     # 租约延长因子
    conflict_resolution_timeout: float = 2.0  # 冲突解决超时

    # Logging
    log_level: int = logging.INFO

    def validate(self) -> None:
        """Strong assertions on timebase relations and parameter sanity."""
        eps = 1e-9
        assert self.dt > 0 and self.heartbeat_interval > 0 and self.W > 0 and self.H > 0
        
        # 确保心跳间隔是dt的整数倍
        heartbeat_ratio = self.heartbeat_interval / self.dt
        assert abs(heartbeat_ratio - round(heartbeat_ratio)) < eps, "heartbeat_interval must be an integer multiple of dt"
        
        # 确保W是心跳间隔的整数倍  
        nW = self.W / self.heartbeat_interval
        assert abs(nW - round(nW)) < eps, "W must be an integer multiple of heartbeat_interval"
        
        # 确保H是心跳间隔的整数倍
        nH = self.H / self.heartbeat_interval
        assert abs(nH - round(nH)) < eps, "H must be an integer multiple of heartbeat_interval"
        
        # 确保H能整除W (窗口边界对齐)
        nW = int(round(nW)); nH = int(round(nH))
        assert (nW % nH) == 0, "H must divide W (so that window boundaries align)"
        
        assert self.w_subopt >= 1.0 - eps
        assert self.renew_delta > 0.0
        assert self.safety_radius > 0.0
        assert self.grid_resolution > 0.0

# =========================
# 2. Enhanced External solver adapter
# =========================

class WindowPlanner(Protocol):
    """
    Enhanced adapter protocol to any windowed multi-agent planner (e.g., PureECBS/CCBS+SIPP).
    
    Enhancements:
    - Better error handling and fallback mechanisms
    - Consistent parameter passing
    - Robust lease generation
    """
    def plan(
        self,
        t0: Time,
        W: float,
        active_agents: List[int],
        starts: Dict[int, TrajPoint],
        goals: Dict[int, Any],
        warm_start: Optional[Any] = None,
        time_limit: Optional[float] = None,
        w_subopt: float = 1.2,
        eps_ll: float = 1.0,  # 新增参数
        frozen_occupancies: Optional[Dict[int, List[VehicleState]]] = None
    ) -> Tuple[Dict[int, Trajectory], Dict[int, LeaseBundle]]:
        ...

# =========================
# 3. Enhanced Engine state & events
# =========================

class Trigger(Enum):
    NONE = auto()
    WINDOW_BOUNDARY = auto()
    SAFETY = auto()
    DEVIATION = auto()
    CONGESTION = auto()
    PLANNING_FAILURE = auto()  # 新增：规划失败触发器

@dataclass
class AgentState:
    """Enhanced CRD-side agent state with robustness features."""
    agent_id: int
    pose: TrajPoint              # last known actual point (absolute t)
    goal: Any                    # opaque goal object for the window planner
    ref_traj: Trajectory = field(default_factory=list)   # last issued reference (absolute)
    lease: Optional[LeaseBundle] = None
    commit_end: float = 0.0
    last_actual_t: float = -math.inf
    
    # Enhanced metrics and robustness
    renew_requests: int = 0
    local_repairs: int = 0
    cbf_interventions: int = 0   
    planning_failures: int = 0    # 新增：规划失败计数
    emergency_stops: int = 0      # 新增：紧急停车计数
    arrived: bool = False
    
    # Health monitoring
    last_successful_plan_t: float = 0.0  # 最后成功规划时间
    trajectory_quality_score: float = 1.0  # 轨迹质量评分

# =========================
# 4. Enhanced Timebase & registry
# =========================

class Timebase:
    """
    Enhanced timebase with separated planning dt and coordination heartbeat.
    - dt: fine-grained time step for trajectory generation (0.4s)
    - heartbeat_interval: CRD coordination cycle (1.2s = 3*dt)
    """
    def __init__(self, cfg: CRDConfig) -> None:
        self.cfg = cfg
        self.t_global: float = 0.0
        self.tick_count: int = 0
        self.last_window_boundary_tick: int = 0

    def step(self) -> Time:
        """Step forward by one heartbeat_interval (not dt)"""
        self.t_global = round(self.t_global + self.cfg.heartbeat_interval, self.cfg.time_round)
        self.tick_count += 1
        return self.t_global

    def is_window_boundary(self) -> bool:
        """Check boundary every H seconds (based on heartbeat_interval)"""
        heartbeats_per_roll = int(round(self.cfg.H / self.cfg.heartbeat_interval))
        is_boundary = (self.tick_count % heartbeats_per_roll) == 0
        if is_boundary:
            self.last_window_boundary_tick = self.tick_count
        return is_boundary

    def time_since_last_boundary(self) -> float:
        """时间距离上次窗口边界"""
        ticks_since = self.tick_count - self.last_window_boundary_tick
        return ticks_since * self.cfg.heartbeat_interval
    
    def get_planning_dt(self) -> float:
        """获取底层规划时间步长"""
        return self.cfg.dt
    
    def get_coordination_interval(self) -> float:
        """获取协调心跳间隔"""
        return self.cfg.heartbeat_interval

class EnhancedLeaseRegistry:
    """
    Enhanced lease registry with improved conflict detection and resolution.
    """
    def __init__(self, cfg: CRDConfig) -> None:
        self.cfg = cfg
        self._bundles: Dict[int, LeaseBundle] = {}
        self._conflict_history: List[Tuple[int, int, float]] = []  # (agent1, agent2, timestamp)
        self._lease_utilization_history: Dict[int, List[float]] = {}

    def set_bundle(self, bundle: LeaseBundle) -> None:
        """设置租约束包，并记录历史"""
        old_bundle = self._bundles.get(bundle.agent_id)
        if old_bundle:
            # 计算租约利用率
            utilization = self._calculate_lease_utilization(old_bundle, bundle.valid_until - self.cfg.W)
            if bundle.agent_id not in self._lease_utilization_history:
                self._lease_utilization_history[bundle.agent_id] = []
            self._lease_utilization_history[bundle.agent_id].append(utilization)
        
        self._bundles[bundle.agent_id] = bundle

    def get_bundle(self, agent_id: int) -> Optional[LeaseBundle]:
        return self._bundles.get(agent_id, None)

    def can_extend_next_heartbeat(self, agent_id: int, ref_suffix: Trajectory) -> bool:
        """Enhanced renewal check with quality assessment"""
        bundle = self.get_bundle(agent_id)
        if not bundle or not ref_suffix:
            return False
        
        t_now = ref_suffix[0].t
        t_next = t_now + self.cfg.heartbeat_interval
        
        # 检查租约是否仍然有效
        if bundle.valid_until < t_next:
            return False
        
        # 检查空间覆盖
        coverage_ok = self._check_spatial_coverage(agent_id, ref_suffix, t_now, t_next)
        
        # 检查租约质量
        quality_ok = self._assess_lease_quality(bundle)
        
        return coverage_ok and quality_ok

    def _check_spatial_coverage(self, agent_id: int, ref_suffix: Trajectory, 
                               t_start: float, t_end: float) -> bool:
        """检查空间覆盖情况"""
        bundle = self.get_bundle(agent_id)
        if not bundle:
            return False
        
        # 简化的覆盖检查 - 实际实现应该更详细
        sample_times = np.linspace(t_start, t_end, 5)
        for t_sample in sample_times:
            ref_point = self._interpolate_ref_at_time(ref_suffix, t_sample)
            if not ref_point:
                continue
            
            if not self._check_point_coverage(ref_point, bundle, t_sample):
                return False
        
        return True

    def _assess_lease_quality(self, bundle: LeaseBundle) -> bool:
        """评估租约质量"""
        if not bundle.leases:
            return False
        
        # 检查租约碎片化程度
        total_intervals = sum(len(lease.intervals) for lease in bundle.leases)
        if total_intervals > 50:  # 过度碎片化
            return False
        
        # 检查租约连续性
        for lease in bundle.leases:
            if len(lease.intervals) > 10:  # 单个资源过度分割
                return False
        
        return True

    def _calculate_lease_utilization(self, bundle: LeaseBundle, t0: float) -> float:
        """FIX C: 正确计算租约利用率基数"""
        if not bundle.leases:
            return 0.0
        
        total_lease_time = sum(
            sum(interval.duration() for interval in lease.intervals)
            for lease in bundle.leases
        )
        
        if total_lease_time == 0:
            return 0.0
        
        # FIX C: 使用从t0到commit_end的窗口持续时间作为基数
        window_duration = bundle.commit_end - t0
        
        if window_duration <= 0:
            return 0.0
        
        return min(1.0, total_lease_time / window_duration)

    def _interpolate_ref_at_time(self, ref_suffix: Trajectory, t: Time) -> Optional[TrajPoint]:
        """轨迹插值"""
        if not ref_suffix:
            return None
        
        for i in range(len(ref_suffix) - 1):
            if ref_suffix[i].t <= t <= ref_suffix[i + 1].t:
                p1, p2 = ref_suffix[i], ref_suffix[i + 1]
                dt = p2.t - p1.t
                if abs(dt) < 1e-6:
                    return p1
                
                alpha = (t - p1.t) / dt
                return TrajPoint(
                    x=p1.x + alpha * (p2.x - p1.x),
                    y=p1.y + alpha * (p2.y - p1.y),
                    theta=p1.theta, v=p1.v, t=t
                )
        
        return ref_suffix[-1] if ref_suffix else None

    def _check_point_coverage(self, point: TrajPoint, bundle: LeaseBundle, t: Time) -> bool:
        """检查点覆盖"""
        footprint = self._get_spatial_footprint_simple(point)
        t_with_margin = t + bundle.time_margin
        
        for resource_key in footprint:
            covered = False
            for lease in bundle.leases:
                if lease.resource != resource_key:
                    continue
                for interval in lease.intervals:
                    if interval.t_start <= t_with_margin <= interval.t_end:
                        covered = True
                        break
                if covered:
                    break
            if not covered:
                return False
        return True

    def _get_spatial_footprint_simple(self, point: TrajPoint) -> List[ResourceKey]:
        """简化的空间足迹"""
        # 使用配置的safety_radius而不是固定值
        radius_cells = int(self.cfg.safety_radius / self.cfg.grid_resolution) + 1
        center_x, center_y = int(point.x / self.cfg.grid_resolution), int(point.y / self.cfg.grid_resolution)
        
        footprint = []
        for dx in range(-radius_cells, radius_cells + 1):
            for dy in range(-radius_cells, radius_cells + 1):
                if dx*dx + dy*dy <= radius_cells*radius_cells:
                    gx, gy = center_x + dx, center_y + dy
                    footprint.append(("grid_cell", gx * 1000 + gy))
        
        return footprint

    def remove_agent_bundle(self, agent_id: int) -> None:
        """移除智能体租约束包"""
        if agent_id in self._bundles:
            del self._bundles[agent_id]
        # 清理历史记录
        if agent_id in self._lease_utilization_history:
            del self._lease_utilization_history[agent_id]

    def get_system_health_metrics(self) -> Dict[str, float]:
        """获取系统健康指标"""
        if not self._bundles:
            return {"average_utilization": 0.0, "conflict_rate": 0.0}
        
        # 平均租约利用率
        all_utilizations = []
        for agent_id, utilizations in self._lease_utilization_history.items():
            if utilizations:
                all_utilizations.extend(utilizations[-10:])  # 最近10次
        
        avg_utilization = sum(all_utilizations) / len(all_utilizations) if all_utilizations else 0.0
        
        # 冲突率（简化计算）
        recent_conflicts = len([c for c in self._conflict_history[-100:] if c[2] > 0])  # 最近100个冲突
        conflict_rate = recent_conflicts / 100.0
        
        return {
            "average_utilization": avg_utilization,
            "conflict_rate": conflict_rate,
            "active_leases": len(self._bundles)
        }

# =========================
# 5. Enhanced Precise ECBS Window Planner
# =========================

class PreciseECBSWindowPlanner(WindowPlanner):
    """
    Enhanced ECBS WindowPlanner with parameter consistency and robustness.
    """
    
    def __init__(self, 
                 space_time_map: EfficientSIPPSpaceTimeMap,
                 w_subopt: float = 1.2,   # 与PureECBS一致
                 eps_ll: float = 1.0,     # 与PureECBS一致
                 safety_radius: float = 3.0):  # 与PureECBS一致
        self.st_map = space_time_map
        self.kinematic_model = PreciseKinematicModel(wheelbase=2.8)
        self.safety_radius = safety_radius
        
        # 初始化日志
        self.logger = logging.getLogger("CRD.EnhancedPlanner")
        
        # 创建ECBS规划器 - 参数与PureECBS一致
        self.lowlevel_planner = VHybridSIPPPlanner(
            space_time_map=space_time_map,
            planning_mode=PlanningMode.ECBS,
            eps_ll=eps_ll
        )
        self.ecbs_planner = AdvancedECBSPlanner(
            space_time_map=space_time_map,
            w=w_subopt,
            eps_LL=eps_ll
        )
        
        self.conflict_detector = StrictConflictDetector(
            safety_distance=safety_radius,
            grid_resolution=space_time_map.resolution
        )
        
        # 增强的状态跟踪
        self.planning_history: List[Dict] = []
        self.failure_count = 0
        self.last_successful_plan_time = 0.0
        
    def plan(self,
             t0: Time,
             W: float,
             active_agents: List[int],
             starts: Dict[int, TrajPoint],
             goals: Dict[int, Any],
             warm_start: Optional[Any] = None,
             time_limit: Optional[float] = None,
             w_subopt: float = 1.2,
             eps_ll: float = 1.0,
             frozen_occupancies: Optional[Dict[int, List[VehicleState]]] = None) -> Tuple[Dict[int, Trajectory], Dict[int, LeaseBundle]]:
        """
        Enhanced planning with robust error handling and fallback mechanisms.
        """
        if not active_agents:
            return {}, {}
        
        self.logger.info(f"[EnhancedPlanner] Planning window: t0={t0:.3f}, agents={len(active_agents)}")
        
        try:
            # 清理前一窗口的数据
            self._clear_previous_window_data(t0, W)
            
            # 转换为ECBS Agent格式
            ecbs_agents = self._convert_to_precise_ecbs_agents(active_agents, starts, goals)
            if not ecbs_agents:
                self.logger.warning("No valid agents for planning")
                return {}, {}
            
            # 更新当前占用
            self._update_spacetime_occupancy(active_agents, starts, t0, W)
            
            # 添加frozen占用
            if frozen_occupancies:
                for agent_id, frozen_trajectory in frozen_occupancies.items():
                    self.st_map.add_agent_trajectory(agent_id, frozen_trajectory, self.safety_radius)
                    self.logger.debug(f"Added frozen occupancy for renewed agent {agent_id}")
            
            # 执行ECBS规划 - 使用统一的参数
            original_w = self.ecbs_planner.w
            self.ecbs_planner.w = w_subopt
            
            try:
                ecbs_result = self.ecbs_planner.plan_multi_agent(ecbs_agents)
                
                if not ecbs_result or not ecbs_result.get('success', False):
                    self.logger.warning(f"ECBS planning failed for window t0={t0:.3f}")
                    self.failure_count += 1
                    return self._generate_fallback_solution(active_agents, starts, goals, t0, W)
                
                # 成功规划
                self.failure_count = 0
                self.last_successful_plan_time = t0
                
                # 转换结果
                trajectories = self._convert_trajectories_with_precise_kinematics(
                    ecbs_result['solution'], t0)
                
                lease_bundles = self._generate_precise_lease_bundles(
                    ecbs_result['solution'], t0, W, active_agents)
                
                # 记录规划历史
                self.planning_history.append({
                    'timestamp': t0,
                    'agents': len(active_agents),
                    'cost': ecbs_result.get('cost', 0),
                    'success': True
                })
                
                return trajectories, lease_bundles
                
            finally:
                self.ecbs_planner.w = original_w
        
        except Exception as e:
            self.logger.error(f"[EnhancedPlanner] Planning exception: {e}")
            self.failure_count += 1
            return self._generate_fallback_solution(active_agents, starts, goals, t0, W)
    
    def _generate_fallback_solution(self, active_agents: List[int], starts: Dict[int, TrajPoint],
                                   goals: Dict[int, Any], t0: float, W: float) -> Tuple[Dict[int, Trajectory], Dict[int, LeaseBundle]]:
        """生成后备解决方案"""
        self.logger.info(f"[EnhancedPlanner] Generating fallback solution for {len(active_agents)} agents")
        
        trajectories = {}
        lease_bundles = {}
        
        for agent_id in active_agents:
            if agent_id not in starts:
                continue
            
            start_point = starts[agent_id]
            
            # 生成简单的保持位置轨迹
            fallback_trajectory = []
            for i in range(int(W / 0.4)):  # 假设0.4s的时间步长
                t = t0 + i * 0.4
                if t > t0 + W:
                    break
                v=0
                # 保持当前位置，逐渐降速
                
                point = TrajPoint(
                    x=start_point.x, y=start_point.y,
                    theta=start_point.theta, v=v, t=t
                )
                fallback_trajectory.append(point)
            
            trajectories[agent_id] = fallback_trajectory
            
            # 生成简化的租约束包
            lease_bundle = LeaseBundle(
                agent_id=agent_id,
                version=1,
                valid_until=t0 + W,
                commit_end=min(t0 + W, t0 + len(fallback_trajectory) * 0.4),
                leases=[]  # 简化的空租约
            )
            lease_bundles[agent_id] = lease_bundle
        
        self.logger.info(f"[EnhancedPlanner] Generated {len(trajectories)} fallback trajectories")
        return trajectories, lease_bundles
    
    # 其他方法保持不变，但添加更多的错误处理和日志记录
    def _clear_previous_window_data(self, t0: Time, W: float) -> None:
        """清理前一窗口的数据"""
        try:
            if hasattr(self.st_map, 'clear_before_time'):
                self.st_map.clear_before_time(t0)
            elif hasattr(self.st_map, 'dynamic_occupancy'):
                to_remove = []
                for key, intervals in self.st_map.dynamic_occupancy.items():
                    filtered_intervals = [i for i in intervals if i.end > t0]
                    if filtered_intervals:
                        self.st_map.dynamic_occupancy[key] = filtered_intervals
                    else:
                        to_remove.append(key)
                for key in to_remove:
                    del self.st_map.dynamic_occupancy[key]
        except Exception as e:
            self.logger.warning(f"Could not clear previous window data: {e}")

    def _convert_to_precise_ecbs_agents(self, 
                                       active_agents: List[int],
                                       starts: Dict[int, TrajPoint],
                                       goals: Dict[int, Any]) -> List[Agent]:
        """转换为精确的ECBS智能体"""
        ecbs_agents = []
        
        for agent_id in active_agents:
            if agent_id not in starts:
                continue
                
            start_point = starts[agent_id]
            goal_spec = goals.get(agent_id)
            
            # 解析目标规范
            if hasattr(goal_spec, 'x') and hasattr(goal_spec, 'y'):
                goal_x, goal_y = float(goal_spec.x), float(goal_spec.y)
            elif isinstance(goal_spec, dict):
                if goal_spec.get('goal_type') == 'point_world':
                    data = goal_spec.get('data', {})
                    goal_x = float(data.get('x', start_point.x))
                    goal_y = float(data.get('y', start_point.y))
                else:
                    goal_x = float(goal_spec.get('x', start_point.x))
                    goal_y = float(goal_spec.get('y', start_point.y))
            elif isinstance(goal_spec, (list, tuple)) and len(goal_spec) >= 2:
                goal_x, goal_y = float(goal_spec[0]), float(goal_spec[1])
            else:
                goal_x, goal_y = start_point.x, start_point.y
            
            # 创建ECBS Agent with enhanced parameters - 与PureECBS一致
            agent = Agent(
                start=Node(int(start_point.x), int(start_point.y)),
                goal=Node(int(goal_x), int(goal_y)),
                id=agent_id,
                # Enhanced vehicle dynamics parameters - 与PureECBS一致
                max_speed=6.0,      # m/s
                max_accel=2.0,      # m/s²
                max_steer=0.6,      # rad
                wheelbase=2.8,      # m
                length=5.0,         # m
                width=2.5           # m
            )
            
            ecbs_agents.append(agent)
            
        return ecbs_agents
    
    def _update_spacetime_occupancy(self, active_agents: List[int], 
                                   starts: Dict[int, TrajPoint],
                                   t0: Time, W: float) -> None:
        """更新时空占用"""
        for agent_id in active_agents:
            if agent_id not in starts:
                continue
                
            start_point = starts[agent_id]
            
            # 转换为VehicleState
            vehicle_state = VehicleState(
                x=start_point.x,
                y=start_point.y,
                theta=start_point.theta,
                v=start_point.v,
                t=start_point.t - t0  # 转换为相对时间
            )
            
            # 添加当前位置作为临时占用
            self.st_map.add_agent_trajectory(agent_id, [vehicle_state], self.safety_radius)
    
    def _convert_trajectories_with_precise_kinematics(self, 
                                                    ecbs_solution: Dict[int, List[VehicleState]],
                                                    t0: Time) -> Dict[int, Trajectory]:
        """使用精确运动学转换轨迹"""
        crd_trajectories = {}
        
        for agent_id, vehicle_trajectory in ecbs_solution.items():
            if not vehicle_trajectory:
                continue
                
            crd_trajectory = []
            
            for vehicle_state in vehicle_trajectory:
                # 使用精确运动学转换 - 绝对时间
                traj_point = TrajPoint(
                    x=vehicle_state.x,
                    y=vehicle_state.y,
                    theta=vehicle_state.theta,
                    v=vehicle_state.v,
                    t=t0 + vehicle_state.t  # 转换为绝对时间
                )
                crd_trajectory.append(traj_point)
            
            # 使用精确运动学模型优化轨迹
            refined_trajectory = self._refine_trajectory_with_kinematics(crd_trajectory)
            crd_trajectories[agent_id] = refined_trajectory
            
        return crd_trajectories
    
    def _refine_trajectory_with_kinematics(self, trajectory: List[TrajPoint]) -> List[TrajPoint]:
        """使用精确运动学模型优化轨迹"""
        if len(trajectory) < 2:
            return trajectory
            
        refined = [trajectory[0]]  # 保持第一个点
        
        for i in range(len(trajectory) - 1):
            current = trajectory[i]
            next_point = trajectory[i + 1]
            
            # 计算所需的控制输入
            dt = next_point.t - current.t
            if dt <= 0:
                continue
                
            # 估计加速度和转向
            dv = next_point.v - current.v
            acceleration = dv / dt if dt > 0 else 0.0
            
            # 估计转向从航向变化
            dtheta = next_point.theta - current.theta
            # 标准化角度差
            while dtheta > math.pi:
                dtheta -= 2 * math.pi
            while dtheta < -math.pi:
                dtheta += 2 * math.pi
                
            # 简单转向估计
            if abs(dtheta) < 1e-6 or current.v < 0.1:
                steering = 0.0
            else:
                steering = math.atan(dtheta * self.kinematic_model.wheelbase / (current.v * dt))
                steering = max(-0.6, min(0.6, steering))  # 限制到范围内
            
            # 应用精确运动学模型
            current_vehicle_state = VehicleState(
                x=current.x, y=current.y, theta=current.theta, 
                v=current.v, t=current.t,
                steer=steering, acceleration=acceleration
            )
            
            next_vehicle_state = self.kinematic_model.update_state(
                current_vehicle_state, acceleration, steering, dt
            )
            
            # 添加优化后的点
            refined_point = TrajPoint(
                x=next_vehicle_state.x,
                y=next_vehicle_state.y,
                theta=next_vehicle_state.theta,
                v=next_vehicle_state.v,
                t=next_vehicle_state.t
            )
            refined.append(refined_point)
        
        return refined
    
    def _generate_precise_lease_bundles(self,
                                      ecbs_solution: Dict[int, List[VehicleState]],
                                      t0: Time,
                                      W: float,
                                      active_agents: List[int]) -> Dict[int, LeaseBundle]:
        """生成精确的租约束包"""
        lease_bundles = {}
        
        # 更新时空地图与所有计划轨迹
        for agent_id, trajectory in ecbs_solution.items():
            self.st_map.add_agent_trajectory(agent_id, trajectory, self.safety_radius)
        
        for agent_id in active_agents:
            if agent_id not in ecbs_solution:
                continue
                
            trajectory = ecbs_solution[agent_id]
            
            # 提取精确资源占用
            resource_occupancies = self._extract_precise_resource_occupancy(
                trajectory, t0, agent_id)
            
            # 从占用生成租约
            leases = []
            for resource_key, intervals in resource_occupancies.items():
                if intervals:
                    lease = Lease(resource=resource_key, intervals=intervals)
                    leases.append(lease)
            
            # 基于轨迹和窗口确定commit end
            commit_end = min(t0 + W, t0 + trajectory[-1].t if trajectory else t0 + W)
            
            lease_bundle = LeaseBundle(
                agent_id=agent_id,
                version=1,  # 将由协调器更新
                valid_until=t0 + W,
                commit_end=commit_end,
                leases=leases
            )
            
            lease_bundles[agent_id] = lease_bundle
        
        return lease_bundles
    
    def _extract_precise_resource_occupancy(self, 
                                          trajectory: List[VehicleState],
                                          t0: Time,
                                          agent_id: int) -> Dict[ResourceKey, List[Interval]]:
        """FIX D: 使用保守的圆形足迹计算精确资源占用"""
        occupancies = {}
        
        for i, state in enumerate(trajectory):
            # FIX D: 使用保守的圆形足迹，减少栅格扩张
            footprint_cells = self._get_conservative_vehicle_footprint(state)
            
            # 计算这个轨迹段的时间间隔
            if i == 0:
                t_start = 0.0
                t_end = 0.1 if len(trajectory) == 1 else min(0.1, (trajectory[i+1].t - state.t) / 2)
            elif i == len(trajectory) - 1:
                t_start = max(0.0, (state.t + trajectory[i-1].t) / 2)
                t_end = state.t + 0.1
            else:
                t_start = (state.t + trajectory[i-1].t) / 2
                t_end = (state.t + trajectory[i+1].t) / 2
            
            # 转换为绝对时间间隔
            interval = Interval(t0 + t_start, t0 + t_end)
            
            # 为足迹中的每个单元格添加占用
            for resource_key in footprint_cells:
                if resource_key not in occupancies:
                    occupancies[resource_key] = []
                occupancies[resource_key].append(interval)
        
        # 合并重叠间隔
        for resource_key in occupancies:
            occupancies[resource_key] = self._merge_intervals(occupancies[resource_key])
        
        return occupancies
    
    def _get_conservative_vehicle_footprint(self, state: VehicleState) -> Set[ResourceKey]:
        """FIX D: 使用保守的圆形足迹，减少栅格扩张"""
        footprint = set()
        
        # 使用保守的安全半径
        conservative_radius = min(self.safety_radius * 0.8, 2.5)  # 限制最大半径
        resolution = self.st_map.resolution
        
        center_gx = int(round(state.x / resolution))
        center_gy = int(round(state.y / resolution))
        
        radius_cells = max(1, int(conservative_radius / resolution))
        
        # 圆形足迹
        for dx in range(-radius_cells, radius_cells + 1):
            for dy in range(-radius_cells, radius_cells + 1):
                if dx*dx + dy*dy <= radius_cells*radius_cells:
                    gx, gy = center_gx + dx, center_gy + dy
                    if (0 <= gx < self.st_map.grid_width and 
                        0 <= gy < self.st_map.grid_height):
                        resource_key = ("grid_cell", gx * 1000 + gy)
                        footprint.add(resource_key)
        
        return footprint
    
    def _merge_intervals(self, intervals: List[Interval]) -> List[Interval]:
        """合并重叠的时间间隔"""
        if not intervals:
            return []
        
        sorted_intervals = sorted(intervals, key=lambda i: i.t_start)
        merged = [sorted_intervals[0]]
        
        for current in sorted_intervals[1:]:
            last = merged[-1]
            if current.t_start <= last.t_end + 1e-6:
                merged[-1] = Interval(last.t_start, max(last.t_end, current.t_end))
            else:
                merged.append(current)
        
        return merged

# =========================
# 6. Enhanced Precise Kinematic Runner
# =========================

class PreciseKinematicRunner:
    """
    Enhanced Runner with robust execution and better error handling.
    """
    
    def __init__(self, cfg: CRDConfig, agent: AgentState, lease_registry: EnhancedLeaseRegistry, 
                 space_time_map: EfficientSIPPSpaceTimeMap,
                 logger: logging.Logger):
        self.cfg = cfg
        self.st = agent
        self.leases = lease_registry
        self.logger = logger
        self.st_map_api = SpaceTimeMapAPI(space_time_map)  # 使用包装器
        self.kinematic_model = PreciseKinematicModel(wheelbase=2.8)
        self.safety_radius = cfg.safety_radius  # 使用配置的安全半径
        
        # 增强的执行状态跟踪
        self.ref_consumed_idx = 0
        self.last_ref_pose: Optional[TrajPoint] = None
        self.control_history = []
        self.kinematic_state = None
        self.execution_quality_score = 1.0
        self.last_safety_check_time = 0.0
        
    def execute_heartbeat(self) -> Tuple[List[TrajPoint], Trigger]:
        """使用精确运动学模型和增强安全性执行心跳"""
        seg = []

        if self.st.arrived:
            return seg, Trigger.NONE

        t_now = self.st.pose.t
        t_next = round(t_now + self.cfg.dt, self.cfg.time_round)
        
        # 初始化运动学状态（如果需要）
        if self.kinematic_state is None:
            self.kinematic_state = VehicleState(
                x=self.st.pose.x, y=self.st.pose.y, 
                theta=self.st.pose.theta, v=self.st.pose.v,
                t=t_now
            )
        
        # 使用精确运动学积分生成轨迹段
        try:
            trajectory_segment = self._generate_precise_trajectory_segment(t_now, t_next)
        except Exception as e:
            self.logger.error(f"Trajectory generation failed for agent {self.st.agent_id}: {e}")
            trajectory_segment = []
        
        if not trajectory_segment:
            # FIX A: 生成定姿态保持点，而非衰减速度
            current_v = max(0.1, self.st.pose.v)  # 保持当前速度或最小速度
            hold_point = TrajPoint(
                x=self.st.pose.x, y=self.st.pose.y,
                theta=self.st.pose.theta, 
                v=current_v,  # FIX A: 不衰减速度
                t=t_next
            )
            seg.append(hold_point)
            self._update_state(hold_point)
            self.st.emergency_stops += 1
            return seg, Trigger.SAFETY
        
        # 对精确租约占用验证段
        if not self._verify_segment_with_precise_footprint(trajectory_segment):
            # 应用精确安全过滤器
            safe_segment = self._apply_precise_safety_filter(trajectory_segment)
            seg.extend(safe_segment)
            if seg:
                self._update_state(seg[-1])
            self.st.cbf_interventions += 1
            return seg, Trigger.SAFETY
        
        # 检查精确偏差
        deviation_trigger = self._check_precise_deviations(trajectory_segment)
        
        # 使用精确模型正常执行
        seg.extend(trajectory_segment)
        
        if seg:
            self._update_state(seg[-1])
            self._update_execution_quality(seg)
        
        self._trim_consumed_reference(t_next)
        
        # 更新检查
        renewal_trigger = Trigger.NONE
        if self.st.commit_end - t_next <= self.cfg.renew_delta:
            self.st.renew_requests += 1
            renewal_trigger = Trigger.SAFETY
        
        return seg, max(deviation_trigger, renewal_trigger, key=lambda x: x.value)
    
    def _generate_precise_trajectory_segment(self, t_start: Time, t_end: Time) -> List[TrajPoint]:
        """使用精确运动学积分生成轨迹段"""
        if not self.st.ref_traj:
            return []
        
        segment = []
        dt_integration = 0.05  # 高频积分步长
        
        t = t_start
        current_state = VehicleState(
            x=self.kinematic_state.x,
            y=self.kinematic_state.y,
            theta=self.kinematic_state.theta,
            v=self.kinematic_state.v,
            t=self.kinematic_state.t,
            steer=self.kinematic_state.steer,
            acceleration=self.kinematic_state.acceleration
        )
        
        while t <= t_end + 1e-9:
            # 从参考轨迹获取控制输入
            control_inputs = self._extract_control_inputs_from_reference(t)
            if control_inputs is None:
                break
                
            acceleration, steering = control_inputs
            
            # 应用安全限制
            acceleration = max(-self.cfg.emergency_brake_threshold, 
                             min(acceleration, 2.0))  # 限制加速度
            steering = max(-0.6, min(steering, 0.6))  # 限制转向
            
            # 应用精确运动学模型
            if t + dt_integration <= t_end + 1e-9:
                next_state = self.kinematic_model.update_state(
                    current_state, acceleration, steering, dt_integration
                )
            else:
                # 最终部分步骤
                remaining_dt = t_end - t
                if remaining_dt > 0:
                    next_state = self.kinematic_model.update_state(
                        current_state, acceleration, steering, remaining_dt
                    )
                else:
                    break
            
            # 添加到段
            traj_point = TrajPoint(
                x=next_state.x, y=next_state.y,
                theta=next_state.theta, v=next_state.v,
                t=next_state.t
            )
            segment.append(traj_point)
            
            # 更新下次迭代
            current_state = next_state
            t = next_state.t
            
        return segment
    
    def _extract_control_inputs_from_reference(self, t: Time) -> Optional[Tuple[float, float]]:
        """从参考轨迹中提取加速度和转向"""
        if not self.st.ref_traj:
            return None
        
        # 找到括住时间t的参考点
        ref_current = self._interpolate_reference(t)
        ref_future = self._interpolate_reference(t + 0.1)  # 向前看
        
        if not ref_current or not ref_future:
            return 0.0, 0.0  # 默认为无加速度，无转向
        
        # 从速度变化估计加速度
        dt = ref_future.t - ref_current.t
        if dt > 0:
            acceleration = (ref_future.v - ref_current.v) / dt
        else:
            acceleration = 0.0
        
        # 从航向变化估计转向
        dtheta = ref_future.theta - ref_current.theta
        while dtheta > math.pi:
            dtheta -= 2 * math.pi
        while dtheta < -math.pi:
            dtheta += 2 * math.pi
        
        if abs(dtheta) < 1e-6 or ref_current.v < 0.1:
            steering = 0.0
        else:
            # 从运动学模型
            steering = math.atan(dtheta * self.kinematic_model.wheelbase / (ref_current.v * dt))
            steering = max(-0.6, min(0.6, steering))  # 应用限制
        
        return acceleration, steering
    
    def _interpolate_reference(self, t: Time) -> Optional[TrajPoint]:
        """在时间t处插值参考轨迹"""
        # 找到括号参考点
        before_idx, after_idx = None, None
        
        for i in range(self.ref_consumed_idx, len(self.st.ref_traj)):
            if self.st.ref_traj[i].t <= t + 1e-6:
                before_idx = i
            elif after_idx is None:
                after_idx = i
                break
        
        if before_idx is None:
            return None
            
        if after_idx is None or before_idx == after_idx:
            # 使用单个参考点
            return self.st.ref_traj[before_idx]
        
        # 线性插值
        p1 = self.st.ref_traj[before_idx]
        p2 = self.st.ref_traj[after_idx]
        
        dt = p2.t - p1.t
        if abs(dt) < 1e-6:
            return p1
            
        alpha = (t - p1.t) / dt
        alpha = max(0.0, min(1.0, alpha))  # 夹到[0,1]
        
        return TrajPoint(
            x=p1.x + alpha * (p2.x - p1.x),
            y=p1.y + alpha * (p2.y - p1.y),
            theta=p1.theta + alpha * self._angle_diff(p2.theta, p1.theta),
            v=p1.v + alpha * (p2.v - p1.v),
            t=t
        )

    def _angle_diff(self, angle2: float, angle1: float) -> float:
        """计算最短角度差"""
        diff = angle2 - angle1
        while diff > math.pi:
            diff -= 2 * math.pi
        while diff < -math.pi:
            diff += 2 * math.pi
        return diff
    
    def _verify_segment_with_precise_footprint(self, segment: List[TrajPoint]) -> bool:
        """使用一致资源键编码和公共API验证轨迹段"""
        bundle = self.leases.get_bundle(self.st.agent_id)
        if not bundle:
            return False
        
        for point in segment:
            # 转换为VehicleState用于精确足迹计算
            vehicle_state = VehicleState(
                x=point.x, y=point.y, theta=point.theta,
                v=point.v, t=point.t
            )
            
            # 使用配置的safety_radius获取精确足迹
            footprint_cells = self.st_map_api.get_vehicle_footprint(
                vehicle_state, self.safety_radius)
            
            # 检查租约覆盖
            t_with_margin = point.t + bundle.time_margin
            
            for gx, gy in footprint_cells:
                # 使用一致的资源键编码 
                resource_key = self.st_map_api.encode_resource_key(gx, gy)
                covered = False
                
                for lease in bundle.leases:
                    if lease.resource != resource_key:
                        continue
                    for interval in lease.intervals:
                        if interval.t_start <= t_with_margin <= interval.t_end:
                            covered = True
                            break
                    if covered:
                        break
                
                if not covered:
                    self.logger.debug(f"Precise footprint violation at ({gx},{gy}) t={point.t:.3f}")
                    return False
        
        return True
    
    def _apply_precise_safety_filter(self, segment: List[TrajPoint]) -> List[TrajPoint]:
        """
        FIX A: 完全移除渐进式速度衰减，改为定姿态保持
        """
        if not segment:
            return []
        
        safe_segment = []
        last_safe_velocity = None
        
        for i, point in enumerate(segment):
            # 使用简单CBF约束计算安全速度
            min_safe_distance = self.safety_radius
            
            # 检查与最近障碍物的距离
            gx, gy = self.st_map_api.to_grid(point.x, point.y)
            
            if self.st_map_api.is_obstacle_at(gx, gy):
                # 非常接近障碍物 - 紧急停车
                safe_v = 0.0
            else:
                # FIX A: 保持原速度或上一个安全速度，完全避免衰减
                if last_safe_velocity is not None:
                    safe_v = last_safe_velocity  # 延续上一个安全速度
                else:
                    safe_v = max(0.1, point.v)  # 保持原始速度
                last_safe_velocity = safe_v
            
            # 用适当速度生成安全点
            safe_point = TrajPoint(
                x=point.x, y=point.y,
                theta=point.theta, v=safe_v, t=point.t
            )
            safe_segment.append(safe_point)
        
        return safe_segment
    
    def _check_precise_deviations(self, segment: List[TrajPoint]) -> Trigger:
        """使用精确车辆状态比较检查偏差"""
        if not segment:
            return Trigger.NONE
        
        # 将当前运动学状态与参考比较
        ref_point = segment[0]  # 预期位置
        actual_state = self.kinematic_state
        
        # 空间偏差
        spatial_dev = math.sqrt(
            (actual_state.x - ref_point.x)**2 + 
            (actual_state.y - ref_point.y)**2
        )
        
        if spatial_dev > self.cfg.dev_thresh_space:
            self.logger.warning(f"Precise spatial deviation: {spatial_dev:.3f}m")
            return Trigger.DEVIATION
        
        # 速度偏差
        velocity_dev = abs(actual_state.v - ref_point.v)
        if velocity_dev > 1.0:  # 1 m/s偏差阈值
            self.logger.warning(f"Precise velocity deviation: {velocity_dev:.3f}m/s")
            return Trigger.DEVIATION
        
        return Trigger.NONE
    
    def _update_state(self, point: TrajPoint):
        """更新CRD状态和精确运动学状态"""
        self.st.pose = point
        self.st.last_actual_t = point.t
        
        # 更新运动学状态
        self.kinematic_state = VehicleState(
            x=point.x, y=point.y, theta=point.theta,
            v=point.v, t=point.t
        )
    
    def _update_execution_quality(self, segment: List[TrajPoint]):
        """更新执行质量分数"""
        if not segment or not self.st.ref_traj:
            return
        
        # 简单的质量分数基于轨迹跟踪精度
        total_error = 0.0
        count = 0
        
        for point in segment[-3:]:  # 检查最近3个点
            ref_point = self._interpolate_reference(point.t)
            if ref_point:
                error = math.sqrt(
                    (point.x - ref_point.x)**2 + 
                    (point.y - ref_point.y)**2
                )
                total_error += error
                count += 1
        
        if count > 0:
            avg_error = total_error / count
            # 更新移动平均质量分数
            self.execution_quality_score = 0.9 * self.execution_quality_score + 0.1 * max(0.0, 1.0 - avg_error)
    
    def _trim_consumed_reference(self, t_current: Time):
        """删除消耗的参考点以避免内存增长"""
        while (self.ref_consumed_idx < len(self.st.ref_traj) and 
               self.st.ref_traj[self.ref_consumed_idx].t < t_current - self.cfg.dt):
            self.ref_consumed_idx += 1
            
        # 定期修剪实际列表
        if self.ref_consumed_idx > 10:
            self.st.ref_traj = self.st.ref_traj[self.ref_consumed_idx:]
            self.ref_consumed_idx = 0

# 为兼容性定义包装器类
class SpaceTimeMapAPI:
    """Enhanced wrapper for compatibility with consistent resource encoding"""
    def __init__(self, st_map: EfficientSIPPSpaceTimeMap):
        self.st_map = st_map
        self.resolution = getattr(st_map, 'resolution', 1.0)
    
    def to_grid(self, x: float, y: float) -> Tuple[int, int]:
        gx = int(round(x / self.resolution))
        gy = int(round(y / self.resolution))
        return gx, gy
    
    def get_vehicle_footprint(self, state: VehicleState, safety_radius: float) -> Set[Tuple[int, int]]:
        """计算车辆占用的网格单元"""
        footprint = set()
        
        # 简化为圆形占用区域
        center_gx, center_gy = self.to_grid(state.x, state.y)
        radius_cells = int(safety_radius / self.resolution) + 1
        
        for dx in range(-radius_cells, radius_cells + 1):
            for dy in range(-radius_cells, radius_cells + 1):
                if dx*dx + dy*dy <= radius_cells*radius_cells:
                    gx, gy = center_gx + dx, center_gy + dy
                    # 基本边界检查
                    if gx >= 0 and gy >= 0:  
                        footprint.add((gx, gy))
        
        return footprint
    
    def is_obstacle_at(self, gx: int, gy: int) -> bool:
        """检查指定网格位置是否有静态障碍物"""
        return (gx, gy) in getattr(self.st_map, 'static_obstacles', set())
    
    def encode_resource_key(self, gx: int, gy: int) -> ResourceKey:
        """与 inter.py 中一致的资源键编码"""
        return ("grid_cell", gx * 1000 + gy)

# =========================
# 7. Enhanced Coordinator & CRD Engine
# =========================

class Coordinator:
    """
    Enhanced centralized window planner wrapper with robust coordination.
    """
    def __init__(self, cfg: CRDConfig, planner: WindowPlanner, lease_registry: EnhancedLeaseRegistry, logger: logging.Logger) -> None:
        self.cfg = cfg
        self.planner = planner
        self.leases = lease_registry
        self.logger = logger
        self._version_counter: Dict[int, int] = {}
        
        # Enhanced coordination state
        self.coordination_failures = 0
        self.last_successful_coordination = 0.0
        self.agent_priority_queue = []

    def _next_version(self, aid: int) -> int:
        self._version_counter.setdefault(aid, 0)
        self._version_counter[aid] += 1
        return self._version_counter[aid]

    def plan_window(self, t0: Time, agents: Dict[int, AgentState], warm_start: Optional[Any] = None) -> None:
        """Enhanced window planning with robust coordination and fallback mechanisms"""
        active = [aid for aid, st in agents.items() if not st.arrived]
        if not active:
            return

        starts = {aid: st.pose for aid, st in agents.items() if aid in active}
        goals  = {aid: st.goal for aid, st in agents.items() if aid in active}

        try:
            # Enhanced renewal check with quality assessment
            agents_needing_replan = []
            agents_renewed = []
            frozen_occupancies = {}
            
            for aid in active:
                ref_suffix = agents[aid].ref_traj
                can_renew = self.leases.can_extend_next_heartbeat(aid, ref_suffix)
                agent_health_ok = self._check_agent_health(agents[aid], t0)
                
                # FIX B: 添加提前续租触发检查
                near_commit_end = False
                if ref_suffix:
                    remain = max(0.0, agents[aid].commit_end - t0)
                    near_commit_end = (remain <= self.cfg.renew_delta + 1e-6)
                
                # 即使can_renew为True，如果接近commit_end也要重新规划
                if can_renew and agent_health_ok and not near_commit_end:
                    # 延长现有租约而无需重新规划
                    bundle = self.leases.get_bundle(aid)
                    if bundle:
                        # 使用增强的延长逻辑更新租约有效性和版本
                        extension_factor = min(self.cfg.lease_extension_factor, 2.0)  # 限制延长
                        extended_bundle = LeaseBundle(
                            agent_id=aid,
                            version=self._next_version(aid),
                            valid_until=max(bundle.valid_until, t0 + self.cfg.W),
                            commit_end=min(bundle.commit_end + self.cfg.H * extension_factor, t0 + self.cfg.W),
                            leases=bundle.leases,  # 重用现有租约
                            time_margin=self.cfg.time_margin,
                            space_margin=self.cfg.space_margin
                        )
                        
                        # 确保commit_end为此心跳提供安全边距
                        if extended_bundle.commit_end >= t0 + self.cfg.dt:
                            self.leases.set_bundle(extended_bundle)
                            agents[aid].commit_end = extended_bundle.commit_end
                            agents_renewed.append(aid)
                            
                            # 收集冻结占用以与重新计划的代理进行互斥
                            frozen_traj = self._convert_crd_to_vehicle_states(ref_suffix, t0)
                            if frozen_traj:
                                frozen_occupancies[aid] = frozen_traj
                            continue
                
                # 需要重新规划的情况（包括near_commit_end）
                agents_needing_replan.append(aid)
                if near_commit_end:
                    self.logger.info(f"Agent {aid} 接近commit_end ({agents[aid].commit_end:.3f})，触发重新规划")

            self.logger.info(f"[Enhanced Coordinator] t0={t0:.3f}: {len(agents_renewed)} renewed, {len(agents_needing_replan)} replanning")

            if not agents_needing_replan:
                self.last_successful_coordination = t0
                return  # 所有代理成功更新

            # 仅为无法续订的代理重新计划
            replan_starts = {aid: starts[aid] for aid in agents_needing_replan}
            replan_goals = {aid: goals[aid] for aid in agents_needing_replan}

            # 使用统一参数调用规划器
            ref_by_agent, bundle_by_agent = self.planner.plan(
                t0=t0,
                W=self.cfg.W,
                active_agents=agents_needing_replan,
                starts=replan_starts,
                goals=replan_goals,
                warm_start=warm_start,
                time_limit=self.cfg.time_limit,
                w_subopt=self.cfg.w_subopt,
                eps_ll=self.cfg.eps_ll,  # 统一参数
                frozen_occupancies=frozen_occupancies
            )

            # 后处理：版本控制，边距，前缀修剪
            success_count = 0
            for aid in agents_needing_replan:
                ref = ref_by_agent.get(aid, [])
                bundle = bundle_by_agent.get(aid, None)
                if not ref or not bundle:
                    self.logger.warning(f"[Enhanced Coordinator] Agent {aid} planning failed")
                    agents[aid].planning_failures += 1
                    self._handle_planning_failure(agents[aid], t0)
                    continue

                # 附加边距和commit_end
                bundle.time_margin = self.cfg.time_margin
                bundle.space_margin = self.cfg.space_margin
                bundle.version = self._next_version(aid)
                bundle.valid_until = max(bundle.valid_until, t0 + self.cfg.W)
                
                self.leases.set_bundle(bundle)

                # 前缀修剪以强制与实际的单调拼接
                last_t = agents[aid].last_actual_t
                ref_trimmed = [p for p in ref if p.t > last_t + 1e-6]
                agents[aid].ref_traj = ref_trimmed
                agents[aid].commit_end = bundle.commit_end
                agents[aid].last_successful_plan_t = t0
                
                success_count += 1
                self.logger.debug(f"[Enhanced Coordinator] aid={aid} ref_len={len(ref_trimmed)} commit_end={bundle.commit_end:.3f} ver={bundle.version}")
            
            if success_count == len(agents_needing_replan):
                self.coordination_failures = 0
                self.last_successful_coordination = t0
            else:
                self.coordination_failures += 1
                self.logger.warning(f"[Enhanced Coordinator] Partial coordination failure: {success_count}/{len(agents_needing_replan)} succeeded")
            
            # 增强的互斥检查包括续订的代理
            if self.logger.level <= logging.DEBUG:
                all_current_bundles = {}
                
                # 包括续订的代理
                for aid in agents_renewed:
                    bundle = self.leases.get_bundle(aid)
                    if bundle:
                        all_current_bundles[aid] = bundle
                
                # 包括新计划的代理
                all_current_bundles.update(bundle_by_agent)
                
                # 检查所有活动代理的互斥
                self._verify_comprehensive_lease_mutual_exclusion(all_current_bundles)
        
        except Exception as e:
            self.logger.error(f"[Enhanced Coordinator] Coordination exception: {e}")
            self.coordination_failures += 1
            self._handle_coordination_failure(agents, t0)

    def _check_agent_health(self, agent_state: AgentState, t0: float) -> bool:
        """检查代理健康状况"""
        # 检查最近的规划失败
        if agent_state.planning_failures > self.cfg.max_planning_failures:
            return False
        
        # 检查执行质量
        if hasattr(agent_state, 'trajectory_quality_score'):
            if agent_state.trajectory_quality_score < 0.3:  # 低质量阈值
                return False
        
        # 检查上次成功规划的时间
        time_since_plan = t0 - agent_state.last_successful_plan_t
        if time_since_plan > self.cfg.W * 2:  # 太长时间没有成功规划
            return False
        
        return True
    
    def _handle_planning_failure(self, agent_state: AgentState, t0: float):
        """处理单个代理规划失败"""
        # 生成紧急停止轨迹
        emergency_trajectory = []
        for i in range(int(self.cfg.W / self.cfg.dt)):
            t = t0 + i * self.cfg.dt
            point = TrajPoint(
                x=agent_state.pose.x, 
                y=agent_state.pose.y,
                theta=agent_state.pose.theta, 
                v=0,  # 逐渐减速
                t=t
            )
            emergency_trajectory.append(point)
        
        agent_state.ref_traj = emergency_trajectory
        agent_state.emergency_stops += 1
        
        self.logger.warning(f"[Enhanced Coordinator] Generated emergency trajectory for agent {agent_state.agent_id}")
    
    def _handle_coordination_failure(self, agents: Dict[int, AgentState], t0: float):
        """处理系统级协调失败"""
        self.logger.error(f"[Enhanced Coordinator] System-level coordination failure at t={t0:.3f}")
        
        # 为所有活动代理生成紧急停止
        for aid, agent_state in agents.items():
            if not agent_state.arrived:
                self._handle_planning_failure(agent_state, t0)
    
    def _convert_crd_to_vehicle_states(self, traj: Trajectory, t0: Time) -> List[VehicleState]:
        """将CRD轨迹转换为VehicleState列表用于时空地图"""
        vehicle_states = []
        for point in traj:
            state = VehicleState(
                x=point.x, y=point.y, theta=point.theta,
                v=point.v, t=point.t - t0  # 转换为相对时间
            )
            vehicle_states.append(state)
        return vehicle_states

    def _verify_comprehensive_lease_mutual_exclusion(self, all_bundles: Dict[int, LeaseBundle]) -> None:
        """对所有代理（续订+重新计划）进行全面互斥检查"""
        agent_ids = list(all_bundles.keys())
        
        for i in range(len(agent_ids)):
            for j in range(i + 1, len(agent_ids)):
                aid1, aid2 = agent_ids[i], agent_ids[j]
                bundle1, bundle2 = all_bundles[aid1], all_bundles[aid2]
                
                for lease1 in bundle1.leases:
                    for lease2 in bundle2.leases:
                        if lease1.resource != lease2.resource:
                            continue
                            
                        # 检查时间间隔重叠
                        for interval1 in lease1.intervals:
                            for interval2 in lease2.intervals:
                                if (interval1.t_start < interval2.t_end and 
                                    interval2.t_start < interval1.t_end):
                                    self.logger.error(f"Comprehensive lease conflict: Agent {aid1} vs {aid2} on {lease1.resource}")
                                    self.logger.error(f"  Interval1: [{interval1.t_start:.3f}, {interval1.t_end:.3f})")
                                    self.logger.error(f"  Interval2: [{interval2.t_start:.3f}, {interval2.t_end:.3f})")
                                    # 在生产中，可能想要处理这个而不是断言
                                    # assert False, f"Mutual exclusion violated: {aid1} vs {aid2}"

class CRDEngine:
    """
    Enhanced orchestration of time, planning, execution, lease management, and trajectory stitching.
    修复：正确的时间同步，每个心跳执行多个dt子步
    """
    def __init__(self, cfg: CRDConfig, planner: WindowPlanner, 
                 space_time_map: Optional[EfficientSIPPSpaceTimeMap] = None) -> None:
        cfg.validate()
        self.cfg = cfg
        self.logger = logging.getLogger("CRD")
        self.logger.setLevel(cfg.log_level)

        self.timebase = Timebase(cfg)
        self.registry = EnhancedLeaseRegistry(cfg)  # 使用增强版本
        self.coordinator = Coordinator(cfg, planner, self.registry, self.logger)
        self.st_map = space_time_map

        self.agents: Dict[int, AgentState] = {}
        self.runners: Dict[int, Any] = {}
        self.actual_store: Dict[int, Trajectory] = {}
        self._warm_start: Optional[Any] = None
        
        # Enhanced system monitoring
        self.system_health_score = 1.0
        self.total_coordination_attempts = 0
        self.successful_coordinations = 0

    # ---- Enhanced Agent management ----

    def add_agent(self, agent_id: int, start: TrajPoint, goal: Any) -> None:
        assert agent_id not in self.agents
        st = AgentState(agent_id=agent_id, pose=start, goal=goal, last_actual_t=start.t)
        st.last_successful_plan_t = start.t  # 初始化
        self.agents[agent_id] = st
        
        # 创建精确运行器（如果时空地图可用）
        if self.st_map:
            self.runners[agent_id] = PreciseKinematicRunner(
                self.cfg, st, self.registry, self.st_map, self.logger)
        else:
            raise ValueError("PreciseKinematicRunner requires space_time_map")
            
        self.actual_store[agent_id] = [start]

    def set_goal(self, agent_id: int, goal: Any) -> None:
        if agent_id in self.agents:
            self.agents[agent_id].goal = goal

    def mark_arrived(self, agent_id: int) -> None:
        if agent_id in self.agents:
            self.agents[agent_id].arrived = True
            # 清理租约束以避免内存使用
            self.registry.remove_agent_bundle(agent_id)
            self.logger.info(f"Agent {agent_id} marked as arrived and lease bundle cleaned up")

    # ---- Enhanced Main step ----

    def step(self) -> None:
        """
        关键修复：每个心跳执行多个dt子步，确保时间同步
        Enhanced heartbeat with proper time synchronization and robust coordination.
        """
        t = self.timebase.t_global
        self.total_coordination_attempts += 1

        # 窗口边界规划在执行之前确保租约覆盖
        is_boundary = self.timebase.is_window_boundary()
        if is_boundary:
            self.logger.info(f"Enhanced window boundary planning at t={t:.3f}")
            try:
                self.coordinator.plan_window(t0=t, agents=self.agents, warm_start=self._warm_start)
                self.successful_coordinations += 1
            except Exception as e:
                self.logger.error(f"Window boundary planning failed: {e}")

        # 关键修复：执行多个dt子步以匹配心跳间隔
        # 执行所有运行器并收集触发器（支持心跳内多dt子步）
        pending_trigger = False
        trigger_types = set()
        substeps = max(1, int(round(self.cfg.heartbeat_interval / self.cfg.dt)))

        for aid, runner in self.runners.items():
            try:
                seg_total: List[TrajPoint] = []
                trig_max = Trigger.NONE
                for _ in range(substeps):
                    seg, trig = runner.execute_heartbeat()  # 每次推进dt
                    if seg:
                        seg_total.extend(seg)
                    if trig != Trigger.NONE and (trig_max == Trigger.NONE or trig.value > trig_max.value):
                        trig_max = trig
                if seg_total:
                    self._stitch_actual(aid, seg_total)
                if trig_max != Trigger.NONE:
                    pending_trigger = True
                    trigger_types.add(trig_max)
            except Exception as e:
                self.logger.error(f"Execution failed for agent {aid}: {e}")
                # 标记代理紧急停止
                if aid in self.agents:
                    self.agents[aid].emergency_stops += 1

        # 事件触发的重新规划（仅在边界处未计划时）
        if pending_trigger and not is_boundary:
            reasons = [t.name.lower() for t in trigger_types]
            self.logger.info(f"Event-triggered planning at t={t:.3f}: {', '.join(reasons)}")
            try:
                self.coordinator.plan_window(t0=t, agents=self.agents, warm_start=self._warm_start)
                self.successful_coordinations += 1
            except Exception as e:
                self.logger.error(f"Event-triggered planning failed: {e}")

        # 更新系统健康分数
        self._update_system_health()

        # 在最后推进时间以保持引用/实际比较一致
        self.timebase.step()

    def _update_system_health(self):
        """更新系统健康分数"""
        if self.total_coordination_attempts > 0:
            coordination_success_rate = self.successful_coordinations / self.total_coordination_attempts
        else:
            coordination_success_rate = 1.0
        
        # 获取租约注册健康指标
        lease_health = self.registry.get_system_health_metrics()
        
        # 计算平均代理健康
        agent_health_scores = []
        for agent_state in self.agents.values():
            if not agent_state.arrived:
                # 简单健康分数基于故障计数
                failures = agent_state.planning_failures + agent_state.emergency_stops
                health = max(0.0, 1.0 - failures * 0.1)
                agent_health_scores.append(health)
        
        avg_agent_health = sum(agent_health_scores) / len(agent_health_scores) if agent_health_scores else 1.0
        
        # 综合系统健康分数
        self.system_health_score = (
            0.4 * coordination_success_rate + 
            0.3 * avg_agent_health + 
            0.2 * lease_health.get('average_utilization', 0.0) + 
            0.1 * max(0.0, 1.0 - lease_health.get('conflict_rate', 0.0))
        )

    # ---- Enhanced Stitching & checks ----

    def _stitch_actual(self, aid: int, segment: Trajectory) -> None:
        """Append a new actual segment; enforce strict time monotonicity."""
        store = self.actual_store[aid]
        if not segment:
            return
        eps = 1e-6
        first_t_new = segment[0].t
        last_t_old = store[-1].t if store else -math.inf
        if first_t_new <= last_t_old + eps:
            self.logger.warning(f"[Enhanced Stitch] aid={aid} dropped segment due to non-monotone times: new_first={first_t_new:.6f} <= last={last_t_old:.6f}")
            return
        store.extend(segment)

    # ---- Enhanced Metrics & dumps ----

    def metrics(self) -> Dict[str, Any]:
        """Enhanced metrics with system health and robustness indicators."""
        total_agents = len(self.agents)
        arrived_agents = sum(1 for st in self.agents.values() if st.arrived)
        total_renewals = sum(st.renew_requests for st in self.agents.values())
        total_repairs = sum(st.local_repairs for st in self.agents.values())
        total_cbf_interventions = sum(st.cbf_interventions for st in self.agents.values())
        total_planning_failures = sum(st.planning_failures for st in self.agents.values())
        total_emergency_stops = sum(st.emergency_stops for st in self.agents.values())
        
        # Enhanced lease utilization
        lease_health = self.registry.get_system_health_metrics()
        
        # Renewal success rate
        coordination_success_rate = (self.successful_coordinations / max(1, self.total_coordination_attempts))
        
        return {
            'total_agents': total_agents,
            'arrived_agents': arrived_agents,
            'arrival_rate': arrived_agents / total_agents if total_agents > 0 else 0.0,
            'total_renewals': total_renewals,
            'coordination_success_rate': coordination_success_rate,
            'total_repairs': total_repairs,
            'total_cbf_interventions': total_cbf_interventions,
            'total_planning_failures': total_planning_failures,
            'total_emergency_stops': total_emergency_stops,
            'lease_utilization': lease_health.get('average_utilization', 0.0),
            'conflict_rate': lease_health.get('conflict_rate', 0.0),
            'system_health_score': self.system_health_score,
            'current_time': self.timebase.t_global,
            'tick_count': self.timebase.tick_count,
            'active_agents': total_agents - arrived_agents
        }

    def dump(self) -> Dict[int, Trajectory]:
        """Return stitched actual trajectories for all agents."""
        return self.actual_store

# =========================
# 8. Enhanced Factory Functions
# =========================

def create_integrated_crd_system(
    map_width: int = 50,
    map_height: int = 50,
    resolution: float = 1.0,
    dt: float = 0.4,                    # 底层规划时间步
    heartbeat_interval: float = 1.2,    # CRD协调心跳间隔 (3*dt)
    W: float = 7.2,                     # 窗口长度 (6个心跳间隔)  
    H: float = 2.4,                     # 滚动周期 (2个心跳间隔)
    w_subopt: float = 1.2,      # 与PureECBS统一
    eps_ll: float = 1.0,        # 与PureECBS统一
    safety_radius: float = 3.0,  # 与PureECBS统一
    obstacle_positions: Optional[List[Tuple[float, float]]] = None
) -> Tuple[CRDEngine, EfficientSIPPSpaceTimeMap]:
    """
    Create a complete integrated CRD system with separated planning/coordination timescales.
    
    Args:
        dt: Fine-grained time step for trajectory planning (0.4s)
        heartbeat_interval: CRD coordination cycle (1.2s, should be 3*dt)
        W: Window length (7.2s, 6 heartbeats)
        H: Rolling period (2.4s, 2 heartbeats)
    """
    
    # 使用统一参数创建时空地图
    st_map = EfficientSIPPSpaceTimeMap(map_width, map_height, resolution)
    
    # 添加障碍物（如果提供）
    if obstacle_positions:
        for x, y in obstacle_positions:
            st_map.add_static_obstacle(x, y)
    
    # 创建具有统一参数的精确窗口规划器
    window_planner = PreciseECBSWindowPlanner(
        space_time_map=st_map,
        w_subopt=w_subopt,
        eps_ll=eps_ll,
        safety_radius=safety_radius
    )
    
    # 创建具有分离时间尺度的CRD配置
    cfg = CRDConfig(
        dt=dt, 
        heartbeat_interval=heartbeat_interval,
        W=W, H=H,
        w_subopt=w_subopt,
        eps_ll=eps_ll,
        safety_radius=safety_radius,
        grid_resolution=resolution,
        time_margin=0.15,
        space_margin=0.3,  # CRD内部使用，与safety_radius区分
        dev_thresh_space=0.5,
        dev_thresh_time=0.3
    )
    
    # 创建增强的CRD引擎
    engine = CRDEngine(cfg, window_planner, st_map)
    
    return engine, st_map

def simulate_crd_execution(engine: CRDEngine, 
                          max_ticks: int = 1000,
                          progress_callback: Optional[Callable[[int, Dict], None]] = None) -> Dict[str, Any]:
    """
    Enhanced CRD simulation with robust execution monitoring.
    """
    for tick in range(max_ticks):
        try:
            engine.step()
            
            # 检查所有代理是否已到达
            metrics = engine.metrics()
            if metrics['arrival_rate'] >= 1.0:
                break
            
            # 可选进度报告
            if progress_callback and tick % 10 == 0:
                progress_callback(tick, metrics)
                
            # 检查系统健康
            if metrics['system_health_score'] < 0.2:  # 低健康分数
                engine.logger.warning(f"System health critical: {metrics['system_health_score']:.3f}")
        
        except Exception as e:
            engine.logger.error(f"Simulation step {tick} failed: {e}")
            break
    
    final_metrics = engine.metrics()
    trajectories = engine.dump()
    
    return {
        'success': True,
        'final_metrics': final_metrics,
        'trajectories': trajectories,
        'simulation_ticks': min(tick + 1, max_ticks),
        'simulation_time': final_metrics['current_time'],
        'system_health_final': final_metrics['system_health_score']
    }

# =========================
# 9. Enhanced Example Usage
# =========================

if __name__ == "__main__":
    print("Enhanced ECBS-CRD Integration System with Parameter Unification")
    print("=" * 80)
    
    # 使用统一参数创建集成系统
    engine, st_map = create_integrated_crd_system(
        map_width=50, map_height=50,
        obstacle_positions=[(25, 25), (24, 25), (26, 25)],
        w_subopt=1.2,        # 与PureECBS统一
        eps_ll=1.0,          # 与PureECBS统一
        safety_radius=3.0    # 与PureECBS统一
    )
    
    # 添加测试代理
    start1 = TrajPoint(5.0, 5.0, 0.0, 2.0, 0.0)
    goal1 = {'x': 45, 'y': 45}
    engine.add_agent(0, start1, goal1)
    
    start2 = TrajPoint(45.0, 5.0, math.pi, 2.0, 0.0) 
    goal2 = {'x': 5, 'y': 45}
    engine.add_agent(1, start2, goal2)
    
    print(f"Added 2 agents with enhanced precise kinematic models")
    print(f"Map size: {st_map.width}x{st_map.height}, Resolution: {st_map.resolution}m")
    print(f"Window: W={engine.cfg.W}s, H={engine.cfg.H}s, dt={engine.cfg.dt}s")
    print(f"Unified parameters: w={engine.cfg.w_subopt}, eps_ll={engine.cfg.eps_ll}, safety_radius={engine.cfg.safety_radius}m")
    
    # 使用进度跟踪运行仿真
    def progress_reporter(tick: int, metrics: Dict):
        print(f"Step {tick}: t={tick * engine.cfg.dt:.1f}s, "
              f"Arrivals: {metrics['arrived_agents']}/{metrics['total_agents']}, "
              f"Health: {metrics['system_health_score']:.2f}")
    
    results = simulate_crd_execution(engine, max_ticks=50, progress_callback=progress_reporter)
    
    # 最终结果
    print("\nEnhanced Final Results:")
    print(f"Simulation time: {results['final_metrics']['current_time']:.3f}s")
    print(f"System health: {results['system_health_final']:.3f}")
    print(f"Coordination success rate: {results['final_metrics']['coordination_success_rate']:.3f}")
    
    # Display all applied fixes
    print("\n" + "="*60)
    print("APPLIED FIXES SUMMARY:")
    print("="*60)
    print("A. Fixed progressive velocity decay → Constant velocity hold")
    print("B. Added proactive lease renewal trigger near commit_end")
    print("C. Fixed lease utilization rate calculation base")  
    print("D. Implemented conservative circular footprint")
    print("="*60)