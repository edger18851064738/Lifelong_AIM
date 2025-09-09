#!/usr/bin/env python3
"""
Advanced Portal.py - 理论正确的连续时间路径MAPF系统
集成理论正确的ECBS、精确运动学模型、严格冲突检测和轨迹优化

核心功能:
1) 每tick调用理论正确的PureECBS在滚动窗口[T_k, T_k+H]上求解
2) 轨迹双缓冲（staged→active），按sample_dt追加记录全历史
3) 精确运动学模型和严格冲突检测
4) QP轨迹优化和智能朝向计算
5) 完整的生命周期管理和可视化导出

修复版本说明:
- 统一时间基：所有VehicleState.t使用绝对仿真时间
- 删除重复实现：仅保留新版组件
- 强制每tick采样：确保轨迹数据连续性
- 到达判定迟滞：防止抖动误检
- 动态占用前瞻：考虑即将激活的staged计划
- 资源控制：轨迹存储容量限制
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Iterable, Callable, Any, Set
import heapq
import math
import random
import json
import time
import numpy as np
from enum import Enum
from collections import deque

# 导入理论正确的ECBS组件
try:
    from PureECBS import (
        EfficientSIPPSpaceTimeMap,
        VHybridSIPPPlanner,
        TheoreticallyCorrectECBS,
        Agent, Node, VehicleState, PlanningMode,
        StrictConflictDetector,
        TrajectoryOptimizer,
        PreciseKinematicModel
    )
    HAS_PUREECBS = True
    print("✅ 成功导入理论正确的PureECBS组件")
except ImportError as e:
    HAS_PUREECBS = False
    print(f"⚠️ PureECBS导入失败: {e}")
    print("   将使用占位实现")

# 可选的可视化依赖
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.animation import FuncAnimation
    HAS_VIZ = True
except ImportError:
    HAS_VIZ = False

# QP优化依赖
try:
    import cvxpy as cp
    HAS_CVXPY = True
except ImportError:
    HAS_CVXPY = False

# =========================
# 0) 配置与基本数据结构
# =========================

@dataclass
class Config:
    """高级配置参数"""
    # 与PureECBS对齐的关键参数
    cap: int = 5                 # 并发上限（提升到5）
    targets: int = 15            # 总任务量
    seed: int = 42

    # 调试模式配置
    debug_mode: bool = True              # 启用调试模式
    planning_interval: float = 3.0       # 调试：每3s规划一次
    tick_H: float = 0.3                  # 调试：更小的心跳间隔便于观察
    
    # 正常运行配置（调试完成后使用）
    # planning_interval: float = 1.0    # 正常：每1s规划一次  
    # tick_H: float = 1.0               # 正常：1s心跳间隔

    # 滚动窗 & 时间
    window_H: float = 15.0       # 规划窗口H（调试时稍长）
    commit_h: float = 3.0        # 承诺窗τc（调试时稍长）

    # 车辆生成策略（调试优化）
    initial_spawn_count: int = 3          # 调试：减少初始车辆便于观察
    periodic_spawn_interval: float = 9.0  # 调试：更长补车间隔
    respawn_delay: float = 1.0            # 到达后补车延迟

    # PureECBS求解参数
    w_bound: float = 1.2         # 有界次优系数w
    eps_ll: float = 1.0          # 低层次优化参数
    step_dt: float = 0.4         # 离散时隙

    # 精确运动学参数
    v_max: float = 6.0           # 最大速度
    a_max: float = 2.5           # 最大加速度
    max_steer: float = 0.6       # 最大转向角
    wheelbase: float = 2.8       # 轴距
    vehicle_length: float = 5.0  # 车身长度
    vehicle_width: float = 2.5   # 车身宽度

    # 执行与记录
    sample_dt: float = 0.1       # 轨迹采样间隔
    safety_distance: float = 3.0 # 安全距离

    # 优化选项
    use_qp_optimization: bool = False     # 调试：关闭QP优化减少复杂度
    use_strict_conflicts: bool = True     # 启用严格冲突检测
    recalc_theta_after_qp: bool = True    # QP后重算朝向
    
    # 到达判定迟滞参数
    arrival_threshold_in: float = 2.0     # 进入半径
    arrival_threshold_out: float = 3.0    # 离开半径  
    arrival_stable_time: float = 0.5      # 稳定时间要求
    
    # 资源控制
    max_trajectory_points: int = 10000    # 单agent最大轨迹点数
    trajectory_cleanup_ratio: float = 0.7 # 清理时保留比例
    
    # 开关
    log_enabled: bool = True
    animate_enabled: bool = True
    use_dummy_solver: bool = False    # 仅用于调试
    keep_full_history: bool = True 
@dataclass
class PortalSite:
    """门户站点"""
    id: int
    x: float
    y: float
    theta: float = 0.0      # 默认朝向
    capacity: int = 10      # 门户容量

@dataclass
class TrajPoint:
    """轨迹点（兼容旧接口）"""
    t: float    # 绝对仿真时间
    x: float
    y: float
    theta: float
    v: float

    @classmethod
    def from_vehicle_state(cls, state: VehicleState) -> 'TrajPoint':
        """从VehicleState转换"""
        return cls(
            t=state.t,    # 保持绝对时间
            x=state.x,
            y=state.y,
            theta=state.theta,
            v=state.v
        )

@dataclass(order=True)
class ScheduledSpawn:
    time: float
    portal_id: int = field(compare=False)

@dataclass(order=True)
class ScheduledArrival:
    time: float
    aid: int = field(compare=False)
    portal_id: int = field(compare=False)
    plan_version: int = field(compare=False)

@dataclass
class PlanVersion:
    """计划版本 - 使用绝对时间基"""
    version: int
    t_swap: float
    commit_h: float
    trajectory: List[VehicleState]     # 所有VehicleState.t均为绝对时间
    constraints_used: List[Any] = field(default_factory=list)
    lower_bound: float = 0.0
    upper_bound: float = 0.0

    @property
    def traj(self) -> List[TrajPoint]:
        """兼容性属性：转换为TrajPoint列表"""
        return [TrajPoint.from_vehicle_state(state) for state in self.trajectory]

@dataclass
class ActiveVehicle:
    """活跃车辆"""
    aid: int
    start_portal: int
    goal_portal: int
    spawn_time: float
    plan_active: Optional[PlanVersion] = None
    plan_staged: Optional[PlanVersion] = None
    executed_trace: List[TrajPoint] = field(default_factory=list)
    arrived: bool = False
    
    # 到达状态追踪（用于迟滞判定）
    in_arrival_zone: bool = False
    arrival_zone_enter_time: Optional[float] = None
    
    # 车辆参数
    max_speed: float = 6.0
    max_accel: float = 2.5
    max_steer: float = 0.6
    wheelbase: float = 2.8
    length: float = 5.0
    width: float = 2.5

# =========================
# 1) 外置存储与管理组件
# =========================

class PlanStore:
    """计划版本仓库：管理active/staged计划的完整生命周期"""
    
    def __init__(self):
        self.active_plans: Dict[int, PlanVersion] = {}
        self.staged_plans: Dict[int, PlanVersion] = {}
        self.plan_history: Dict[int, List[PlanVersion]] = {}  # 历史版本
        self.activation_queue: List[Tuple[float, int, PlanVersion]] = []  # (t_swap, aid, plan)
    
    def publish(self, aid: int, plan: PlanVersion) -> None:
        """发布新计划到staged状态"""
        self.staged_plans[aid] = plan
        
        # 添加到激活队列
        heapq.heappush(self.activation_queue, (plan.t_swap, aid, plan))
        
        # 记录历史
        if aid not in self.plan_history:
            self.plan_history[aid] = []
        self.plan_history[aid].append(plan)
    
    def activate_due(self, now: float) -> List[int]:
        """激活到期的staged计划，返回受影响的agent列表"""
        activated_aids = []
        
        while self.activation_queue and self.activation_queue[0][0] <= now:
            t_swap, aid, plan = heapq.heappop(self.activation_queue)
            
            # 检查是否仍是当前staged计划（避免过时激活）
            if aid in self.staged_plans and self.staged_plans[aid].version == plan.version:
                self.active_plans[aid] = plan
                del self.staged_plans[aid]
                activated_aids.append(aid)
        
        return activated_aids
    
    def get_active(self, aid: int) -> Optional[PlanVersion]:
        """获取当前活跃计划"""
        return self.active_plans.get(aid)
    
    def get_staged(self, aid: int) -> Optional[PlanVersion]:
        """获取当前暂存计划"""
        return self.staged_plans.get(aid)
    
    def get_plan_at(self, aid: int, t: float) -> Optional[PlanVersion]:
        """历史回溯：查找指定时间点应该活跃的计划"""
        if aid not in self.plan_history:
            return None
        
        # 按t_swap倒序查找第一个满足条件的计划
        for plan in reversed(self.plan_history[aid]):
            if plan.t_swap <= t:
                return plan
        
        return None
    
    def get_future_active_plans(self, current_time: float, lookahead: float) -> Dict[int, PlanVersion]:
        """获取未来将激活的计划（用于动态占用前瞻）"""
        future_plans = {}
        for t_swap, aid, plan in self.activation_queue:
            if current_time <= t_swap <= current_time + lookahead:
                # 确认仍是当前staged计划
                if aid in self.staged_plans and self.staged_plans[aid].version == plan.version:
                    future_plans[aid] = plan
        return future_plans
    
    def remove_agent(self, aid: int) -> None:
        """移除agent的所有计划（到达时清理）"""
        self.active_plans.pop(aid, None)
        self.staged_plans.pop(aid, None)
        
        # 从激活队列中移除（通过重建队列，简单但有效）
        new_queue = [(t, a, p) for t, a, p in self.activation_queue if a != aid]
        self.activation_queue = new_queue
        heapq.heapify(self.activation_queue)

class TrajectoryStore:
    """执行轨迹仓库：append-only存储与高效查询，带资源控制"""
    
    def __init__(self, config: Config):
        self.trajectories: Dict[int, deque] = {}  # 使用deque支持高效首尾操作
        self.last_points: Dict[int, TrajPoint] = {}
        self.config = config
    
    def append_segment(self, aid: int, pts: List[TrajPoint]) -> None:
        """追加轨迹段，带容量控制"""
        if not pts:
            return
        
        if aid not in self.trajectories:
            self.trajectories[aid] = deque()
        
        # 追加新点
        self.trajectories[aid].extend(pts)
        self.last_points[aid] = pts[-1]
        
        # 容量控制：超过限制时清理旧数据
        if len(self.trajectories[aid]) > self.config.max_trajectory_points:
            keep_count = int(self.config.max_trajectory_points * self.config.trajectory_cleanup_ratio)
            # 保留最新的keep_count个点
            while len(self.trajectories[aid]) > keep_count:
                self.trajectories[aid].popleft()
    
    def append_interpolated_point(self, aid: int, t: float, x: float, y: float, 
                                theta: float, v: float) -> None:
        """追加单个插值点"""
        point = TrajPoint(t=t, x=x, y=y, theta=theta, v=v)
        self.append_segment(aid, [point])
    
    def iter_window(self, aid: int, t0: float, t1: float) -> List[TrajPoint]:
        """窗口查询：返回指定时间窗口内的轨迹点"""
        if aid not in self.trajectories:
            return []
        
        return [pt for pt in self.trajectories[aid] if t0 <= pt.t <= t1]
    
    def last_point(self, aid: int) -> Optional[TrajPoint]:
        """获取最新轨迹点"""
        return self.last_points.get(aid)
    
    def get_all(self, aid: int) -> List[TrajPoint]:
        """获取完整轨迹"""
        return list(self.trajectories.get(aid, []))
    
    def remove_agent(self, aid: int) -> None:
        """移除agent轨迹（到达时清理）"""
        self.trajectories.pop(aid, None)
        self.last_points.pop(aid, None)
    
    def flush_jsonl(self, path: str) -> None:
        """导出为JSONL格式"""
        with open(path, 'w', encoding='utf-8') as f:
            for aid, trajectory in self.trajectories.items():
                for pt in trajectory:
                    record = {'aid': aid, **pt.__dict__}
                    f.write(json.dumps(record) + '\n')

class PositionEstimator:
    """位置估计器：一致的插值/外推实现，基于绝对时间"""
    
    def __init__(self, plan_store: PlanStore, traj_store: TrajectoryStore, 
                 portals: List[PortalSite], tick_H: float):
        self.plan_store = plan_store
        self.traj_store = traj_store
        self.portals = {p.id: p for p in portals}
        self.tick_H = tick_H
    
    def estimate(self, aid: int, t: float) -> Optional[Tuple[float, float, float, float]]:
        """估计位置：返回(x, y, theta, v)，基于绝对时间"""
        # 策略1: 从活跃计划插值
        active_plan = self.plan_store.get_active(aid)
        if active_plan and active_plan.trajectory:
            pos = self._interpolate_from_plan_absolute(active_plan, t)
            if pos:
                return pos
        
        # 策略2: 从已执行轨迹外推
        last_pt = self.traj_store.last_point(aid)
        if last_pt:
            # 简单外推：保持最后状态
            return (last_pt.x, last_pt.y, last_pt.theta, last_pt.v)
        
        # 策略3: 历史计划回溯
        historical_plan = self.plan_store.get_plan_at(aid, t)
        if historical_plan and historical_plan.trajectory:
            pos = self._interpolate_from_plan_absolute(historical_plan, t)
            if pos:
                return pos
        
        return None  # 无法估计
    
    def estimate_node(self, aid: int, t: float, geom) -> Optional[Node]:
        """估计网格节点位置"""
        pos = self.estimate(aid, t)
        if pos:
            x, y = pos[0], pos[1]
            node_x = int(x / geom.resolution)
            node_y = int(y / geom.resolution)
            node_x = max(0, min(geom.map_width - 1, node_x))
            node_y = max(0, min(geom.map_height - 1, node_y))
            return Node(node_x, node_y)
        return None
    
    def estimate_with_fallback(self, aid: int, t: float, start_portal_id: int) -> Tuple[float, float, float, float]:
        """带门户回退的估计"""
        pos = self.estimate(aid, t)
        if pos:
            return pos
        
        # 最终回退：起始门户
        portal = self.portals.get(start_portal_id)
        if portal:
            return (portal.x, portal.y, portal.theta, 1.0)
        
        return (0.0, 0.0, 0.0, 1.0)
    
    def _interpolate_from_plan_absolute(self, plan: PlanVersion, t: float) -> Optional[Tuple[float, float, float, float]]:
        """从计划中插值位置，使用绝对时间基"""
        trajectory = plan.trajectory
        if not trajectory:
            return None
        
        # 所有VehicleState.t都是绝对时间，直接比较
        if t <= trajectory[0].t:
            state = trajectory[0]
            return (state.x, state.y, state.theta, state.v)
        
        if t >= trajectory[-1].t:
            state = trajectory[-1]
            return (state.x, state.y, state.theta, state.v)
        
        # 线性插值
        for i in range(len(trajectory) - 1):
            t0, t1 = trajectory[i].t, trajectory[i+1].t
            if t0 <= t <= t1:
                if abs(t1 - t0) < 1e-6:
                    state = trajectory[i]
                else:
                    alpha = (t - t0) / (t1 - t0)
                    s0, s1 = trajectory[i], trajectory[i+1]
                    x = s0.x + alpha * (s1.x - s0.x)
                    y = s0.y + alpha * (s1.y - s0.y)
                    theta = s0.theta + alpha * (s1.theta - s0.theta)
                    v = s0.v + alpha * (s1.v - s0.v)
                    return (x, y, theta, v)
        
        return None

class ArrivalDetector:
    """到达判定与事件输出，带迟滞防抖"""
    
    def __init__(self, portals: List[PortalSite], config: Config):
        self.portals = {p.id: p for p in portals}
        self.config = config
        
        # 迟滞状态跟踪
        self.vehicle_states: Dict[int, Dict] = {}  # aid -> state_dict
    
    def feed(self, aid: int, pts_tail: List[TrajPoint], goal_pid: int, 
             plan_version: int = 0) -> Optional[ScheduledArrival]:
        """检测到达事件，带迟滞逻辑"""
        if not pts_tail or goal_pid not in self.portals:
            return None
        
        goal_portal = self.portals[goal_pid]
        last_pt = pts_tail[-1]
        
        distance = math.sqrt(
            (last_pt.x - goal_portal.x)**2 + 
            (last_pt.y - goal_portal.y)**2
        )
        
        # 获取或创建状态跟踪
        if aid not in self.vehicle_states:
            self.vehicle_states[aid] = {
                'in_zone': False,
                'enter_time': None,
                'last_check_time': last_pt.t
            }
        
        state = self.vehicle_states[aid]
        
        # 迟滞逻辑
        if not state['in_zone']:
            # 当前不在区域内，检查是否进入
            if distance <= self.config.arrival_threshold_in:
                state['in_zone'] = True
                state['enter_time'] = last_pt.t
                print(f"    车辆{aid}进入到达区域 (距离={distance:.2f})")
        else:
            # 当前在区域内，检查是否离开或满足到达条件
            if distance > self.config.arrival_threshold_out:
                state['in_zone'] = False
                state['enter_time'] = None
                print(f"    车辆{aid}离开到达区域 (距离={distance:.2f})")
            else:
                # 仍在区域内，检查是否满足稳定时间
                if (state['enter_time'] is not None and 
                    last_pt.t - state['enter_time'] >= self.config.arrival_stable_time):
                    
                    # 满足到达条件
                    del self.vehicle_states[aid]  # 清理状态
                    return ScheduledArrival(
                        time=last_pt.t,
                        aid=aid,
                        portal_id=goal_pid,
                        plan_version=plan_version
                    )
        
        state['last_check_time'] = last_pt.t
        return None
    
    def cleanup_agent(self, aid: int) -> None:
        """清理agent的状态跟踪"""
        self.vehicle_states.pop(aid, None)

class SpawnScheduler:
    """统一生成调度器 - 支持调试模式的协同规划"""
    
    def __init__(self, portals: List[PortalSite], cfg: Config):
        self.portals = portals
        self.cfg = cfg
        self.last_periodic_time = 0.0
        self.spawn_queue: List[ScheduledSpawn] = []
        self.pending_respawns: List[Tuple[int, float]] = []  # (portal_id, request_time)
        
        # 初始生成
        self._schedule_initial_spawns()
    
    def _schedule_initial_spawns(self):
        """安排初始生成"""
        spawn_count = min(self.cfg.initial_spawn_count, len(self.portals))
        for i in range(spawn_count):
            portal = self.portals[i]
            spawn_time = i * 0.5  # 错开生成，但在第一次规划前完成
            heapq.heappush(self.spawn_queue, ScheduledSpawn(time=spawn_time, portal_id=portal.id))
    
    def tick(self, now: float, active_count: int, done_count: int, 
             used_start_portals: Set[int], is_planning_tick: bool = False) -> List[int]:
        """返回当前tick需要生成的门户ID列表
        
        Args:
            is_planning_tick: 是否为规划tick，补车只在规划tick执行
        """
        spawns = []
        
        # 1) 处理队列中到期的生成
        while self.spawn_queue and self.spawn_queue[0].time <= now:
            spawn = heapq.heappop(self.spawn_queue)
            if active_count < self.cfg.cap:
                spawns.append(spawn.portal_id)
                active_count += 1
                if self.cfg.log_enabled:
                    print(f"    执行预定生成: P{spawn.portal_id}")
        
        # 2) 在规划tick处理定时补车和积压的respawn
        if is_planning_tick:
            # 处理定时补车
            time_since_last = now - self.last_periodic_time
            if (time_since_last >= self.cfg.periodic_spawn_interval and
                active_count < self.cfg.cap and 
                done_count < self.cfg.targets):
                
                spawn_portal = self._choose_spawn_portal(used_start_portals)
                if spawn_portal is not None:
                    spawns.append(spawn_portal)
                    active_count += 1
                    self.last_periodic_time = now
                    if self.cfg.log_enabled:
                        print(f"    定时补车生成: P{spawn_portal}")
            
            # 处理积压的respawn请求
            respawns_to_process = []
            for portal_id, request_time in self.pending_respawns:
                if now >= request_time and active_count < self.cfg.cap:
                    spawns.append(portal_id)
                    active_count += 1
                    respawns_to_process.append((portal_id, request_time))
                    if self.cfg.log_enabled:
                        print(f"    处理积压补车: P{portal_id} (延迟{now - request_time:.1f}s)")
            
            # 从积压列表中移除已处理的
            for item in respawns_to_process:
                self.pending_respawns.remove(item)
        
        return spawns
    
    def schedule_respawn(self, portal_id: int, now: float):
        """安排补车：调试模式下推迟到下次规划tick"""
        if self.cfg.debug_mode:
            # 调试模式：积压到下次规划tick统一处理
            request_time = now + self.cfg.respawn_delay
            self.pending_respawns.append((portal_id, request_time))
            if self.cfg.log_enabled:
                print(f"    补车请求积压: P{portal_id} 等待下次规划tick")
        else:
            # 正常模式：立即安排
            spawn_time = now + self.cfg.respawn_delay
            heapq.heappush(self.spawn_queue, ScheduledSpawn(time=spawn_time, portal_id=portal_id))
    
    def _choose_spawn_portal(self, used_start_portals: Set[int]) -> Optional[int]:
        """选择生成门户"""
        unused = [p.id for p in self.portals if p.id not in used_start_portals]
        if unused:
            return random.choice(unused)
        elif self.portals:
            return random.choice(self.portals).id
        return None

# =========================
# 2) 高级可视化记录器
# =========================

class AdvancedVizSink:
    """
    高级可视化记录器：支持理论正确ECBS的统计信息
    """
    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.vehicle_traces: Dict[int, List[TrajPoint]] = {}
        self.vehicle_lifecycle: Dict[int, Dict[str, Any]] = {}
        self.planning_stats: List[Dict[str, Any]] = []
        self.conflict_history: List[Dict[str, Any]] = []
        
    def on_spawn(self, aid: int, t: float, start_pid: int, goal_pid: int):
        if not self.enabled:
            return
        if aid not in self.vehicle_lifecycle:
            self.vehicle_lifecycle[aid] = {"aid": aid, "spawn_time": t, "events": []}
        self.vehicle_lifecycle[aid]["events"].append(
            {"type": "spawn", "t": t, "start": start_pid, "goal": goal_pid}
        )

    def on_plan_publish(self, aid: int, version: int, t_swap: float, commit_h: float,
                       lower_bound: float = 0.0, upper_bound: float = 0.0):
        if not self.enabled:
            return
        self.vehicle_lifecycle[aid]["events"].append({
            "type": "plan", "version": version, "t_swap": t_swap, 
            "commit_h": commit_h, "lower_bound": lower_bound, "upper_bound": upper_bound
        })

    def on_arrival(self, aid: int, t: float, portal_id: int):
        if not self.enabled:
            return
        self.vehicle_lifecycle[aid]["arrive_time"] = t
        self.vehicle_lifecycle[aid]["events"].append(
            {"type": "arrival", "t": t, "portal": portal_id}
        )

    def on_planning_stats(self, t: float, stats: Dict[str, Any]):
        """记录规划统计信息"""
        if not self.enabled:
            return
        self.planning_stats.append({"time": t, **stats})

    def on_conflict_detected(self, t: float, conflict_info: Dict[str, Any]):
        """记录冲突检测信息"""
        if not self.enabled:
            return
        self.conflict_history.append({"time": t, **conflict_info})

    def record_exec(self, aid: int, pts: Iterable[TrajPoint]):
        if not self.enabled:
            return
        buf = self.vehicle_traces.setdefault(aid, [])
        buf.extend(pts)

    def export_all(self) -> Dict[str, Any]:
        """导出完整数据"""
        return {
            "traces": {aid: [p.__dict__ for p in pts] for aid, pts in self.vehicle_traces.items()},
            "lifecycle": self.vehicle_lifecycle,
            "planning_stats": self.planning_stats,
            "conflict_history": self.conflict_history
        }

# =========================
# 2) 地图数据结构（兼容R2_core.py）
# =========================

@dataclass
class GridMap:
    """网格地图（兼容R2_core.py）"""
    grid: List[List[int]]
    resolution: float = 1.0
    
    @property
    def H(self) -> int:
        return len(self.grid)
    
    @property 
    def W(self) -> int:
        return len(self.grid[0]) if self.grid else 0

@dataclass
class Portal:
    """门户（兼容R2_core.py）"""
    id: int
    x: int
    y: int
    theta: float = 0.0

def load_map_from_json(path: str) -> Tuple[GridMap, List[Portal]]:
    """兼容R2_core.py的地图加载器"""
    print(f"🗺️ 加载地图: {path}")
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

# =========================
# 3) 高级几何与坐标转换管理
# =========================

class AdvancedGeometry:
    """
    高级几何管理器：处理Portal系统与PureECBS的坐标系统对接
    关键：Portal使用数组系(左上原点)，PureECBS使用世界系(左下原点)
    """
    def __init__(self, grid_map: GridMap, portals: List[Portal]):
        self.grid_map = grid_map
        self.portals = {p.id: p for p in portals}
        self.map_width = grid_map.W
        self.map_height = grid_map.H
        self.resolution = grid_map.resolution
        
        # 创建时空地图（世界坐标系）
        world_width = self.map_width * self.resolution
        world_height = self.map_height * self.resolution
        self.st_map = EfficientSIPPSpaceTimeMap(world_width, world_height, self.resolution)
        
        # 加载静态障碍物（需要坐标转换）
        self._load_static_obstacles()
        
        # 门户节点映射（预计算转换后的坐标）
        self._entry_nodes = {}
        self._goal_nodes = {}
        self._setup_portal_nodes()
        
        print(f"几何系统初始化: {self.map_width}x{self.map_height}, 分辨率={self.resolution}")

    def _load_static_obstacles(self):
        """加载静态障碍物，处理坐标系转换"""
        obstacle_count = 0
        for gy, row in enumerate(self.grid_map.grid):
            for gx, cell in enumerate(row):
                if cell == 1:  # 障碍物
                    # 数组系 -> 世界系：y翻转
                    world_x = (gx + 0.5) * self.resolution
                    world_y = (self.map_height - 1 - gy + 0.5) * self.resolution
                    self.st_map.add_static_obstacle(world_x, world_y)
                    obstacle_count += 1
        print(f"已加载 {obstacle_count} 个静态障碍物")

    def _setup_portal_nodes(self):
        """设置门户节点，处理坐标系转换"""
        for pid, portal in self.portals.items():
            # Portal坐标是数组系，需转换到世界系再创建Node
            world_x, world_y = self.portal_to_world(portal.x, portal.y)
            
            # 为PureECBS创建Node（使用网格坐标）
            node_x = int(world_x / self.resolution)
            node_y = int(world_y / self.resolution)
            
            # 入口和目标节点稍微偏移以避免重叠
            self._entry_nodes[pid] = Node(
                max(0, node_x - 2), 
                max(0, node_y)
            )
            self._goal_nodes[pid] = Node(
                min(self.map_width - 1, node_x + 2), 
                node_y
            )

    def portal_to_world(self, portal_x: float, portal_y: float) -> Tuple[float, float]:
        """Portal坐标系 -> 世界坐标系"""
        world_x = portal_x * self.resolution
        world_y = (self.map_height - 1 - portal_y) * self.resolution
        return world_x, world_y

    def world_to_portal(self, world_x: float, world_y: float) -> Tuple[float, float]:
        """世界坐标系 -> Portal坐标系"""
        portal_x = world_x / self.resolution
        portal_y = self.map_height - 1 - (world_y / self.resolution)
        return portal_x, portal_y

    def node_to_xy(self, node: Node) -> Tuple[float, float]:
        """Node -> 世界坐标"""
        world_x = node.x * self.resolution
        world_y = node.y * self.resolution
        return world_x, world_y

    def portal_entry_node(self, pid: int) -> Node:
        """获取门户入口节点"""
        return self._entry_nodes.get(pid, Node(0, 0))

    def portal_goal_node(self, pid: int) -> Node:
        """获取门户目标节点"""
        return self._goal_nodes.get(pid, Node(0, 0))

    def reachable_portals(self, src_pid: int) -> List[int]:
        """获取可达门户列表"""
        return [pid for pid in self.portals if pid != src_pid]

# =========================
# 3) 理论正确的PureECBS适配器（仅新版本）
# =========================

class TheoreticallCorrectECBSAdapter:
    """
    重构后的ECBS适配器：使用外置PositionEstimator，带动态占用前瞻
    """
    
    def __init__(self, cfg: Config, geom: AdvancedGeometry, position_estimator: PositionEstimator):
        self.cfg = cfg
        self.geom = geom
        self.position_estimator = position_estimator
        
        if HAS_PUREECBS:
            # 创建理论正确的组件
            self.lowlevel = VHybridSIPPPlanner(
                space_time_map=geom.st_map,
                planning_mode=PlanningMode.ECBS,
                eps_ll=cfg.eps_ll
            )
            
            self.ecbs_solver = TheoreticallyCorrectECBS(
                w=cfg.w_bound,
                eps_ll=cfg.eps_ll,
                safety_distance=cfg.safety_distance,
                grid_resolution=1.0
            )
            
            self.conflict_detector = StrictConflictDetector(
                safety_distance=cfg.safety_distance,
                grid_resolution=1.0
            ) if cfg.use_strict_conflicts else None
            
            self.trajectory_optimizer = TrajectoryOptimizer() if (
                cfg.use_qp_optimization and HAS_CVXPY) else None
            
            self.kinematic_model = PreciseKinematicModel(wheelbase=cfg.wheelbase)
            
            print("重构后ECBS适配器初始化完成")
        else:
            print("使用占位ECBS实现")
            self.lowlevel = None
            self.ecbs_solver = None
            self.conflict_detector = None
            self.trajectory_optimizer = None
            self.kinematic_model = None

    def plan_window(self, T_k: float, active: Dict[int, ActiveVehicle]) -> Tuple[Dict[int, PlanVersion], Dict[str, Any]]:
        """使用PositionEstimator的窗口化规划，带动态占用前瞻"""
        if not HAS_PUREECBS or self.cfg.use_dummy_solver:
            return self._dummy_plan(T_k, active)
        
        stats = {"success": False, "planning_time": 0.0, "nodes_expanded": 0, "conflicts_resolved": 0}
        
        try:
            # 使用PositionEstimator构建agents
            agents = self._build_agents_with_estimator(T_k, active)
            if not agents:
                return {}, stats
            
            # 更新动态占用（包含前瞻）
            self._update_dynamic_occupancy_with_lookahead(T_k, active)
            
            # 调用理论正确的ECBS
            start_time = time.time()
            
            print(f"  ECBS求解开始 (基于PositionEstimator的当前位置 + 前瞻占用)")
            
            result = self.ecbs_solver.solve(
                agents=agents,
                lowlevel_planner=self.lowlevel,
                w=self.cfg.w_bound,
                eps_ll=self.cfg.eps_ll
            )
            
            planning_time = time.time() - start_time
            
            if result and result.get('success', False):
                solution = result['solution']
                
                # 验证理论边界
                theory_bound = result.get('theory_bound', self.cfg.w_bound * self.cfg.eps_ll)
                lower_bound = result.get('lower_bound', 0.0)
                upper_bound = result.get('upper_bound', result.get('cost', 0.0))
                
                print(f"  ECBS成功: 代价={upper_bound:.3f}, 下界={lower_bound:.3f}, 理论保证=≤{theory_bound:.2f}×OPT")
                
                # 可选的QP优化
                if self.trajectory_optimizer:
                    try:
                        solution = self.trajectory_optimizer.optimize_trajectories(solution)
                        if self.cfg.recalc_theta_after_qp:
                            solution = self._recalc_headings(solution)
                    except Exception as e:
                        print(f"  QP优化失败: {e}")
                
                # 构建计划版本（确保使用绝对时间）
                plans = self._build_plan_versions_absolute_time(T_k, active, solution, result)
                
                # 更新统计信息
                stats.update({
                    "success": True,
                    "planning_time": planning_time,
                    "cost": result.get('cost', 0.0),
                    "lower_bound": lower_bound,
                    "upper_bound": upper_bound,
                    "theory_bound": theory_bound
                })
                
                if 'stats' in result:
                    stats.update(result['stats'])
                
                return plans, stats
            
        except Exception as e:
            planning_time = time.time() - start_time
            print(f"  ECBS规划异常: {e}")
            stats["error"] = str(e)
            stats["planning_time"] = planning_time
        
        return {}, stats

    def _build_agents_with_estimator(self, T_k: float, active: Dict[int, ActiveVehicle]) -> List[Agent]:
        """使用PositionEstimator构建Agent列表"""
        agents = []
        
        for aid, av in active.items():
            # 使用PositionEstimator获取当前位置节点
            start_node = self.position_estimator.estimate_node(aid, T_k, self.geom)
            
            # 回退策略：如果无法估计，使用门户入口
            if start_node is None:
                start_node = self.geom.portal_entry_node(av.start_portal)
            
            goal_node = self.geom.portal_goal_node(av.goal_portal)
            
            agent = Agent(
                id=aid,
                start=start_node,
                goal=goal_node,
                priority=1.0,
                max_speed=av.max_speed,
                max_accel=av.max_accel,
                max_steer=av.max_steer,
                wheelbase=av.wheelbase,
                length=av.length,
                width=av.width
            )
            agents.append(agent)
        
        return agents

    def _update_dynamic_occupancy_with_lookahead(self, T_k: float, active: Dict[int, ActiveVehicle]):
        """更新动态占用，包含前瞻staged计划"""
        # 1) 当前active计划
        for aid, av in active.items():
            active_plan = self.position_estimator.plan_store.get_active(aid)
            if active_plan and active_plan.trajectory:
                self.geom.st_map.add_agent_trajectory(
                    agent_id=aid,
                    trajectory=active_plan.trajectory,
                    safety_radius=self.cfg.safety_distance
                )
        
        # 2) 前瞻staged计划（即将激活的一小段）
        lookahead_time = 2.0  # 前瞻2秒
        future_plans = self.position_estimator.plan_store.get_future_active_plans(T_k, lookahead_time)
        
        for aid, plan in future_plans.items():
            if plan.trajectory:
                # 只取staged计划的前瞻部分
                lookahead_traj = [state for state in plan.trajectory 
                                if state.t <= T_k + lookahead_time]
                if lookahead_traj:
                    self.geom.st_map.add_agent_trajectory(
                        agent_id=aid + 1000,  # 使用不同ID避免冲突
                        trajectory=lookahead_traj,
                        safety_radius=self.cfg.safety_distance * 0.8  # 稍小的安全半径
                    )

    def _build_plan_versions_absolute_time(self, T_k: float, active: Dict[int, ActiveVehicle], 
                           solution: Dict[int, List[VehicleState]], result: Dict) -> Dict[int, PlanVersion]:
        """构建计划版本，确保使用绝对时间"""
        plans = {}
        version_counter = int(time.time() * 1000) % 10000
        
        for aid, av in active.items():
            if aid in solution:
                trajectory = solution[aid]
                
                # 确保轨迹使用绝对时间
                absolute_trajectory = []
                t_swap = T_k + self.cfg.tick_H
                
                for state in trajectory:
                    # 如果state.t是相对时间，转换为绝对时间
                    if state.t < T_k:  # 可能是相对时间
                        absolute_t = t_swap + state.t
                    else:
                        absolute_t = state.t  # 已经是绝对时间
                    
                    abs_state = VehicleState(
                        x=state.x, y=state.y, theta=state.theta, v=state.v,
                        t=absolute_t,  # 使用绝对时间
                        steer=state.steer, acceleration=state.acceleration
                    )
                    absolute_trajectory.append(abs_state)
                
                plan = PlanVersion(
                    version=version_counter,
                    t_swap=t_swap,
                    commit_h=self.cfg.commit_h,
                    trajectory=absolute_trajectory,  # 绝对时间轨迹
                    lower_bound=result.get('lower_bound', 0.0) / len(active),
                    upper_bound=result.get('upper_bound', 0.0) / len(active)
                )
                plans[aid] = plan
        
        return plans

    def _recalc_headings(self, solution: Dict[int, List[VehicleState]]) -> Dict[int, List[VehicleState]]:
        """重新计算朝向"""
        for aid, trajectory in solution.items():
            if len(trajectory) >= 2:
                for i in range(len(trajectory)):
                    if i == 0 and len(trajectory) > 1:
                        dx = trajectory[1].x - trajectory[0].x
                        dy = trajectory[1].y - trajectory[0].y
                    elif i == len(trajectory) - 1:
                        dx = trajectory[-1].x - trajectory[-2].x
                        dy = trajectory[-1].y - trajectory[-2].y
                    else:
                        dx = trajectory[i+1].x - trajectory[i-1].x
                        dy = trajectory[i+1].y - trajectory[i-1].y
                    
                    if abs(dx) > 1e-6 or abs(dy) > 1e-6:
                        trajectory[i].theta = math.atan2(dy, dx)
        
        return solution

    def _dummy_plan(self, T_k: float, active: Dict[int, ActiveVehicle]) -> Tuple[Dict[int, PlanVersion], Dict[str, Any]]:
        """占位规划器，使用绝对时间，允许不同到达时间"""
        plans = {}
        stats = {"success": True, "planning_time": 0.01, "method": "dummy"}
        
        for aid, av in active.items():
            # 使用PositionEstimator获取当前位置
            current_pos = self.position_estimator.estimate_with_fallback(aid, T_k, av.start_portal)
            goal_portal = next((p for p in self.position_estimator.portals.values() if p.id == av.goal_portal), None)
            
            if goal_portal:
                trajectory = []
                
                # 根据距离计算个性化的行程时间
                dx = goal_portal.x - current_pos[0]
                dy = goal_portal.y - current_pos[1]
                distance = math.sqrt(dx*dx + dy*dy)
                avg_speed = 3.0 + random.uniform(-0.5, 0.5)  # 略有不同的速度
                duration = max(2.0, distance / avg_speed)  # 最小2秒，基于距离的个性化时间
                
                # 添加随机延迟避免完全同步
                duration += random.uniform(0, 1.0)
                
                num_points = max(8, int(duration * 2))  # 基于时长的点数
                
                print(f"    车辆{aid}: 距离={distance:.1f}m, 预计用时={duration:.1f}s, 轨迹点={num_points}")
                
                for i in range(num_points + 1):
                    t_relative = i * duration / num_points
                    alpha = i / num_points
                    
                    x = current_pos[0] + alpha * dx
                    y = current_pos[1] + alpha * dy
                    theta = math.atan2(dy, dx)
                    v = avg_speed * (1.0 - 0.3 * alpha)  # 接近目标时减速
                    
                    # 使用绝对时间
                    state = VehicleState(x, y, theta, v, T_k + t_relative)
                    trajectory.append(state)
                
                plan = PlanVersion(
                    version=1,
                    t_swap=T_k + self.cfg.tick_H,
                    commit_h=self.cfg.commit_h,
                    trajectory=trajectory
                )
                plans[aid] = plan
        
        return plans, stats

    def _is_goal_reached(self, state: VehicleState, goal: VehicleState, 
                        tolerance: float = 1.0) -> bool:
        """目标到达检查，ECBS应该允许车辆到达后停止"""
        dx = goal.x - state.x
        dy = goal.y - state.y
        distance = math.sqrt(dx*dx + dy*dy)
        return distance <= tolerance

# =========================
# 4) Portal主体系统（仅新版本）
# =========================

@dataclass
class SimStats:
    tick_idx: int = 0
    total_planning_time: float = 0.0
    successful_plans: int = 0
    failed_plans: int = 0
    total_conflicts_detected: int = 0
    qp_optimizations: int = 0

class AdvancedPortalSim:
    """
    重构后的高级Portal仿真系统：支持调试模式的定期规划
    """
    
    def __init__(self, cfg: Config, grid_map: GridMap, portals: List[Portal]):
        self.cfg = cfg
        random.seed(cfg.seed)
        
        # 转换Portal对象为PortalSite对象
        portal_sites = []
        for p in portals:
            world_x = p.x * grid_map.resolution
            world_y = (grid_map.H - 1 - p.y) * grid_map.resolution
            portal_site = PortalSite(id=p.id, x=world_x, y=world_y, theta=p.theta)
            portal_sites.append(portal_site)
        
        # 核心组件
        self.portals = portal_sites
        self.original_portals = portals
        self.grid_map = grid_map
        self.geom = AdvancedGeometry(grid_map, portals)
        
        # 新的外置组件
        self.plan_store = PlanStore()
        self.traj_store = TrajectoryStore(cfg)
        self.position_estimator = PositionEstimator(
            self.plan_store, self.traj_store, portal_sites, cfg.tick_H
        )
        self.arrival_detector = ArrivalDetector(portal_sites, cfg)
        self.spawn_scheduler = SpawnScheduler(portal_sites, cfg)
        
        # 可视化和规划器
        self.viz = AdvancedVizSink(enabled=cfg.log_enabled)
        self.planner = TheoreticallCorrectECBSAdapter(cfg, self.geom, self.position_estimator)
        
        # 仿真状态
        self.T_k: float = 0.0
        self.tick_idx: int = 0
        self.version_counter: int = 1
        self.next_aid: int = 1
        
        # 调试模式状态
        self.last_planning_time: float = 0.0
        
        # 简化的活跃车辆管理
        self.active: Dict[int, ActiveVehicle] = {}
        self.arrival_q: List[ScheduledArrival] = []
        self.done_count: int = 0
        
        # 统计信息
        self.stats = SimStats()
        
        print(f"重构后Portal系统初始化完成 (调试模式: {cfg.debug_mode})")
        print(f"   地图尺寸: {grid_map.W}x{grid_map.H}")
        print(f"   门户数量: {len(portals)}")
        print(f"   调试配置: 规划间隔={cfg.planning_interval}s, 心跳间隔={cfg.tick_H}s")
        print(f"   初始车辆: {cfg.initial_spawn_count}, 补车间隔={cfg.periodic_spawn_interval}s")

    def tick(self):
        """支持调试模式的tick：定期规划"""
        # 判断是否为规划tick
        time_since_last_planning = self.T_k - self.last_planning_time
        is_planning_tick = time_since_last_planning >= self.cfg.planning_interval
        
        if self.cfg.log_enabled and self.tick_idx % 10 == 0:
            print(f"\n=== Tick {self.tick_idx} (t={self.T_k:.1f}s) ===")
            print(f"活跃: {len(self.active)}, 已完成: {self.done_count}/{self.cfg.targets}")
            if is_planning_tick:
                print(f"*** 规划Tick: 距上次规划{time_since_last_planning:.1f}s ***")
        
        # 1) 激活到期的计划（每tick都要检查）
        activated_aids = self.plan_store.activate_due(self.T_k)
        if activated_aids and self.cfg.log_enabled:
            print(f"  激活计划: {activated_aids}")
        
        # 2) 处理生成（协同规划模式）
        used_start_portals = {av.start_portal for av in self.active.values()}
        spawn_pids = self.spawn_scheduler.tick(
            self.T_k, len(self.active), self.done_count, used_start_portals, is_planning_tick
        )
        for pid in spawn_pids:
            self._do_spawn(pid)

        # 3) 规划并暂存（仅在规划tick执行）
        if is_planning_tick:
            print(f"\n  ====== 开始第{(self.tick_idx//int(self.cfg.planning_interval/self.cfg.tick_H))+1}轮协同规划 ======")
            self._plan_and_stage()
            self.last_planning_time = self.T_k
            print(f"  ====== 规划完成，下次规划时间: t={self.T_k + self.cfg.planning_interval:.1f}s ======\n")
        else:
            # 非规划tick：显示当前执行状态
            if self.cfg.log_enabled and len(self.active) > 0:
                print(f"  === 执行阶段 (距下次规划还有{self.cfg.planning_interval - time_since_last_planning:.1f}s) ===")
                for aid, av in list(self.active.items()):
                    pos = self.position_estimator.estimate(aid, self.T_k)
                    active_plan = self.plan_store.get_active(aid)
                    if pos and active_plan:
                        x, y, theta, v = pos
                        print(f"    车辆{aid}: 位置({x:.1f},{y:.1f}) v={v:.1f} 执行计划v{active_plan.version}")

        # 4) 执行并记录（每tick都要执行）- 带强制采样
        self._integrate_and_record_with_forced_sampling()

        # 5) 处理到达（每tick都要检查）
        while self.arrival_q and self.arrival_q[0].time <= self.T_k:
            arrival = heapq.heappop(self.arrival_q)
            self._do_arrival(arrival.aid, arrival.portal_id, arrival.plan_version)

        # 6) 推进时间
        self.tick_idx += 1
        self.T_k += self.cfg.tick_H
        self.stats.tick_idx = self.tick_idx

    def _plan_and_stage(self):
        """调试优化的规划阶段：详细日志"""
        if not self.active:
            print("  无活跃车辆，跳过规划")
            return
        
        print(f"  === 规划阶段：{len(self.active)}辆车需要规划 ===")
        
        # 显示当前状态
        for aid, av in self.active.items():
            pos = self.position_estimator.estimate(aid, self.T_k)
            goal_portal = next((p for p in self.portals if p.id == av.goal_portal), None)
            
            if pos and goal_portal:
                x, y, theta, v = pos
                dist_to_goal = math.sqrt(
                    (x - goal_portal.x)**2 + (y - goal_portal.y)**2
                )
                
                # 显示计划状态
                active_plan = self.plan_store.get_active(aid)
                staged_plan = self.plan_store.get_staged(aid)
                active_info = f"v{active_plan.version}" if active_plan else "None"
                staged_info = f"v{staged_plan.version}" if staged_plan else "None"
                
                print(f"    车辆{aid}: 位置({x:.1f},{y:.1f}) θ={theta:.2f} v={v:.1f}")
                print(f"             -> 目标P{av.goal_portal}({goal_portal.x:.1f},{goal_portal.y:.1f}), 距离={dist_to_goal:.1f}m")
                print(f"             计划状态: Active={active_info}, Staged={staged_info}")
        
        # 调用ECBS规划器
        print(f"  --- 调用ECBS求解器 ---")
        start_time = time.time()
        plans, plan_stats = self.planner.plan_window(self.T_k, self.active)
        planning_time = time.time() - start_time
        
        print(f"  --- ECBS求解完成，耗时{planning_time:.3f}s ---")
        
        # 更新统计信息
        self.stats.total_planning_time += plan_stats.get("planning_time", 0.0)
        if plan_stats.get("success", False):
            self.stats.successful_plans += 1
            print(f"  规划成功: 代价={plan_stats.get('cost', 0):.2f}")
        else:
            self.stats.failed_plans += 1
            print(f"  规划失败: {plan_stats.get('error', '未知错误')}")
        
        # 记录规划统计
        self.viz.on_planning_stats(self.T_k, plan_stats)
        
        # 发布计划到PlanStore
        if plans:
            print(f"  --- 发布{len(plans)}个新计划 ---")
            for aid, plan in plans.items():
                if aid in self.active:
                    self.plan_store.publish(aid, plan)
                    self.viz.on_plan_publish(
                        aid, plan.version, plan.t_swap, plan.commit_h,
                        plan.lower_bound, plan.upper_bound
                    )
                    
                    if plan.trajectory:
                        duration = plan.trajectory[-1].t - plan.trajectory[0].t
                        print(f"    车辆{aid}: 新计划v{plan.version}, t_swap={plan.t_swap:.2f}, 时长={duration:.1f}s, 轨迹点数={len(plan.trajectory)}")
        else:
            print(f"  --- 无新计划生成 ---")

    def _integrate_and_record_with_forced_sampling(self):
        """执行记录：强制每tick至少一个采样点"""
        t0, t1 = self.T_k, self.T_k + self.cfg.tick_H
        
        for aid, av in list(self.active.items()):
            active_plan = self.plan_store.get_active(aid)
            if not (active_plan and active_plan.trajectory):
                continue
            
            # 提取当前时间段的轨迹点
            trajectory_points = []
            for state in active_plan.trajectory:
                if t0 <= state.t <= t1:
                    traj_point = TrajPoint.from_vehicle_state(state)
                    trajectory_points.append(traj_point)
            
            # 强制采样：确保每tick至少一个点
            if not trajectory_points:
                # 在tick边界插值生成点
                mid_time = (t0 + t1) / 2
                pos = self.position_estimator.estimate(aid, mid_time)
                if pos:
                    x, y, theta, v = pos
                    self.traj_store.append_interpolated_point(aid, mid_time, x, y, theta, v)
                    trajectory_points = [TrajPoint(t=mid_time, x=x, y=y, theta=theta, v=v)]
            
            if trajectory_points:
                # 使用TrajectoryStore记录（已包含容量控制）
                self.traj_store.append_segment(aid, trajectory_points)
                self.viz.record_exec(aid, trajectory_points)
                
                # 使用ArrivalDetector检测到达（带迟滞）
                plan_version = active_plan.version if active_plan else 0
                arrival = self.arrival_detector.feed(
                    aid, trajectory_points, av.goal_portal, plan_version
                )
                if arrival:
                    heapq.heappush(self.arrival_q, arrival)
    def _bootstrap_initial_round(self):
        """🔰 首轮自举：一次性拉起首批车辆并立即激活可执行计划"""
        if self.cfg.log_enabled:
            print("\n🔰 首轮自举：聚合首批车辆并立即生成可执行计划")

        # 1) 拉起首批车辆（无视 spawn_queue 的 time，直接生成，保持你“首轮4车一起”的设定）
        target_n = min(self.cfg.initial_spawn_count, self.cfg.cap)
        used_start_portals = set()
        while len(self.active) < target_n:
            pid = self.spawn_scheduler._choose_spawn_portal(used_start_portals)
            if pid is None:  # 没可用门户就停
                break
            used_start_portals.add(pid)
            self._do_spawn(pid)

        if not self.active:
            if self.cfg.log_enabled:
                print("🔰 自举终止：无活跃车辆")
            return

        # 2) 做一次全局协同规划（与正常流程一致），但**不走 staged 等一拍**，而是立即激活
        plans, stats = self.planner.plan_window(self.T_k, self.active)
        self.viz.on_planning_stats(self.T_k, stats)

        if plans:
            for aid, plan in plans.items():
                # 立即激活
                plan.t_swap = self.T_k

                # 保险：把时间轴整体平移，使首点 ≥ T_k（避免负偏移/相对时刻）
                if plan.trajectory:
                    first_t = plan.trajectory[0].t
                    if first_t < self.T_k:
                        shift = self.T_k - first_t
                        for st in plan.trajectory:
                            st.t += shift

                # 直接放进 active（不走 publish→activate_due 的延迟激活通道）
                self.plan_store.active_plans[aid] = plan
                self.viz.on_plan_publish(
                    aid, plan.version, plan.t_swap, plan.commit_h,
                    plan.lower_bound, plan.upper_bound
                )

            if self.cfg.log_enabled:
                print(f"🔰 自举完成：已为 {len(plans)} 辆车激活首轮计划")
        else:
            if self.cfg.log_enabled:
                print("🔰 自举警告：首轮规划未产出计划，保留 spawn 状态等待下一轮")

        # 3) 让“上次规划时间”记录为当前，从而下次规划按 interval 触发
        self.last_planning_time = self.T_k

    def _do_spawn(self, pid: int):
        """生成车辆 + 立即赋予可执行计划（避免首批车辆轨迹异常）"""
        if len(self.active) >= self.cfg.cap:
            return

        aid = self.next_aid
        self.next_aid += 1
        goal_pid = self._choose_goal(pid)

        # 建立车辆对象
        av = ActiveVehicle(
            aid=aid,
            start_portal=pid,
            goal_portal=goal_pid,
            spawn_time=self.T_k,
            max_speed=self.cfg.v_max,
            max_accel=self.cfg.a_max,
            max_steer=self.cfg.max_steer,
            wheelbase=self.cfg.wheelbase,
            length=self.cfg.vehicle_length,
            width=self.cfg.vehicle_width
        )

        # 注册到活跃集
        self.active[aid] = av
        self.viz.on_spawn(aid, self.T_k, pid, goal_pid)
        if self.cfg.log_enabled:
            print(f"  车辆{aid}生成: P{pid} -> P{goal_pid}")

        # === 启动即有计划：只发布“新车自己的计划”为 active ===
        try:
            # 为了尊重其他车的占用，直接对“当前全部活跃车辆”做一次求解，
            # 但后面只取新车 aid 的那份计划进行发布。
            plans, stats = self.planner.plan_window(self.T_k, self.active)  # 适配器在这里做 ECBS 规划

            if aid in plans and plans[aid].trajectory:
                plan = plans[aid]

                # 将默认的 t_swap = T_k + tick_H 改为“立即生效”
                plan.t_swap = self.T_k

                # 保险处理：把轨迹时间轴整体右移，使其首点 >= T_k
                first_t = plan.trajectory[0].t
                if first_t < self.T_k:
                    shift = self.T_k - first_t
                    for st in plan.trajectory:
                        st.t += shift

                # 直接设为 active（不进 staged 队列、不等激活）
                self.plan_store.active_plans[aid] = plan
                self.viz.on_plan_publish(
                    aid, plan.version, plan.t_swap, plan.commit_h,
                    plan.lower_bound, plan.upper_bound
                )

                if self.cfg.log_enabled:
                    dur = plan.trajectory[-1].t - plan.trajectory[0].t
                    print(f"  车辆{aid}: 启动即有计划 v{plan.version}, 时长={dur:.1f}s, 点数={len(plan.trajectory)}")

            else:
                # 兜底：若规划失败或未返回该车计划，就给一段“保持计划”撑到下个 tick
                # （避免轨迹被门户回退位置误导）
                if not HAS_PUREECBS:
                    if self.cfg.log_enabled:
                        print(f"  车辆{aid}: 无PureECBS，跳过即时计划")
                    return

                px, py = self.portals[pid].x, self.portals[pid].y
                theta = self.portals[pid].theta
                t0 = self.T_k
                t1 = self.T_k + max(self.cfg.tick_H, 0.2)

                hold_traj = [
                    VehicleState(px, py, theta, 0.0, t0),
                    VehicleState(px, py, theta, 0.0, t1),
                ]

                boot = PlanVersion(
                    version=int(time.time() * 1000) % 10000,
                    t_swap=t0,
                    commit_h=self.cfg.commit_h,
                    trajectory=hold_traj
                )
                self.plan_store.active_plans[aid] = boot
                self.viz.on_plan_publish(aid, boot.version, boot.t_swap, boot.commit_h, 0.0, 0.0)
                if self.cfg.log_enabled:
                    print(f"  车辆{aid}: 启动应急保持计划 v{boot.version}，等待下一轮规划")

        except Exception as e:
            # 极端兜底：静止保持
            if self.cfg.log_enabled:
                print(f"  车辆{aid}: 启动计划异常 {e}，使用静止保持")
            if HAS_PUREECBS:
                px, py = self.portals[pid].x, self.portals[pid].y
                theta = self.portals[pid].theta
                t0 = self.T_k
                t1 = self.T_k + max(self.cfg.tick_H, 0.2)
                hold_traj = [
                    VehicleState(px, py, theta, 0.0, t0),
                    VehicleState(px, py, theta, 0.0, t1),
                ]
                boot = PlanVersion(
                    version=int(time.time() * 1000) % 10000,
                    t_swap=t0,
                    commit_h=self.cfg.commit_h,
                    trajectory=hold_traj
                )
                self.plan_store.active_plans[aid] = boot
                self.viz.on_plan_publish(aid, boot.version, boot.t_swap, boot.commit_h, 0.0, 0.0)


    def _choose_goal(self, src_pid: int) -> int:
        """选择目标门户"""
        candidates = [p.id for p in self.portals if p.id != src_pid]
        return random.choice(candidates) if candidates else src_pid

    def _do_arrival(self, aid: int, portal_id: int, plan_version: int):
        """处理到达：使用外置组件清理"""
        if aid not in self.active:
            return

        # 版本检查
        active_plan = self.plan_store.get_active(aid)
        if active_plan and active_plan.version != plan_version:
            return

        # 清理计划/到达检测状态，但**不**清理已执行轨迹（用于全程可视化）
        self.plan_store.remove_agent(aid)           # OK：计划可清
        if hasattr(self, "arrival_detector"):
            self.arrival_detector.cleanup_agent(aid)

        # ⚠️ 保留历史轨迹：不要删
        # if not self.cfg.keep_full_history:
        #     self.traj_store.remove_agent(aid)     # 以前这里会把轨迹删掉，导致只剩最后几辆
        # ↑ 注释或用 keep_full_history 控制

        self.viz.on_arrival(aid, self.T_k, portal_id)
        del self.active[aid]
        self.done_count += 1

        # 安排补车（调试模式下会积压到下次规划tick）
        self.spawn_scheduler.schedule_respawn(portal_id, self.T_k)

        if self.cfg.log_enabled:
            print(f"  车辆{aid}到达P{portal_id}, 已完成{self.done_count}/{self.cfg.targets}")


    # 保持原有的运行和报告方法
    def run(self, max_time: float = 300.0):
        """运行仿真"""
        mode_desc = "调试模式" if self.cfg.debug_mode else "正常模式"
        print(f"开始重构后Portal仿真 ({mode_desc}, 目标: {self.cfg.targets}个完成)")
        if self.cfg.debug_mode:
            print(f"调试配置: 每{self.cfg.planning_interval}s规划一次, 心跳{self.cfg.tick_H}s")

        start_time = time.time()

        # 🔰 新增：首轮自举 —— 让首批车在 t=0 就有可执行计划
        self._bootstrap_initial_round()

        while (self.T_k < max_time and 
            self.done_count < self.cfg.targets and
            (self.active or self.spawn_scheduler.spawn_queue or self.spawn_scheduler.pending_respawns)):

            self.tick()

            # 定期报告
            if self.tick_idx % int(20 / self.cfg.tick_H) == 0:  # 约每20秒报告一次
                elapsed = time.time() - start_time
                print(f"\n进度报告 (Tick {self.tick_idx}):")
                print(f"   时间: {self.T_k:.1f}s, 实际用时: {elapsed:.1f}s")
                print(f"   完成率: {self.done_count}/{self.cfg.targets} ({100*self.done_count/self.cfg.targets:.1f}%)")
                if self.stats.successful_plans > 0:
                    print(f"   平均规划时间: {self.stats.total_planning_time/self.stats.successful_plans:.3f}s")
                print(f"   积压补车: {len(self.spawn_scheduler.pending_respawns)}")

        total_time = time.time() - start_time
        print(f"\n仿真完成!")
        print(f"   总用时: {total_time:.2f}s")
        print(f"   最终完成: {self.done_count}/{self.cfg.targets}")

        self.generate_report()

        # 生成可视化
        if self.cfg.animate_enabled and HAS_VIZ:
            self._create_visualizations()
        else:
            if not self.cfg.animate_enabled:
                print("可视化已禁用 (animate_enabled=False)")
            if not HAS_VIZ:
                print("matplotlib不可用，跳过可视化")


    def _create_visualizations(self):
        """生成可视化内容"""
        print(f"\n开始生成可视化...")
        
        # 检查是否有轨迹数据
        total_trajectory_points = sum(len(self.traj_store.get_all(aid)) for aid in self.traj_store.trajectories)
        
        if total_trajectory_points == 0:
            print("没有轨迹数据，跳过可视化")
            return
        
        print(f"轨迹数据: {len(self.traj_store.trajectories)}辆车, 共{total_trajectory_points}个轨迹点")
        
        # 创建可视化器
        visualizer = AdvancedTrajectoryVisualizer(
            grid_map=self.grid_map,
            portals=self.portals,
            trajectory_store=self.traj_store,
            figsize=(14, 10)
        )
        
        # 生成静态轨迹图
        static_path = "portal_static_trajectories.png"
        visualizer.create_static_plot(save_path=static_path)
        
        # 生成动画
        mode_suffix = "_debug" if self.cfg.debug_mode else "_normal"
        animation_path = f"portal_animation{mode_suffix}.gif"
        
        # 动画参数
        fps = 8 if self.cfg.debug_mode else 12
        max_duration = 60.0 if self.cfg.debug_mode else None  # 调试模式限制60秒
        
        title = f"Portal车辆轨迹动画 ({'调试模式' if self.cfg.debug_mode else '正常模式'})"
        
        visualizer.create_animation(
            title=title,
            save_path=animation_path,
            fps=fps,
            duration=max_duration
        )
        
        print(f"可视化生成完成:")
        print(f"  静态图: {static_path}")
        print(f"  动画: {animation_path}")
        
        # 生成轨迹统计
        self._print_trajectory_stats()

    def _print_trajectory_stats(self):
        """打印轨迹统计信息"""
        print(f"\n轨迹统计:")
        
        for aid in self.traj_store.trajectories:
            trajectory = self.traj_store.get_all(aid)
            if trajectory:
                duration = trajectory[-1].t - trajectory[0].t
                
                # 计算路径长度
                total_distance = 0.0
                for i in range(len(trajectory) - 1):
                    dx = trajectory[i+1].x - trajectory[i].x
                    dy = trajectory[i+1].y - trajectory[i].y
                    total_distance += (dx*dx + dy*dy)**0.5
                
                avg_speed = total_distance / max(duration, 1e-6)
                
                print(f"  车辆{aid}: 时长={duration:.1f}s, 路径={total_distance:.0f}m, 平均速度={avg_speed:.1f}m/s, 点数={len(trajectory)}")
        
        # 总体统计
        all_points = []
        for aid in self.traj_store.trajectories:
            all_points.extend(self.traj_store.get_all(aid))
        
        if all_points:
            min_time = min(pt.t for pt in all_points)
            max_time = max(pt.t for pt in all_points)
            print(f"  总体: 仿真时长={max_time - min_time:.1f}s, 总轨迹点={len(all_points)}")

    def generate_report(self):
        """生成详细报告"""
        print(f"\n详细仿真报告")
        print("=" * 50)
        print(f"调试配置:")
        print(f"  模式: {'调试模式' if self.cfg.debug_mode else '正常模式'}")
        print(f"  规划间隔: {self.cfg.planning_interval}s")
        print(f"  心跳间隔: {self.cfg.tick_H}s")
        print(f"  并发限制: {self.cfg.cap}")
        
        print(f"\n仿真结果:")
        print(f"  总时间: {self.T_k:.1f}s")
        print(f"  总心跳: {self.tick_idx}")
        print(f"  完成任务: {self.done_count}")
        print(f"  规划次数: {self.stats.successful_plans + self.stats.failed_plans}")
        
        print(f"\n规划统计:")
        print(f"  成功规划: {self.stats.successful_plans}")
        print(f"  失败规划: {self.stats.failed_plans}")
        if self.stats.successful_plans + self.stats.failed_plans > 0:
            success_rate = 100 * self.stats.successful_plans / (self.stats.successful_plans + self.stats.failed_plans)
            print(f"  成功率: {success_rate:.1f}%")
        print(f"  总规划时间: {self.stats.total_planning_time:.2f}s")
        if self.stats.successful_plans > 0:
            print(f"  平均规划时间: {self.stats.total_planning_time/self.stats.successful_plans:.3f}s")
        
        print("=" * 50)

    def export_for_analysis(self, filename: str = "debug_portal_results.json"):
        """导出分析数据：包含调试信息"""
        data = self.viz.export_all()
        data["config"] = self.cfg.__dict__
        data["final_stats"] = self.stats.__dict__
        data["portals"] = [p.__dict__ for p in self.portals]
        data["debug_mode"] = self.cfg.debug_mode
        data["planning_interval"] = self.cfg.planning_interval
        
        # 导出轨迹数据
        data["trajectories"] = {}
        for aid in self.traj_store.trajectories:
            trajectory = self.traj_store.get_all(aid)
            data["trajectories"][aid] = [pt.__dict__ for pt in trajectory]
        
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        
        # 额外导出JSONL轨迹
        jsonl_path = filename.replace('.json', '_trajectories.jsonl')
        self.traj_store.flush_jsonl(jsonl_path)
        
        print(f"调试数据已导出: {filename}")
        print(f"轨迹JSONL已导出: {jsonl_path}")

# =========================
# 5) 高级可视化组件（保持不变）
# =========================

class AdvancedTrajectoryVisualizer:
    """高级轨迹可视化器：生成车辆运行轨迹动画"""
    
    def __init__(self, grid_map: GridMap, portals: List[PortalSite], 
                 trajectory_store: TrajectoryStore, figsize=(12, 10)):
        self.grid_map = grid_map
        self.portals = {p.id: p for p in portals}
        self.traj_store = trajectory_store
        self.figsize = figsize
        
        # 可视化配置
        self.colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
        self.vehicle_size = 150
        self.portal_size = 200
        
    def create_animation(self, title: str = "Portal车辆轨迹动画", 
                        save_path: str = "portal_animation.gif",
                        fps: int = 10, duration: float = None) -> None:
        """创建并保存轨迹动画"""
        
        if not HAS_VIZ:
            print("matplotlib不可用，跳过动画生成")
            return
        
        # 收集所有轨迹数据
        all_trajectories = {}
        min_time = float('inf')
        max_time = float('-inf')
        
        for aid in self.traj_store.trajectories:
            trajectory = self.traj_store.get_all(aid)
            if trajectory:
                all_trajectories[aid] = trajectory
                min_time = min(min_time, trajectory[0].t)
                max_time = max(max_time, trajectory[-1].t)
        
        if not all_trajectories:
            print("没有轨迹数据，跳过动画生成")
            return
        
        # 设置时间范围
        if duration:
            max_time = min(max_time, min_time + duration)
        
        time_step = 1.0 / fps
        time_points = []
        t = min_time
        while t <= max_time:
            time_points.append(t)
            t += time_step
        
        print(f"生成动画: {len(all_trajectories)}辆车, {len(time_points)}帧, 时间范围[{min_time:.1f}, {max_time:.1f}]s")
        
        # 创建图形
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # 绘制地图背景
        self._draw_map_background(ax)
        
        # 初始化动画元素
        vehicle_scatters = {}
        trail_lines = {}
        
        for i, aid in enumerate(all_trajectories.keys()):
            color = self.colors[i % len(self.colors)]
            
            # 车辆当前位置点
            vehicle_scatters[aid] = ax.scatter([], [], s=self.vehicle_size, 
                                              c=color, marker='o', 
                                              alpha=0.8, edgecolors='black',
                                              label=f'车辆{aid}')
            
            # 轨迹线
            trail_lines[aid], = ax.plot([], [], color=color, alpha=0.6, 
                                       linewidth=2, linestyle='-')
        
        # 设置图形属性
        ax.set_xlim(-5, self.grid_map.W * self.grid_map.resolution + 5)
        ax.set_ylim(-5, self.grid_map.H * self.grid_map.resolution + 5)
        ax.set_xlabel('X (米)', fontsize=12)
        ax.set_ylabel('Y (米)', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # 添加时间显示
        time_text = ax.text(0.02, 0.98, '', transform=ax.transAxes, 
                           fontsize=12, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 添加统计信息显示
        stats_text = ax.text(0.02, 0.90, '', transform=ax.transAxes,
                           fontsize=10, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        def animate(frame_idx):
            """动画更新函数"""
            current_time = time_points[frame_idx]
            
            # 统计信息
            active_count = 0
            total_distance = 0
            
            for aid, trajectory in all_trajectories.items():
                # 获取当前时间点的位置和历史轨迹
                current_pos, trail_positions = self._get_position_and_trail(
                    trajectory, current_time
                )
                
                if current_pos:
                    # 更新车辆位置
                    vehicle_scatters[aid].set_offsets(np.array([current_pos]))
                    active_count += 1
                    
                    # 更新轨迹线
                    if len(trail_positions) > 1:
                        trail_x, trail_y = zip(*trail_positions)
                        trail_lines[aid].set_data(trail_x, trail_y)
                        
                        # 计算总距离
                        for i in range(len(trail_positions) - 1):
                            dx = trail_positions[i+1][0] - trail_positions[i][0]
                            dy = trail_positions[i+1][1] - trail_positions[i][1]
                            total_distance += (dx*dx + dy*dy)**0.5
                    else:
                        trail_lines[aid].set_data([], [])
                else:
                    # 车辆不在当前时间点，隐藏
                    vehicle_scatters[aid].set_offsets(np.empty((0, 2)))
                    trail_lines[aid].set_data([], [])
            
            # 更新显示文本
            time_text.set_text(f'时间: {current_time:.1f}s')
            stats_text.set_text(f'活跃车辆: {active_count}\n累计距离: {total_distance:.0f}m')
            
            return list(vehicle_scatters.values()) + list(trail_lines.values()) + [time_text, stats_text]
        
        # 创建动画
        anim = FuncAnimation(fig, animate, frames=len(time_points),
                           interval=int(1000/fps), blit=False, repeat=True)
        
        # 保存为gif
        print(f"正在保存动画到 {save_path}...")
        try:
            anim.save(save_path, writer='pillow', fps=fps, dpi=100)
            print(f"动画已保存: {save_path}")
        except Exception as e:
            print(f"保存动画失败: {e}")
            # 尝试显示动画
            plt.show()
        
        plt.close(fig)
    
    def _draw_map_background(self, ax):
        """绘制地图背景"""
        # 绘制障碍物
        obstacle_x, obstacle_y = [], []
        
        for gy, row in enumerate(self.grid_map.grid):
            for gx, cell in enumerate(row):
                if cell == 1:  # 障碍物
                    # 数组坐标 -> 世界坐标
                    world_x = (gx + 0.5) * self.grid_map.resolution
                    world_y = (self.grid_map.H - 1 - gy + 0.5) * self.grid_map.resolution
                    obstacle_x.append(world_x)
                    obstacle_y.append(world_y)
        
        if obstacle_x:
            ax.scatter(obstacle_x, obstacle_y, s=50, c='black', marker='s', alpha=0.7)
        
        # 绘制门户
        portal_x, portal_y, portal_labels = [], [], []
        for portal in self.portals.values():
            portal_x.append(portal.x)
            portal_y.append(portal.y)
            portal_labels.append(f'P{portal.id}')
        
        if portal_x:
            ax.scatter(portal_x, portal_y, s=self.portal_size, 
                      c='gold', marker='*', edgecolors='orange', 
                      linewidths=2, alpha=0.9, label='门户')
            
            # 添加门户标签
            for i, label in enumerate(portal_labels):
                ax.annotate(label, (portal_x[i], portal_y[i]), 
                           textcoords="offset points", xytext=(0,10), 
                           ha='center', fontsize=10, fontweight='bold')
    
    def _get_position_and_trail(self, trajectory: List[TrajPoint], current_time: float) -> Tuple:
        """获取指定时间的位置和历史轨迹"""
        if not trajectory:
            return None, []
        
        # 过滤到当前时间的轨迹点
        past_points = [pt for pt in trajectory if pt.t <= current_time]
        
        if not past_points:
            return None, []
        
        # 历史轨迹
        trail_positions = [(pt.x, pt.y) for pt in past_points]
        
        # 当前位置（最后一个过去的点，或插值）
        if past_points[-1].t == current_time:
            current_pos = (past_points[-1].x, past_points[-1].y)
        else:
            # 需要插值
            future_points = [pt for pt in trajectory if pt.t > current_time]
            if future_points:
                # 线性插值
                p1 = past_points[-1]
                p2 = future_points[0]
                
                if abs(p2.t - p1.t) > 1e-6:
                    alpha = (current_time - p1.t) / (p2.t - p1.t)
                    x = p1.x + alpha * (p2.x - p1.x)
                    y = p1.y + alpha * (p2.y - p1.y)
                    current_pos = (x, y)
                else:
                    current_pos = (p1.x, p1.y)
            else:
                current_pos = (past_points[-1].x, past_points[-1].y)
        
        return current_pos, trail_positions
    
    def create_static_plot(self, save_path: str = "portal_static_result.png"):
        """创建静态轨迹图"""
        if not HAS_VIZ:
            print("matplotlib不可用，跳过静态图生成")
            return
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # 绘制地图背景
        self._draw_map_background(ax)
        
        # 绘制所有轨迹
        for i, aid in enumerate(self.traj_store.trajectories):
            trajectory = self.traj_store.get_all(aid)
            if trajectory:
                color = self.colors[i % len(self.colors)]
                x_coords = [pt.x for pt in trajectory]
                y_coords = [pt.y for pt in trajectory]
                
                # 轨迹线
                ax.plot(x_coords, y_coords, color=color, alpha=0.7, 
                       linewidth=2, label=f'车辆{aid}')
                
                # 起点和终点
                ax.scatter(x_coords[0], y_coords[0], s=100, c=color, 
                          marker='o', edgecolors='black', alpha=0.8)
                ax.scatter(x_coords[-1], y_coords[-1], s=100, c=color, 
                          marker='s', edgecolors='black', alpha=0.8)
        
        ax.set_xlim(-5, self.grid_map.W * self.grid_map.resolution + 5)
        ax.set_ylim(-5, self.grid_map.H * self.grid_map.resolution + 5)
        ax.set_xlabel('X (米)', fontsize=12)
        ax.set_ylabel('Y (米)', fontsize=12)
        ax.set_title('Portal车辆轨迹总览', fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        print(f"静态轨迹图已保存: {save_path}")

# =========================
# 5) 演示程序与地图加载
# =========================

def create_test_map() -> str:
    """创建测试地图JSON文件"""
    test_map = {
        "map_info": {
            "name": "Portal_Test_Map",
            "width": 50,
            "height": 50,
            "resolution": 1.0
        },
        "grid": [[0 for _ in range(50)] for _ in range(50)],
        "teleport_points": [
            {"id": 0, "x": 10, "y": 10, "theta": 0.0},
            {"id": 1, "x": 40, "y": 10, "theta": 1.57},  # pi/2
            {"id": 2, "x": 40, "y": 40, "theta": 3.14},  # pi
            {"id": 3, "x": 10, "y": 40, "theta": 4.71}   # 3*pi/2
        ]
    }
    
    # 添加一些障碍物（数组坐标系）
    for x in range(20, 30):
        for y in range(20, 30):
            if x < 50 and y < 50:
                test_map["grid"][y][x] = 1
    
    # 添加通道
    for x in range(20, 30):
        test_map["grid"][25][x] = 0
    for y in range(20, 30):
        test_map["grid"][y][25] = 0
    
    filename = "portal_test_map.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(test_map, f, indent=2)
    
    print(f"测试地图已创建: {filename}")
    return filename

def load_or_create_map() -> Tuple[GridMap, List[Portal]]:
    """加载或创建地图"""
    import os
    
    # 尝试查找现有地图文件
    json_files = [f for f in os.listdir('.') if f.endswith('.json')]
    
    if json_files:
        print(f"发现 {len(json_files)} 个JSON文件:")
        for i, file in enumerate(json_files):
            print(f"  {i+1}. {file}")
        
        while True:
            try:
                choice = input(f"选择地图文件 (1-{len(json_files)}) 或回车创建测试地图: ").strip()
                if choice == "":
                    break
                
                choice_idx = int(choice) - 1
                if 0 <= choice_idx < len(json_files):
                    selected_file = json_files[choice_idx]
                    print(f"加载地图: {selected_file}")
                    return load_map_from_json(selected_file)
                else:
                    print(f"请输入 1-{len(json_files)} 之间的数字")
            except ValueError:
                print("请输入有效的数字")
            except Exception as e:
                print(f"地图加载失败: {e}")
                break
    
    # 创建测试地图
    test_map_file = create_test_map()
    return load_map_from_json(test_map_file)

def create_test_scenario() -> Tuple[Config, GridMap, List[Portal]]:
    """创建测试场景：支持调试模式和生产模式切换"""
    
    # 调试模式配置（当前激活）
    cfg = Config(
        debug_mode=True,
        planning_interval=3.0,        # 3秒规划间隔
        tick_H=0.3,                   # 0.3秒心跳
        initial_spawn_count=3,        # 减少车辆便于观察
        cap=4,                        # 降低并发
        targets=8,                    # 减少目标便于调试
        use_qp_optimization=False,    # 关闭QP减少复杂度
        log_enabled=True
    )
    
    print(f"当前使用: 调试模式")
    print(f"  规划间隔: {cfg.planning_interval}s")
    print(f"  心跳间隔: {cfg.tick_H}s") 
    print(f"  初始车辆: {cfg.initial_spawn_count}")
    print(f"  切换到生产模式请修改 create_test_scenario() 函数")
    
    # 生产模式配置（注释状态）
    # cfg = Config(
    #     debug_mode=False,
    #     planning_interval=1.0,      # 1秒规划间隔
    #     tick_H=0.5,                 # 0.5秒心跳  
    #     initial_spawn_count=4,      # 正常车辆数
    #     cap=5,                      # 正常并发
    #     targets=15,                 # 正常目标
    #     use_qp_optimization=HAS_CVXPY,  # 启用QP优化
    #     log_enabled=True
    # )
    
    # 加载或创建地图
    grid_map, portals = load_or_create_map()
    
    return cfg, grid_map, portals

def main():
    """主程序"""
    print("高级Portal MAPF系统")
    print("集成理论正确ECBS + 精确运动学 + 严格冲突检测")
    print("=" * 60)
    
    # 检查依赖
    print("依赖检查:")
    print(f"  PureECBS: {'可用' if HAS_PUREECBS else '不可用'}")
    print(f"  可视化: {'可用' if HAS_VIZ else '不可用'}")
    print(f"  QP优化: {'可用' if HAS_CVXPY else '不可用'}")
    
    try:
        # 创建测试场景（包含正确的地图加载）
        cfg, grid_map, portals = create_test_scenario()
        
        print(f"\n地图信息:")
        print(f"  尺寸: {grid_map.W}x{grid_map.H}")
        print(f"  分辨率: {grid_map.resolution}")
        print(f"  门户数量: {len(portals)}")
        
        # 创建并运行仿真
        sim = AdvancedPortalSim(cfg, grid_map, portals)
        sim.run()
        
        # 导出结果
        sim.export_for_analysis()
        
        print("\n高级Portal系统演示完成!")
        
    except Exception as e:
        print(f"系统运行异常: {e}")
        import traceback
        traceback.print_exc()
        
        # 即使出错也提供基本功能
        print("\n回退到基本测试...")
        cfg = Config(use_dummy_solver=True)
        
        # 手动创建简单场景
        grid_map = GridMap([[0]*20 for _ in range(20)])
        portals = [Portal(i, 5+i*5, 5+i*5, 0.0) for i in range(4)]
        
        sim = AdvancedPortalSim(cfg, grid_map, portals)
        sim.run(max_time=50.0)  # 短时间测试

if __name__ == "__main__":
    main()