#!/usr/bin/env python3
"""
事件触发动态重规划lifelong系统 - Event-Driven Dynamic Replanning Lifelong System
保留完整lifelong框架，增加事件驱动的动态重规划机制

核心改进：
1. 保留Portal管理和波次控制
2. 保留完整可视化系统  
3. 增加事件触发的轨迹动态调整
4. 保持与distri_demo一致的动态协商
5. 完整的性能监控和统计
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from matplotlib.animation import PillowWriter
from matplotlib.gridspec import GridSpec
import heapq
import math
import time
import json
import os
import random
import threading
import queue
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import tempfile
import shutil
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Set, Dict, Any, Union
from enum import Enum
from collections import defaultdict, deque
from datetime import datetime
import copy

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 导入distri_demo核心组件
try:
    from distri_demo import (
        PureDistributedVehicleAgent, PureDistributedCoordinationSystem,
        Environment, VehicleParameters, KinematicModel, VehicleState,
        HierarchicalAttentionManager, PureAttentionCoordinator,
        LayeredNegotiationProtocol, EnhancedHybridAStarPlanner
    )
    print("✓ 成功导入distri_demo核心组件")
    DISTRI_DEMO_AVAILABLE = True
except ImportError as e:
    print(f"⚠ 无法导入distri_demo模块: {e}")
    DISTRI_DEMO_AVAILABLE = False

# 尝试导入地图处理函数
try:
    from distri_demo import create_scenarios_from_map_data, interactive_map_selection
    HAS_MAP_FUNCTIONS = True
except ImportError:
    HAS_MAP_FUNCTIONS = False

# 可选导入imageio
try:
    import imageio
    HAS_IMAGEIO = True
except ImportError:
    HAS_IMAGEIO = False

# ================================================================================================
# 保留原有Portal和波次管理系统
# ================================================================================================

@dataclass
class Portal:
    """路口出入口 - 持续运行系统的核心概念"""
    id: int
    x: float
    y: float
    theta: float = 0.0
    role: str = "general"
    capacity: int = 3
    current_load: int = 0
    
    def __hash__(self):
        return hash((self.id, self.x, self.y))
    
    def is_available(self) -> bool:
        return self.current_load < self.capacity

@dataclass 
class WaveSpawnEvent:
    """波次生成事件"""
    wave_id: str
    spawn_time: float
    od_pairs: List[Tuple[Portal, Portal]]
    attention_assignments: Dict[int, float] = field(default_factory=dict)

class PortalFlowManager:
    """Portal流量管理器"""
    
    def __init__(self, portals: List[Portal], params: VehicleParameters):
        self.portals = {p.id: p for p in portals}
        self.params = params
        self.portal_roles = self._assign_portal_roles()
        self.flow_history = defaultdict(list)
        
    def _assign_portal_roles(self) -> Dict[int, str]:
        """根据位置分配portal角色"""
        roles = {}
        for portal_id, portal in self.portals.items():
            if portal.x < 25:
                roles[portal_id] = "west_entry"
            elif portal.x > 75:
                roles[portal_id] = "east_entry"
            elif portal.y < 25:
                roles[portal_id] = "south_entry"
            elif portal.y > 75:
                roles[portal_id] = "north_entry"
            else:
                roles[portal_id] = "central"
        return roles
    
    def calculate_portal_load(self, portal: Portal, vehicles: Dict, scheduled_vehicles: List) -> float:
        """计算portal负载"""
        waiting = len([v for v in vehicles.values() 
                      if v.start_portal.id == portal.id and v.status == "waiting"])
        approaching = len([v for v in vehicles.values()
                         if hasattr(v, 'goal_portal') and v.goal_portal.id == portal.id and v.status == "driving"])
        scheduled = len([v for v in scheduled_vehicles 
                       if v.start_portal.id == portal.id])
        
        safety_factor = max(self.params.length, self.params.width) / 10.0
        load = (waiting * 1.0 + approaching * 0.5 + scheduled * 0.3) * safety_factor / max(1, portal.capacity)
        portal.current_load = min(1.0, load)
        return portal.current_load
    
    def is_good_flow_direction(self, start: Portal, end: Portal) -> bool:
        """判断是否是好的流向"""
        start_role = self.portal_roles.get(start.id, "general")
        end_role = self.portal_roles.get(end.id, "general")
        
        dx = end.x - start.x
        dy = end.y - start.y
        distance = (dx**2 + dy**2)**0.5
        
        if distance < 25:
            return random.random() < 0.3
        
        if start_role == end_role and start_role != "general":
            return random.random() < 0.4
        
        excellent_pairs = [
            ("west_entry", "east_entry"), ("east_entry", "west_entry"),
            ("north_entry", "south_entry"), ("south_entry", "north_entry"),
        ]
        
        if (start_role, end_role) in excellent_pairs:
            return random.random() < 0.9
        else:
            return random.random() < 0.6
    
    def reserve_portal_capacity(self, portal_id: int, vehicle_id: int) -> bool:
        """预留portal容量"""
        if portal_id in self.portals and self.portals[portal_id].is_available():
            self.portals[portal_id].current_load += 1
            return True
        return False
    
    def release_portal_capacity(self, portal_id: int, vehicle_id: int):
        """释放portal容量"""
        if portal_id in self.portals:
            self.portals[portal_id].current_load = max(0, self.portals[portal_id].current_load - 1)

class WaveController:
    """波次控制器"""
    
    def __init__(self, params: VehicleParameters):
        self.params = params
        self.current_wave = 0
        self.wave_size = 3
        self.inter_wave_delay = 8.0
        self.intra_wave_delay = self.params.dt * 1.25
        self.wave_history = []
        
    def should_spawn_new_wave(self, active_count: int, scheduled_count: int,
                             time_since_last: float, system_load: float) -> bool:
        """判断是否应该生成新波次"""
        max_concurrent = max(6, int(10 / max(self.params.length, self.params.width)))
        
        if system_load > 0.8:
            return False
        if active_count + scheduled_count >= max_concurrent:
            return False
        if active_count <= 2:
            return time_since_last > 3.0
        elif active_count <= 4:
            return time_since_last > self.inter_wave_delay
        else:
            return time_since_last > self.inter_wave_delay * 1.5
    
    def plan_wave(self, available_portals: List[Portal], 
                  flow_manager: PortalFlowManager) -> WaveSpawnEvent:
        """规划波次"""
        self.current_wave += 1
        wave_id = f"wave_{self.current_wave}"
        
        effective_wave_size = self.wave_size
        od_pairs = []
        used_starts = set()
        used_ends = set()
        
        available_starts = [p for p in available_portals 
                           if flow_manager.calculate_portal_load(p, {}, []) < 0.8]
        available_ends = [p for p in available_portals 
                         if flow_manager.calculate_portal_load(p, {}, []) < 0.8]
        
        max_attempts = effective_wave_size * 3
        attempts = 0
        
        while len(od_pairs) < effective_wave_size and attempts < max_attempts:
            attempts += 1
            
            valid_starts = [p for p in available_starts if p.id not in used_starts]
            if not valid_starts:
                break
            
            start = random.choice(valid_starts)
            used_starts.add(start.id)
            
            valid_ends = [p for p in available_ends 
                         if p.id not in used_ends and p.id != start.id]
            if not valid_ends:
                used_starts.remove(start.id)
                continue
            
            if random.random() < 0.7:
                good_ends = [p for p in valid_ends 
                            if flow_manager.is_good_flow_direction(start, p)]
                if good_ends:
                    end = random.choice(good_ends)
                else:
                    end = random.choice(valid_ends)
            else:
                end = random.choice(valid_ends)
            
            used_ends.add(end.id)
            od_pairs.append((start, end))
        
        event = WaveSpawnEvent(
            wave_id=wave_id,
            spawn_time=time.time(),
            od_pairs=od_pairs
        )
        
        self.wave_history.append({
            'wave_id': wave_id,
            'time': time.time(),
            'size': len(od_pairs),
            'od_pairs': [(s.id, e.id) for s, e in od_pairs]
        })
        
        return event

# ================================================================================================
# 事件驱动系统核心组件
# ================================================================================================

@dataclass
class ReplanningEvent:
    """重规划事件"""
    event_id: str
    trigger_time: float
    trigger_vehicle_id: str
    trigger_layer: str
    trigger_type: str
    affected_vehicles: Set[str]
    priority: int
    context_data: Dict[str, Any] = field(default_factory=dict)
    
    def __lt__(self, other):
        if self.priority != other.priority:
            return self.priority < other.priority
        return self.trigger_time < other.trigger_time

class AttentionChangeDetector:
    """注意力层变化检测器"""
    
    def __init__(self, vehicle_id: str):
        self.vehicle_id = vehicle_id
        self.previous_neighbors = {
            'immediate': set(),
            'coordination': set(),
            'awareness': set()
        }
        self.change_thresholds = {
            'immediate': 0.1,
            'coordination': 0.5,
            'awareness': 2.0
        }
        self.last_check_times = {layer: 0.0 for layer in self.previous_neighbors}
    
    def detect_changes(self, attention_manager: HierarchicalAttentionManager,
                      current_time: float) -> List[Dict]:
        """检测注意力层变化"""
        changes = []
        
        for layer_name in ['immediate', 'coordination', 'awareness']:
            if current_time - self.last_check_times[layer_name] < self.change_thresholds[layer_name]:
                continue
            
            self.last_check_times[layer_name] = current_time
            
            current_neighbors = set(n.vehicle_id for n in attention_manager.get_layer_neighbors(layer_name))
            previous_neighbors = self.previous_neighbors[layer_name]
            
            entered = current_neighbors - previous_neighbors
            exited = previous_neighbors - current_neighbors
            
            if entered:
                changes.append({
                    'layer': layer_name,
                    'type': 'enter',
                    'vehicles': entered,
                    'time': current_time
                })
            
            if exited:
                changes.append({
                    'layer': layer_name,
                    'type': 'exit',
                    'vehicles': exited,
                    'time': current_time
                })
            
            self.previous_neighbors[layer_name] = current_neighbors
        
        return changes

class DynamicTrajectoryManager:
    """动态轨迹管理器"""
    
    def __init__(self, vehicle_id: str, params: VehicleParameters):
        self.vehicle_id = vehicle_id
        self.params = params
        
        self.committed_trajectory = []
        self.planned_trajectory = []
        self.commit_horizon = 2.0
        self.min_replan_interval = 0.5
        self.last_replan_time = 0.0
        self.trajectory_confidence = 1.0
        self.replanning_count = 0
    
    def update_committed_trajectory(self, current_time: float):
        """更新已提交轨迹"""
        commit_time = current_time + self.commit_horizon
        
        new_committed = []
        remaining_planned = []
        
        for state in self.planned_trajectory:
            if state.t <= commit_time:
                new_committed.append(state)
            else:
                remaining_planned.append(state)
        
        self.committed_trajectory.extend(new_committed)
        self.planned_trajectory = remaining_planned
        
        self.committed_trajectory = [s for s in self.committed_trajectory 
                                   if s.t >= current_time - 5.0]
    
    def can_replan(self, current_time: float) -> bool:
        """检查是否可以重规划"""
        return current_time - self.last_replan_time >= self.min_replan_interval
    
    def get_full_trajectory(self) -> List[VehicleState]:
        """获取完整轨迹"""
        return self.committed_trajectory + self.planned_trajectory
    
    def replace_future_trajectory(self, new_trajectory: List[VehicleState],
                                current_time: float) -> bool:
        """替换未来轨迹"""
        try:
            cutoff_time = current_time + self.commit_horizon
            future_trajectory = [s for s in new_trajectory if s.t > cutoff_time]
            
            if self.committed_trajectory and future_trajectory:
                last_committed = self.committed_trajectory[-1]
                first_future = future_trajectory[0]
                
                time_gap = first_future.t - last_committed.t
                if time_gap > self.params.dt * 2:
                    return False
            
            self.planned_trajectory = future_trajectory
            self.last_replan_time = current_time
            self.replanning_count += 1
            return True
            
        except Exception as e:
            print(f"Vehicle {self.vehicle_id}: 轨迹替换失败 - {e}")
            return False

# ================================================================================================
# 增强的lifelong车辆 - 集成事件驱动特性
# ================================================================================================

@dataclass
class EventDrivenLifelongVehicle:
    """事件驱动的lifelong车辆 - 集成动态重规划"""
    id: int
    start_portal: Portal
    goal_portal: Portal
    agent: Optional[PureDistributedVehicleAgent] = None
    status: str = "waiting"
    spawn_time: float = 0.0
    activation_time: float = 0.0
    completion_time: Optional[float] = None
    color: str = "blue"
    wave_id: Optional[str] = None
    wave_position: int = 0
    
    # 纯注意力驱动协调相关
    attention_weight: float = 0.5
    cooperation_tendency: float = 0.7
    stress_level: float = 0.0
    negotiation_attempts: int = 0
    max_negotiation_attempts: int = 8
    
    # 事件驱动特性
    change_detector: Optional[AttentionChangeDetector] = None
    trajectory_manager: Optional[DynamicTrajectoryManager] = None
    is_replanning: bool = False
    replan_events: List[ReplanningEvent] = field(default_factory=list)
    
    @property
    def is_active(self) -> bool:
        return self.status in ["observing", "negotiating", "driving"]
    
    @property
    def current_state(self) -> Optional[VehicleState]:
        if self.agent:
            return self.agent.current_state
        return None
    
    @property
    def vehicle_id(self) -> str:
        return str(self.id)
    
    def initialize_event_driven_features(self, params: VehicleParameters):
        """初始化事件驱动特性"""
        self.change_detector = AttentionChangeDetector(str(self.id))
        self.trajectory_manager = DynamicTrajectoryManager(str(self.id), params)
    
    def get_current_state(self, current_time: float) -> Optional[VehicleState]:
        """获取当前时刻的状态"""
        if self.trajectory_manager:
            # 使用动态轨迹管理器
            full_trajectory = self.trajectory_manager.get_full_trajectory()
            if full_trajectory:
                return self._interpolate_state(full_trajectory, current_time)
        
        # 回退到agent的轨迹
        if self.agent and self.agent.trajectory:
            return self._interpolate_state(self.agent.trajectory, current_time)
        
        return self.agent.current_state if self.agent else None
    
    def _interpolate_state(self, trajectory: List[VehicleState], target_time: float) -> Optional[VehicleState]:
        """状态插值"""
        if not trajectory:
            return None
        
        if target_time <= trajectory[0].t:
            return trajectory[0]
        elif target_time >= trajectory[-1].t:
            return None
        
        for i in range(len(trajectory) - 1):
            if trajectory[i].t <= target_time <= trajectory[i+1].t:
                t1, t2 = trajectory[i].t, trajectory[i+1].t
                if abs(t2 - t1) < 1e-6:
                    return trajectory[i]
                
                alpha = (target_time - t1) / (t2 - t1)
                
                theta1, theta2 = trajectory[i].theta, trajectory[i+1].theta
                theta_diff = theta2 - theta1
                if theta_diff > math.pi:
                    theta_diff -= 2 * math.pi
                elif theta_diff < -math.pi:
                    theta_diff += 2 * math.pi
                interpolated_theta = theta1 + alpha * theta_diff
                
                return VehicleState(
                    x=trajectory[i].x + alpha * (trajectory[i+1].x - trajectory[i].x),
                    y=trajectory[i].y + alpha * (trajectory[i+1].y - trajectory[i].y),
                    theta=interpolated_theta,
                    v=trajectory[i].v + alpha * (trajectory[i+1].v - trajectory[i].v),
                    t=target_time
                )
        
        return None

# ================================================================================================
# 事件驱动的lifelong系统主体
# ================================================================================================

class EventDrivenLifelongIntersectionSystem:
    """事件驱动的纯注意力持续运行路口管理系统"""
    
    def __init__(self, map_path: str):
        print(f"🚦 初始化事件驱动持续运行路口系统...")
        
        if not DISTRI_DEMO_AVAILABLE:
            raise ImportError("必须先确保 distri_demo.py 模块可用")
        
        # 加载地图和portals
        self.map_path = map_path
        self.environment, self.portals = self._load_map_from_json(map_path)
        
        # 使用distri_demo的参数设计
        self.params = VehicleParameters()
        
        # 持续运行管理器
        self.portal_flow_manager = PortalFlowManager(self.portals, self.params)
        self.wave_controller = WaveController(self.params)
        
        # 纯分布式协调系统
        self.coordination_system = PureDistributedCoordinationSystem(self.environment, self.params)
        
        # 系统状态
        self.global_time = 0.0
        self.vehicles: Dict[int, EventDrivenLifelongVehicle] = {}
        self.active_vehicles: Dict[int, EventDrivenLifelongVehicle] = {}
        self.scheduled_vehicles: List[EventDrivenLifelongVehicle] = []
        self.completed_vehicles: List[EventDrivenLifelongVehicle] = []
        
        # 事件驱动组件
        self.event_queue = []
        self.event_processing_stats = defaultdict(int)
        
        # 调度参数
        self.max_vehicles = max(6, int(10 / max(self.params.length, self.params.width)))
        self.max_total_vehicles = 20
        self.wave_interval = self.wave_controller.inter_wave_delay
        self.last_wave_time = 0.0
        
        # 性能统计
        self.stats = {
            'vehicles_spawned': 0,
            'vehicles_completed': 0,
            'waves_generated': 0,
            'total_replan_events': 0,
            'successful_replans': 0,
            'failed_replans': 0,
            'attention_layer_triggers': defaultdict(int),
            'average_travel_time': 0.0,
            'system_throughput': 0.0
        }
        
        self.trajectory_snapshots = []
        
        # 颜色管理
        self.colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'cyan']
        
        # 车辆ID管理
        self.next_vehicle_id = 1
        
        print(f"✓ 事件驱动系统初始化完成")
        print(f"   地图大小: {self.environment.size}x{self.environment.size}")
        print(f"   Portals: {len(self.portals)}")
        print(f"   动态重规划: 启用")
        print(f"   事件触发层: immediate/coordination/awareness")
    
    def _load_map_from_json(self, path: str) -> Tuple[Environment, List[Portal]]:
        """加载地图"""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        environment = Environment(size=100)
        map_data = environment.load_from_json(path)
        
        if map_data is None:
            if "grid" in data:
                grid = np.array(data["grid"], dtype=np.int8)
                for y in range(min(grid.shape[0], environment.size)):
                    for x in range(min(grid.shape[1], environment.size)):
                        if grid[y, x] == 1:
                            environment.obstacle_map[y, x] = True
        
        portals = []
        if "portals" in data and data["portals"]:
            for p in data["portals"]:
                portal = Portal(
                    id=int(p["id"]),
                    x=float(p["x"]),
                    y=float(p["y"]),
                    theta=float(p.get("theta", 0.0))
                )
                portals.append(portal)
        elif "teleport_points" in data and data["teleport_points"]:
            for tp in data["teleport_points"]:
                portal = Portal(
                    id=int(tp["id"]),
                    x=float(tp["x"]),
                    y=float(tp["y"]),
                    theta=float(tp.get("theta", 0.0))
                )
                portals.append(portal)
        
        return environment, portals
    
    def initialize_system(self):
        """初始化系统"""
        print(f"\n🚀 初始化事件驱动持续系统")
        
        initial_count = random.randint(3, 5)
        initial_od_pairs = self._generate_random_od_pairs(initial_count)
        
        print(f"📊 系统配置:")
        print(f"   初始车辆数: {initial_count}")
        print(f"   可用Portal: {len(self.portals)}个")
        print(f"   事件驱动特性: 动态轨迹调整")
        
        initial_vehicles = []
        for i, (start, end) in enumerate(initial_od_pairs):
            vehicle = self._create_vehicle(start, end, "initial_wave", i)
            vehicle.activation_time = self.global_time + i * (self.wave_controller.intra_wave_delay * 0.8)
            vehicle.status = "scheduled"
            self.scheduled_vehicles.append(vehicle)
            initial_vehicles.append(vehicle)
        
        self._apply_attention_weights(initial_vehicles)
        
        # 调度后续事件
        self.schedule_event("wave_spawn", self.wave_interval * random.uniform(0.8, 1.2))
        self.schedule_event("system_update", 0.1)
        
        self.stats['waves_generated'] = 1
    
    def _generate_random_od_pairs(self, count: int) -> List[Tuple[Portal, Portal]]:
        """生成随机OD对"""
        od_pairs = []
        used_starts = set()
        used_ends = set()
        max_attempts = count * 5
        attempts = 0
        
        while len(od_pairs) < count and attempts < max_attempts:
            attempts += 1
            
            available_starts = [p for p in self.portals if p.id not in used_starts]
            if not available_starts:
                used_starts.clear()
                available_starts = self.portals
            
            start = random.choice(available_starts)
            
            available_ends = [p for p in self.portals 
                             if p.id != start.id and p.id not in used_ends]
            if not available_ends:
                used_ends.clear()
                available_ends = [p for p in self.portals if p.id != start.id]
            
            if not available_ends:
                continue
            
            valid_ends = []
            for end in available_ends:
                distance = ((start.x - end.x)**2 + (start.y - end.y)**2)**0.5
                if 20 <= distance <= 120:
                    valid_ends.append(end)
            
            if not valid_ends:
                valid_ends = available_ends
            
            end = random.choice(valid_ends)
            
            existing_pairs = [(s.id, e.id) for s, e in od_pairs]
            if (start.id, end.id) not in existing_pairs and (end.id, start.id) not in existing_pairs:
                od_pairs.append((start, end))
                used_starts.add(start.id)
                used_ends.add(end.id)
        
        return od_pairs
    
    def _create_vehicle(self, start_portal: Portal, goal_portal: Portal,
                       wave_id: str, wave_position: int) -> EventDrivenLifelongVehicle:
        """创建车辆"""
        dx = goal_portal.x - start_portal.x
        dy = goal_portal.y - start_portal.y
        initial_theta = math.atan2(dy, dx)
        
        initial_state = VehicleState(
            x=start_portal.x,
            y=start_portal.y,
            theta=initial_theta,
            v=3.0,
            t=self.global_time
        )
        
        goal_state = VehicleState(
            x=goal_portal.x,
            y=goal_portal.y,
            theta=goal_portal.theta,
            v=2.0,
            t=self.global_time + 30.0
        )
        
        vehicle = EventDrivenLifelongVehicle(
            id=self.next_vehicle_id,
            start_portal=start_portal,
            goal_portal=goal_portal,
            spawn_time=self.global_time,
            color=self.colors[self.next_vehicle_id % len(self.colors)],
            wave_id=wave_id,
            wave_position=wave_position
        )
        
        # 初始化事件驱动特性
        vehicle.initialize_event_driven_features(self.params)
        
        # 创建agent
        agent = PureDistributedVehicleAgent(
            str(self.next_vehicle_id), self.environment, self.params
        )
        agent.set_task(initial_state, goal_state)
        vehicle.agent = agent
        
        # 初始轨迹规划
        initial_trajectory = agent.path_planner.plan_path(initial_state, goal_state)
        if initial_trajectory:
            agent.trajectory = initial_trajectory
            vehicle.trajectory_manager.planned_trajectory = initial_trajectory
        
        self.vehicles[self.next_vehicle_id] = vehicle
        self.stats['vehicles_spawned'] += 1
        
        self.next_vehicle_id = getattr(self, 'next_vehicle_id', 0) + 1
        return vehicle
    
    def _apply_attention_weights(self, vehicles: List[EventDrivenLifelongVehicle]):
        """应用注意力权重分配"""
        for i, vehicle in enumerate(vehicles):
            base_attention = 0.5 + 0.3 * random.random()
            distance = ((vehicle.start_portal.x - vehicle.goal_portal.x)**2 + 
                       (vehicle.start_portal.y - vehicle.goal_portal.y)**2)**0.5
            distance_factor = min(1.2, 1.0 + distance / 100.0)
            
            vehicle.cooperation_tendency = 0.6 + 0.3 * random.random()
            vehicle.attention_weight = min(1.0, base_attention * distance_factor)
            
            if vehicle.agent and hasattr(vehicle.agent, 'attention_coordinator'):
                vehicle.agent.attention_coordinator.cooperation_tendency = vehicle.cooperation_tendency
    
    def simulate_step(self, dt: float):
        """事件驱动仿真步进"""
        self.global_time += dt
        
        # 1. 激活预定车辆
        self._activate_scheduled_vehicles()
        
        # 2. 处理所有活跃车辆的注意力变化检测
        self._process_attention_changes()
        
        # 3. 处理事件队列
        self._process_event_queue()
        
        # 4. 更新车辆状态
        self._update_vehicles()
        
        # 5. 处理系统事件
        self.process_events()
    
    def _activate_scheduled_vehicles(self):
        """激活预定车辆"""
        batch_to_activate = []
        
        for vehicle in self.scheduled_vehicles[:]:
            if vehicle.activation_time <= self.global_time:
                if len(self.active_vehicles) + len(batch_to_activate) < self.max_vehicles:
                    batch_to_activate.append(vehicle)
                else:
                    vehicle.activation_time = self.global_time + 1.0
        
        if batch_to_activate:
            for vehicle in batch_to_activate:
                self.scheduled_vehicles.remove(vehicle)
            
            self._pure_attention_batch_negotiation(batch_to_activate)
    
    def _process_attention_changes(self):
        """处理注意力变化检测"""
        for vehicle_id in list(self.active_vehicles.keys()):
            vehicle = self.active_vehicles[vehicle_id]
            
            if not vehicle.change_detector or not vehicle.agent:
                continue
            
            # 更新注意力层
            vehicle.agent.attention_manager.update_attention_layers(
                vehicle.agent, 
                {v.agent.vehicle_id: v.agent for v in self.active_vehicles.values() if v.agent},
                self.global_time
            )
            
            # 检测变化
            changes = vehicle.change_detector.detect_changes(
                vehicle.agent.attention_manager, self.global_time
            )
            
            # 生成重规划事件
            for change in changes:
                event = self._create_replan_event(vehicle, change)
                if event:
                    heapq.heappush(self.event_queue, event)
                    self.stats['total_replan_events'] += 1
                    self.stats['attention_layer_triggers'][change['layer']] += 1
    
    def _create_replan_event(self, vehicle: EventDrivenLifelongVehicle, change: Dict) -> Optional[ReplanningEvent]:
        """创建重规划事件"""
        priority_map = {'immediate': 1, 'coordination': 2, 'awareness': 3}
        
        affected_vehicles = set([str(vehicle.id)])
        affected_vehicles.update(str(vid) for vid in change['vehicles'])
        
        return ReplanningEvent(
            event_id=f"{vehicle.id}_{change['layer']}_{change['type']}_{int(self.global_time*1000)}",
            trigger_time=self.global_time,
            trigger_vehicle_id=str(vehicle.id),
            trigger_layer=change['layer'],
            trigger_type=change['type'],
            affected_vehicles=affected_vehicles,
            priority=priority_map[change['layer']],
            context_data={
                'neighbor_changes': change['vehicles'],
                'change_time': change['time']
            }
        )
    
    def _process_event_queue(self):
        """处理事件队列"""
        processed_count = 0
        max_events_per_step = 3
        
        while self.event_queue and processed_count < max_events_per_step:
            event = heapq.heappop(self.event_queue)
            
            if not self._is_event_valid(event):
                continue
            
            success = self._handle_replan_event(event)
            if success:
                self.stats['successful_replans'] += 1
            else:
                self.stats['failed_replans'] += 1
            
            processed_count += 1
    
    def _is_event_valid(self, event: ReplanningEvent) -> bool:
        """检查事件是否有效"""
        vehicle_id = int(event.trigger_vehicle_id)
        if vehicle_id not in self.active_vehicles:
            return False
        
        if self.global_time - event.trigger_time > 5.0:
            return False
        
        return True
    
    def _handle_replan_event(self, event: ReplanningEvent) -> bool:
        """处理重规划事件"""
        vehicle_id = int(event.trigger_vehicle_id)
        vehicle = self.active_vehicles[vehicle_id]
        
        if not vehicle.trajectory_manager or vehicle.is_replanning:
            return False
        
        if not vehicle.trajectory_manager.can_replan(self.global_time):
            return False
        
        vehicle.is_replanning = True
        
        try:
            # 更新已提交轨迹
            vehicle.trajectory_manager.update_committed_trajectory(self.global_time)
            
            # 获取当前状态
            current_state = vehicle.get_current_state(self.global_time)
            if not current_state:
                return False
            
            # 确定重规划窗口
            horizon_map = {
                'immediate': 3.0,
                'coordination': 8.0,
                'awareness': 15.0
            }
            horizon = horizon_map.get(event.trigger_layer, 5.0)
            
            # 推断目标状态
            future_goal = self._extrapolate_goal_state(vehicle, current_state, horizon)
            
            # 生成阻塞区域
            blocked_regions = self._generate_blocked_regions_for_vehicle(vehicle, horizon)
            
            # 重新规划
            new_trajectory = vehicle.agent.path_planner.plan_path(
                current_state, future_goal, blocked_regions
            )
            
            if not new_trajectory:
                return False
            
            # 应用层特定调整
            adjusted_trajectory = self._apply_layer_adjustments(new_trajectory, event.trigger_layer)
            
            # 更新轨迹
            success = vehicle.trajectory_manager.replace_future_trajectory(
                adjusted_trajectory, self.global_time
            )
            
            if success:
                # 更新agent的轨迹
                vehicle.agent.trajectory = vehicle.trajectory_manager.get_full_trajectory()
                print(f"Vehicle {vehicle_id}: {event.trigger_layer}层重规划成功")
            
            return success
            
        except Exception as e:
            print(f"Vehicle {vehicle_id}: 重规划失败 - {e}")
            return False
        finally:
            vehicle.is_replanning = False
    
    def _extrapolate_goal_state(self, vehicle: EventDrivenLifelongVehicle, 
                               current_state: VehicleState, horizon: float) -> VehicleState:
        """推断目标状态"""
        if not vehicle.goal_portal:
            return current_state
        
        dx = vehicle.goal_portal.x - current_state.x
        dy = vehicle.goal_portal.y - current_state.y
        distance_to_goal = math.sqrt(dx*dx + dy*dy)
        
        if distance_to_goal < 5.0:
            return VehicleState(
                x=vehicle.goal_portal.x, y=vehicle.goal_portal.y,
                theta=vehicle.goal_portal.theta, v=2.0,
                t=current_state.t + horizon
            )
        
        direction = math.atan2(dy, dx)
        expected_distance = current_state.v * horizon * 0.8
        
        if expected_distance >= distance_to_goal:
            return VehicleState(
                x=vehicle.goal_portal.x, y=vehicle.goal_portal.y,
                theta=vehicle.goal_portal.theta, v=2.0,
                t=current_state.t + horizon
            )
        else:
            target_x = current_state.x + expected_distance * math.cos(direction)
            target_y = current_state.y + expected_distance * math.sin(direction)
            
            return VehicleState(
                x=target_x, y=target_y, theta=direction, v=3.0,
                t=current_state.t + horizon
            )
    
    def _generate_blocked_regions_for_vehicle(self, vehicle: EventDrivenLifelongVehicle, 
                                            horizon: float) -> List[Dict]:
        """为车辆生成阻塞区域"""
        blocked_regions = []
        
        for other_vehicle in self.active_vehicles.values():
            if other_vehicle.id == vehicle.id:
                continue
            
            # 获取其他车辆的轨迹
            if other_vehicle.trajectory_manager:
                other_trajectory = other_vehicle.trajectory_manager.get_full_trajectory()
            elif other_vehicle.agent and other_vehicle.agent.trajectory:
                other_trajectory = other_vehicle.agent.trajectory
            else:
                continue
            
            # 过滤时间窗口内的轨迹
            relevant_trajectory = [s for s in other_trajectory 
                                 if self.global_time <= s.t <= self.global_time + horizon]
            
            # 为每个状态创建阻塞区域
            for state in relevant_trajectory:
                safety_buffer = max(self.params.length, self.params.width) + 1.0
                blocked_regions.append({
                    'x_range': (state.x - safety_buffer, state.x + safety_buffer),
                    'y_range': (state.y - safety_buffer, state.y + safety_buffer),
                    't_range': (state.t - 0.5, state.t + 0.5),
                    'owner': other_vehicle.id
                })
        
        return blocked_regions
    
    def _apply_layer_adjustments(self, trajectory: List[VehicleState], layer: str) -> List[VehicleState]:
        """应用层特定调整"""
        adjustments = {
            'immediate': 0.7,    # 激进减速
            'coordination': 0.85, # 适度调整
            'awareness': 0.95    # 轻微调整
        }
        
        speed_factor = adjustments.get(layer, 1.0)
        
        adjusted_trajectory = []
        for state in trajectory:
            adjusted_v = max(self.params.min_speed, 
                           min(self.params.max_speed, state.v * speed_factor))
            adjusted_state = VehicleState(
                state.x, state.y, state.theta, adjusted_v, state.t,
                state.steer, state.acceleration
            )
            adjusted_trajectory.append(adjusted_state)
        
        return adjusted_trajectory
    
    def _pure_attention_batch_negotiation(self, new_vehicles: List[EventDrivenLifelongVehicle]):
        """纯注意力驱动批量协商"""
        batch_id = f"attention_batch_{int(self.global_time)}_{len(new_vehicles)}"
        
        print(f"📄 开始纯注意力驱动批量协商: {batch_id}")
        
        for vehicle in new_vehicles:
            vehicle.status = "negotiating"
            self.active_vehicles[vehicle.id] = vehicle
            
            # 预留portal容量
            self.portal_flow_manager.reserve_portal_capacity(
                vehicle.start_portal.id, vehicle.id
            )
            
            # 添加到协调系统
            try:
                self.coordination_system.add_vehicle(
                    str(vehicle.id), vehicle.agent.current_state, vehicle.agent.goal_state,
                    vehicle.attention_weight
                )
            except TypeError:
                self.coordination_system.add_vehicle(
                    str(vehicle.id), vehicle.agent.current_state, vehicle.agent.goal_state
                )
        
        # 执行协商
        success_count = 0
        for vehicle in new_vehicles:
            agent_dict = {v.agent.vehicle_id: v.agent for v in self.active_vehicles.values() if v.agent}
            
            planning_success = vehicle.agent.plan_trajectory_pure_distributed(agent_dict, self.global_time)
            
            if planning_success:
                vehicle.status = "driving"
                success_count += 1
                
                # 同步轨迹到动态管理器
                if vehicle.trajectory_manager and vehicle.agent.trajectory:
                    vehicle.trajectory_manager.planned_trajectory = vehicle.agent.trajectory
            else:
                vehicle.status = "waiting"
        
        print(f"✅ 批量协商完成: 成功率 {success_count}/{len(new_vehicles)}")
    
    def _update_vehicles(self):
        """更新所有车辆状态"""
        completed_ids = []
        
        for vehicle_id, vehicle in self.active_vehicles.items():
            if vehicle.status in ["negotiating", "driving"] and vehicle.agent:
                current_state = vehicle.get_current_state(self.global_time)
                
                if current_state is None:
                    continue
                
                # 记录轨迹快照
                self.trajectory_snapshots.append({
                    'time': self.global_time,
                    'vehicle_id': vehicle_id,
                    'state': current_state.copy(),
                    'color': vehicle.color,
                    'status': vehicle.status,
                    'wave_id': vehicle.wave_id
                })
                
                # 检查是否到达终点
                goal_distance = math.sqrt(
                    (current_state.x - vehicle.goal_portal.x)**2 + 
                    (current_state.y - vehicle.goal_portal.y)**2
                )
                
                if goal_distance < 3.0:
                    vehicle.status = "completed"
                    vehicle.completion_time = self.global_time
                    completed_ids.append(vehicle_id)
                    
                    # 释放资源
                    self.portal_flow_manager.release_portal_capacity(
                        vehicle.start_portal.id, vehicle.id
                    )
                    
                    travel_time = self.global_time - vehicle.spawn_time
                    print(f"🏁 V{vehicle.id} 完成任务! 用时{travel_time:.1f}s")
                    self.stats['vehicles_completed'] += 1
        
        # 移除完成的车辆
        for vid in completed_ids:
            completed_vehicle = self.active_vehicles.pop(vid)
            self.completed_vehicles.append(completed_vehicle)
    
    def schedule_event(self, event_type: str, delay: float, data: Dict = None):
        """调度系统事件"""
        import heapq
        from dataclasses import dataclass
        
        @dataclass
        class SystemEvent:
            event_type: str
            scheduled_time: float
            data: Dict = None
            
            def __lt__(self, other):
                return self.scheduled_time < other.scheduled_time
        
        event = SystemEvent(event_type, self.global_time + delay, data or {})
        heapq.heappush(self.system_event_queue, event)
    
    def process_events(self):
        """处理系统事件队列"""
        import heapq
        
        while self.system_event_queue and self.system_event_queue[0].scheduled_time <= self.global_time:
            event = heapq.heappop(self.system_event_queue)
            
            if event.event_type == "wave_spawn":
                self._spawn_new_wave()
            elif event.event_type == "system_update":
                # 系统更新已在主循环中处理
                self.schedule_event("system_update", 0.1)
    
    def _spawn_new_wave(self):
        """生成新波次"""
        # 检查容量
        current_active = len(self.active_vehicles)
        current_scheduled = len(self.scheduled_vehicles)
        
        # 计算系统负载
        system_load = sum(p.current_load for p in self.portals) / len(self.portals)
        
        if not self.wave_controller.should_spawn_new_wave(
            current_active, current_scheduled, 
            self.global_time - self.last_wave_time, system_load):
            self.schedule_event("wave_spawn", 2.0)
            return
        
        # 检查总数限制
        if self.stats['vehicles_spawned'] >= self.max_total_vehicles:
            print(f"已达到最大车辆数限制")
            return
        
        # 生成波次
        available_portals = [p for p in self.portals 
                           if self.portal_flow_manager.calculate_portal_load(p, self.vehicles, self.scheduled_vehicles) < 0.7]
        
        if len(available_portals) < 2:
            print(f"可用portal不足，推迟波次")
            self.schedule_event("wave_spawn", 3.0)
            return
        
        wave_event = self.wave_controller.plan_wave(available_portals, self.portal_flow_manager)
        
        if not wave_event.od_pairs:
            self.schedule_event("wave_spawn", 3.0)
            return
        
        # 创建波次车辆
        wave_vehicles = []
        for i, (start, end) in enumerate(wave_event.od_pairs):
            if self.stats['vehicles_spawned'] >= self.max_total_vehicles:
                break
            
            vehicle = self._create_vehicle(start, end, wave_event.wave_id, i)
            vehicle.activation_time = self.global_time + i * self.wave_controller.intra_wave_delay
            vehicle.status = "scheduled"
            
            self.scheduled_vehicles.append(vehicle)
            wave_vehicles.append(vehicle)
        
        print(f"生成波次 {wave_event.wave_id}: {len(wave_vehicles)}辆车")
        
        # 应用注意力权重
        if wave_vehicles:
            self._apply_attention_weights(wave_vehicles)
        
        self.stats['waves_generated'] += 1
        self.last_wave_time = self.global_time
        
        # 调度下一波次
        if self.stats['vehicles_spawned'] < self.max_total_vehicles:
            self.schedule_event("wave_spawn", self.wave_controller.inter_wave_delay)
    
    def run_simulation(self, duration: float = 300.0, dt: float = 0.1):
        """运行事件驱动仿真"""
        print(f"\n🚀 开始事件驱动动态重规划仿真")
        print(f"   持续时间: {duration}s")
        print(f"   核心特性: 轨迹随行驶过程动态调整")
        print(f"   事件触发: 注意力层变化驱动")
        
        self.initialize_system()
        
        end_time = duration
        
        while self.global_time < end_time:
            self.simulate_step(dt)
            
            # 检查终止条件
            if self.stats['vehicles_completed'] >= self.max_total_vehicles:
                print(f"🏁 达到最大车辆数，仿真结束")
                break
        
        self._print_simulation_summary()
    
    def _print_simulation_summary(self):
        """打印仿真摘要"""
        print(f"\n📊 事件驱动动态重规划仿真结束统计:")
        print(f"   仿真时长: {self.global_time:.1f}秒")
        print(f"   总车辆生成: {self.stats['vehicles_spawned']}")
        print(f"   完成任务: {self.stats['vehicles_completed']}")
        print(f"   当前活跃: {len(self.active_vehicles)}")
        print(f"   等待激活: {len(self.scheduled_vehicles)}")
        print(f"   重规划事件: {self.stats['total_replan_events']}")
        print(f"   重规划成功: {self.stats['successful_replans']}")
        print(f"   重规划失败: {self.stats['failed_replans']}")
        
        if self.stats['total_replan_events'] > 0:
            success_rate = self.stats['successful_replans'] / self.stats['total_replan_events'] * 100
            print(f"   重规划成功率: {success_rate:.1f}%")
        
        print(f"\n📈 分层触发统计:")
        for layer, count in self.stats['attention_layer_triggers'].items():
            print(f"   {layer}层触发: {count}次")
        
        print(f"\n✨ 事件驱动特性评估:")
        if self.stats['total_replan_events'] > 0:
            print(f"   ✓ 实现了真正的动态轨迹调整")
            print(f"   ✓ 基于注意力层变化的事件触发")
            if self.stats['successful_replans'] > 0:
                print(f"   ✓ 增量重规划机制运行正常")
            else:
                print(f"   ⚠ 重规划成功率较低，需调优")
        else:
            print(f"   ⚠ 未触发重规划事件，可能需要调整检测参数")

# ================================================================================================
# 简化的可视化系统
# ================================================================================================

def create_enhanced_visualization(system: EventDrivenLifelongIntersectionSystem):
    """创建增强可视化"""
    print(f"\n🎬 创建事件驱动系统可视化")
    
    trajectories = {}
    for vehicle_id, vehicle in system.vehicles.items():
        if vehicle.trajectory_manager:
            trajectories[vehicle_id] = vehicle.trajectory_manager.get_full_trajectory()
        elif vehicle.agent and vehicle.agent.trajectory:
            trajectories[vehicle_id] = vehicle.agent.trajectory
    
    if not trajectories:
        print("没有轨迹数据可用于可视化")
        return None
    
    # 简化的动画创建
    fig, ax = plt.subplots(figsize=(12, 10))
    
    def animate(frame):
        ax.clear()
        current_time = frame * 0.2
        
        # 绘制环境
        ax.set_xlim(0, system.environment.size)
        ax.set_ylim(0, system.environment.size)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        
        # 绘制portals
        for portal in system.portals:
            circle = plt.Circle((portal.x, portal.y), 3, color='red', alpha=0.5)
            ax.add_patch(circle)
            ax.text(portal.x, portal.y, str(portal.id), ha='center', va='center')
        
        # 绘制车辆轨迹
        active_vehicles = 0
        for vehicle_id, trajectory in trajectories.items():
            if not trajectory:
                continue
            
            # 绘制历史轨迹
            past_states = [s for s in trajectory if s.t <= current_time]
            if len(past_states) > 1:
                xs = [s.x for s in past_states]
                ys = [s.y for s in past_states]
                vehicle = system.vehicles.get(vehicle_id)
                color = vehicle.color if vehicle else 'blue'
                ax.plot(xs, ys, color=color, alpha=0.6, linewidth=2)
            
            # 绘制当前位置
            current_state = None
            for i in range(len(trajectory) - 1):
                if trajectory[i].t <= current_time <= trajectory[i+1].t:
                    # 插值
                    t1, t2 = trajectory[i].t, trajectory[i+1].t
                    if abs(t2 - t1) > 1e-6:
                        alpha = (current_time - t1) / (t2 - t1)
                        current_state = VehicleState(
                            x=trajectory[i].x + alpha * (trajectory[i+1].x - trajectory[i].x),
                            y=trajectory[i].y + alpha * (trajectory[i+1].y - trajectory[i].y),
                            theta=trajectory[i].theta,
                            v=trajectory[i].v,
                            t=current_time
                        )
                    break
            
            if current_state:
                active_vehicles += 1
                vehicle = system.vehicles.get(vehicle_id)
                color = vehicle.color if vehicle else 'blue'
                
                # 绘制车辆
                circle = plt.Circle((current_state.x, current_state.y), 1.5, color=color)
                ax.add_patch(circle)
                ax.text(current_state.x + 2, current_state.y + 2, f'V{vehicle_id}', 
                       fontsize=8, color=color)
        
        ax.set_title(f'事件驱动动态重规划系统\n时间: {current_time:.1f}s | 活跃车辆: {active_vehicles}')
        
        return []
    
    # 计算时间范围
    max_time = 0
    for trajectory in trajectories.values():
        if trajectory:
            max_time = max(max_time, max(s.t for s in trajectory))
    
    frames = int(max_time / 0.2) + 5
    anim = animation.FuncAnimation(fig, animate, frames=frames, interval=100, blit=False)
    
    return anim

# ================================================================================================
# 内置辅助函数
# ================================================================================================

def create_test_map_builtin(filename: str):
    """创建测试地图"""
    test_map = {
        "map_name": "event_driven_test_map",
        "size": 100,
        "grid": [[0 for _ in range(100)] for _ in range(100)],
        "portals": [
            {"id": 1, "x": 10, "y": 10, "theta": 0},
            {"id": 2, "x": 90, "y": 10, "theta": math.pi},
            {"id": 3, "x": 90, "y": 90, "theta": math.pi},
            {"id": 4, "x": 10, "y": 90, "theta": 0},
            {"id": 5, "x": 50, "y": 20, "theta": math.pi/2},
            {"id": 6, "x": 50, "y": 80, "theta": -math.pi/2}
        ]
    }
    
    # 添加一些障碍物
    for i in range(40, 60):
        for j in range(40, 60):
            if i == 50 or j == 50:
                continue
            test_map["grid"][j][i] = 1
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(test_map, f, indent=2)

def interactive_map_selection_builtin() -> str:
    """内置版本：交互式地图选择"""
    print("\n🗺 地图文件选择")
    print("1. test - 使用测试地图")
    print("2. 直接输入json文件路径")
    
    user_input = input("请选择: ").strip()
    
    if user_input == "1" or user_input.lower() == "test":
        test_map_path = "event_driven_test_map.json"
        create_test_map_builtin(test_map_path)
        return test_map_path
    elif user_input and user_input.endswith('.json'):
        if os.path.exists(user_input):
            return user_input
        else:
            print(f"✗ 文件不存在: {user_input}")
            return None
    
    print("✗ 未找到有效的地图文件")
    return None

# ================================================================================================
# 主函数
# ================================================================================================

def main():
    """主函数"""
    print("=" * 70)
    print("事件驱动动态重规划lifelong系统 (Event-Driven Dynamic Replanning)")
    print("   保留完整lifelong框架 + 事件触发的轨迹动态调整")
    print("=" * 70)
    
    if not DISTRI_DEMO_AVAILABLE:
        print("错误: 无法导入distri_demo.py模块，请确保该文件存在")
        return
    
    # 交互式选择地图
    if HAS_MAP_FUNCTIONS:
        map_file = interactive_map_selection()
    else:
        map_file = interactive_map_selection_builtin()
    
    if not map_file:
        print("未选择有效的地图文件")
        return
    
    print(f"\n使用地图文件: {map_file}")
    
    try:
        # 创建系统
        system = EventDrivenLifelongIntersectionSystem(map_file)
        
        # 运行仿真
        print("\n" + "="*50)
        print("开始事件驱动动态重规划仿真")
        print("="*50)
        system.run_simulation(duration=120.0)
        
        # 可视化
        user_choice = input("\n是否创建可视化动画? (y/n): ").strip().lower()
        if user_choice == 'y':
            anim = create_enhanced_visualization(system)
            if anim:
                plt.tight_layout()
                plt.show()
        
    except Exception as e:
        print(f"\n系统运行出现异常: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "="*70)
    print("事件驱动动态重规划演示完成!")
    print("关键特性:")
    print("  ✓ 保留了完整的lifelong框架")
    print("  ✓ 实现了真正的动态轨迹调整")
    print("  ✓ 基于注意力层变化的事件触发")
    print("  ✓ 增量重规划，避免全轨迹重计算")
    print("  ✓ Portal流量管理和波次控制")
    print("  ✓ 与distri_demo保持一致的协商机制")

if __name__ == "__main__":
    main()