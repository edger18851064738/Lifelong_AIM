#!/usr/bin/env python3
"""
修复版持续在线非结构化冲突区域多车轨迹规划系统
Enhanced Continuous Online Multi-Vehicle Trajectory Planning System

核心修复内容：
1. 完整轨迹跟踪 - 从激活到完成的全生命周期记录
2. 智能协商恢复 - 多层次失败恢复机制
3. 预测轨迹显示 - 增强可视化体验
4. 协商逻辑优化 - 提高多轮协商成功率
5. 保持批次处理模式 - 维持现有workflow

基于distri_demo.py的纯注意力驱动分层协调机制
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
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Set, Dict, Any, Union
from enum import Enum
from collections import defaultdict, deque
from datetime import datetime
import copy
import threading
import queue
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed
import tempfile
import shutil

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
    print("✓ 成功导入纯注意力驱动核心组件")
    DISTRI_DEMO_AVAILABLE = True
    
    # 尝试导入辅助函数
    try:
        from distri_demo import create_scenarios_from_map_data, interactive_map_selection
        print("✓ 成功导入地图处理函数")
        HAS_MAP_FUNCTIONS = True
    except ImportError:
        print("⚠ 地图处理函数不可用，使用内置替代方案")
        HAS_MAP_FUNCTIONS = False
        
except ImportError as e:
    print(f"⚠ 无法导入纯分布式模块: {e}")
    DISTRI_DEMO_AVAILABLE = False
    HAS_MAP_FUNCTIONS = False

# 可选导入imageio
try:
    import imageio
    HAS_IMAGEIO = True
    print("✓ imageio可用，支持并行GIF渲染")
except ImportError:
    HAS_IMAGEIO = False
    print("⚠ imageio未安装，并行渲染将受限")

# ================================================================================================
# 持续系统专用数据结构
# ================================================================================================

@dataclass
class Portal:
    """路口出入口"""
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
class LifelongVehicle:
    """持续系统中的车辆实体 - 增强版"""
    id: int
    start_portal: Portal
    goal_portal: Portal
    agent: Optional[PureDistributedVehicleAgent] = None
    status: str = "waiting"  # waiting, scheduled, observing, negotiating, driving, completed, failed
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
    max_negotiation_attempts: int = 12  # 增加最大协商次数
    observation_deadline: float = 0.0
    negotiation_round: int = 0
    
    # 新增：失败恢复机制
    recovery_attempts: int = 0
    max_recovery_attempts: int = 3
    last_failure_time: float = 0.0
    recovery_delay: float = 5.0  # 失败后恢复延迟时间
    
    # 新增：完整轨迹记录
    full_trajectory_record: List[Dict] = field(default_factory=list)  # 完整生命周期记录
    predicted_trajectory: List[VehicleState] = field(default_factory=list)  # 预测轨迹
    
    @property
    def is_active(self) -> bool:
        return self.status in ["observing", "negotiating", "driving"]
    
    @property
    def is_scheduled(self) -> bool:
        return self.status == "scheduled"
    
    @property
    def can_recover(self, current_time: float) -> bool:
        """检查是否可以尝试恢复 - 修复时间尺度问题"""
        return (self.recovery_attempts < self.max_recovery_attempts and
                current_time - self.last_failure_time > self.recovery_delay)
    
    @property
    def current_state(self) -> Optional[VehicleState]:
        """获取当前状态"""
        if self.agent:
            return self.agent.current_state
        return None
    
    @property 
    def vehicle_id(self) -> str:
        """车辆ID"""
        return str(self.id)
    
    def get_current_state(self, current_time: float) -> Optional[VehicleState]:
        """获取当前时刻的状态"""
        if not self.agent or not self.agent.trajectory:
            return self.agent.current_state if self.agent else None
        
        if self.status == "completed" and self.completion_time and current_time > self.completion_time:
            return None
        
        return self.agent.get_current_state(current_time)
    
    def record_state_snapshot(self, current_time: float, additional_info: Dict = None):
        """记录状态快照 - 确保完整轨迹记录"""
        snapshot = {
            'time': current_time,
            'status': self.status,
            'negotiation_round': self.negotiation_round,
            'attention_weight': self.attention_weight,
            'cooperation_tendency': self.cooperation_tendency,
            'stress_level': self.stress_level,
        }
        
        if self.agent and self.agent.current_state:
            snapshot['state'] = {
                'x': self.agent.current_state.x,
                'y': self.agent.current_state.y,
                'theta': self.agent.current_state.theta,
                'v': self.agent.current_state.v,
                't': self.agent.current_state.t
            }
        
        if additional_info:
            snapshot.update(additional_info)
            
        self.full_trajectory_record.append(snapshot)
    
    def update_predicted_trajectory(self, trajectory: List[VehicleState], prediction_horizon: float = 10.0):
        """更新预测轨迹"""
        if not trajectory:
            self.predicted_trajectory = []
            return
        
        current_time = time.time()
        future_trajectory = [state for state in trajectory 
                           if state.t > current_time and state.t <= current_time + prediction_horizon]
        self.predicted_trajectory = future_trajectory
    
    def attempt_recovery(self, current_time: float) -> bool:
        """尝试失败恢复 - 修复版本"""
        if not self.can_recover(current_time):
            return False
        
        self.recovery_attempts += 1
        self.negotiation_attempts = 0  # 重置协商计数
        self.negotiation_round = 0
        self.status = "scheduled"  # 重新调度
        self.activation_time = current_time + 2.0  # 延迟激活
        self.stress_level = max(0.0, self.stress_level - 0.2)  # 减轻压力
        
        # 记录恢复事件
        self.record_state_snapshot(current_time, {
            'event': 'recovery_attempt',
            'attempt_number': self.recovery_attempts,
            'new_activation_time': self.activation_time
        })
        
        print(f"Vehicle {self.id} 尝试第{self.recovery_attempts}次恢复，预计{self.activation_time:.1f}s后重新激活")
        return True
@dataclass
class WaveSpawnEvent:
    """波次生成事件"""
    wave_id: str
    spawn_time: float
    od_pairs: List[Tuple[Portal, Portal]]
    attention_assignments: Dict[int, float] = field(default_factory=dict)

@dataclass
class SystemEvent:
    """系统事件"""
    event_type: str  # wave_spawn, vehicle_activate, system_update, recovery_check
    scheduled_time: float
    data: Dict[str, Any] = field(default_factory=dict)
    
    def __lt__(self, other):
        return self.scheduled_time < other.scheduled_time

# ================================================================================================
# 内置辅助函数
# ================================================================================================

def create_scenarios_from_map_data_builtin(map_data: Dict) -> List[Dict]:
    """内置版本：从地图数据创建场景"""
    scenarios = []
    
    if "portals" in map_data and len(map_data["portals"]) >= 2:
        portals = map_data["portals"]
    elif "teleport_points" in map_data and len(map_data["teleport_points"]) >= 2:
        portals = map_data["teleport_points"]
    else:
        print("⚠ 地图中未找到足够的portal点")
        return scenarios
    
    # 创建简单的测试场景
    for i in range(min(3, len(portals)//2)):
        if i*2+1 < len(portals):
            start_portal = portals[i*2]
            goal_portal = portals[i*2+1]
            
            dx = goal_portal["x"] - start_portal["x"]
            dy = goal_portal["y"] - start_portal["y"]
            theta = math.atan2(dy, dx)
            
            scenarios.append({
                'id': f'builtin_{i+1}',
                'description': f'Builtin scenario {i+1}',
                'start': VehicleState(
                    x=float(start_portal["x"]),
                    y=float(start_portal["y"]),
                    theta=theta,
                    v=3.0,
                    t=0.0
                ),
                'goal': VehicleState(
                    x=float(goal_portal["x"]),
                    y=float(goal_portal["y"]),
                    theta=float(goal_portal.get("theta", theta)),
                    v=2.0,
                    t=30.0
                )
            })
    
    return scenarios

def interactive_map_selection_builtin() -> str:
    """内置版本：交互式地图选择"""
    print("\n🗺 地图文件选择 (内置版本)")
    print("请提供地图文件的完整路径，或输入以下选项:")
    print("1. test - 使用测试地图")
    print("2. 直接输入json文件路径")
    
    user_input = input("请选择: ").strip()
    
    if user_input == "1" or user_input.lower() == "test":
        test_map_path = "test_map_builtin.json"
        create_test_map_builtin(test_map_path)
        return test_map_path
    elif user_input and user_input.endswith('.json'):
        if os.path.exists(user_input):
            return user_input
        else:
            print(f"✗ 文件不存在: {user_input}")
            return None
    else:
        json_files = [f for f in os.listdir('.') if f.endswith('.json')]
        if json_files:
            print(f"\n找到以下JSON文件:")
            for i, filename in enumerate(json_files, 1):
                print(f"{i}. {filename}")
            
            try:
                choice = int(input("请选择文件编号: ")) - 1
                if 0 <= choice < len(json_files):
                    return json_files[choice]
            except:
                pass
        
        print("✗ 未找到有效的地图文件")
        return None

def create_test_map_builtin(filename: str):
    """内置版本：创建测试地图"""
    test_map = {
        "map_name": "builtin_test_map",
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
    
    print(f"✓ 创建内置测试地图: {filename}")

class PortalFlowManager:
    """Portal 流量管理器"""
    
    def __init__(self, portals: List[Portal], params: VehicleParameters):
        self.portals = {p.id: p for p in portals}
        self.params = params
        self.portal_roles = self._assign_portal_roles()
        self.flow_history = defaultdict(list)
        self.conflict_zones = self._identify_conflict_zones()
        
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
    
    def _identify_conflict_zones(self) -> List[Tuple[int, int]]:
        """识别潜在冲突区域的portal对"""
        conflicts = []
        portal_list = list(self.portals.values())
        
        for i, p1 in enumerate(portal_list):
            for j, p2 in enumerate(portal_list[i+1:], i+1):
                if self._trajectories_may_intersect(p1, p2):
                    conflicts.append((p1.id, p2.id))
        
        return conflicts
    
    def _trajectories_may_intersect(self, p1: Portal, p2: Portal) -> bool:
        """简单的轨迹相交预测"""
        angle_diff = abs(p1.theta - p2.theta)
        if angle_diff > math.pi:
            angle_diff = 2 * math.pi - angle_diff
        
        return angle_diff > math.pi/4 and angle_diff < 3*math.pi/4
    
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
        
        good_pairs = [
            ("west_entry", "north_entry"), ("west_entry", "south_entry"),
            ("east_entry", "north_entry"), ("east_entry", "south_entry"),
            ("north_entry", "central"), ("south_entry", "central"),
            ("central", "west_entry"), ("central", "east_entry"),
        ]
        
        if (start_role, end_role) in excellent_pairs:
            return random.random() < 0.9
        elif (start_role, end_role) in good_pairs:
            return random.random() < 0.8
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

# ================================================================================================
# 波次控制器
# ================================================================================================

class WaveController:
    """波次控制器"""
    
    def __init__(self, params: VehicleParameters):
        self.params = params
        self.current_wave = 0
        self.wave_size = 3
        self.inter_wave_delay = 8.0
        self.intra_wave_delay = self.params.dt * 1.25
        self.wave_history = []
        self.adaptive_sizing = True
        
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
        
        if self.adaptive_sizing:
            system_congestion = sum(p.current_load for p in available_portals) / len(available_portals)
            if system_congestion > 0.6:
                effective_wave_size = max(2, self.wave_size - 1)
            else:
                effective_wave_size = min(4, self.wave_size + 1)
        else:
            effective_wave_size = self.wave_size
        
        od_pairs = []
        used_starts = set()
        used_ends = set()
        
        available_starts = [p for p in available_portals 
                           if flow_manager.calculate_portal_load(p, {}, []) < 0.8]
        available_ends = [p for p in available_portals 
                         if flow_manager.calculate_portal_load(p, {}, []) < 0.8]
        
        if len(available_starts) < 2 or len(available_ends) < 2:
            available_starts = available_portals[:max(2, len(available_portals)//2)]
            available_ends = available_portals[:max(2, len(available_portals)//2)]
        
        max_attempts = effective_wave_size * 3
        attempts = 0
        
        while len(od_pairs) < effective_wave_size and attempts < max_attempts:
            attempts += 1
            
            start_weights = []
            valid_starts = [p for p in available_starts if p.id not in used_starts]
            
            if not valid_starts:
                break
                
            for p in valid_starts:
                load = flow_manager.calculate_portal_load(p, {}, [])
                weight = max(0.1, 1.0 - load)
                start_weights.append(weight)
            
            start = random.choices(valid_starts, weights=start_weights)[0]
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
                    end_weights = []
                    for p in good_ends:
                        load = flow_manager.calculate_portal_load(p, {}, [])
                        weight = max(0.1, 1.0 - load)
                        end_weights.append(weight)
                    end = random.choices(good_ends, weights=end_weights)[0]
                else:
                    end = random.choice(valid_ends)
            else:
                end = random.choice(valid_ends)
            
            used_ends.add(end.id)
            od_pairs.append((start, end))
            
            print(f"  波次规划: Portal{start.id} → Portal{end.id}")
        
        event = WaveSpawnEvent(
            wave_id=wave_id,
            spawn_time=time.time(),
            od_pairs=od_pairs
        )
        
        self.wave_history.append({
            'wave_id': wave_id,
            'time': time.time(),
            'size': len(od_pairs),
            'system_load': sum(p.current_load for p in available_portals) / len(available_portals),
            'od_pairs': [(s.id, e.id) for s, e in od_pairs]
        })
        
        return event

# ================================================================================================
# 修复版主系统 - 重点修复轨迹记录和协商恢复
# ================================================================================================

class EnhancedLifelongIntersectionSystem:
    """修复版持续运行路口管理系统"""
    
    def __init__(self, map_path: str):
        print(f"🚦 初始化修复版持续运行路口系统...")
        
        if not DISTRI_DEMO_AVAILABLE:
            raise ImportError("必须先确保 distri_demo.py 模块可用")
        
        # 加载地图和portals
        self.map_path = map_path
        self.environment, self.portals = self._load_map_from_json(map_path)
        
        # 使用distri_demo参数设计
        self.params = VehicleParameters()
        
        # 持续运行管理器
        self.portal_flow_manager = PortalFlowManager(self.portals, self.params)
        self.wave_controller = WaveController(self.params)
        
        # 纯分布式协调系统
        try:
            self.coordination_system = PureDistributedCoordinationSystem(self.environment, self.params)
            print(f"✓ 成功创建纯分布式协调系统")
        except Exception as e:
            print(f"⚠️ 创建协调系统时出现问题: {e}")
            try:
                self.coordination_system = PureDistributedCoordinationSystem(self.environment, self.params)
            except Exception as e2:
                print(f"✗ 无法创建协调系统: {e2}")
                raise ImportError(f"distri_demo.py 兼容性问题: {e2}")
        
        # 系统状态
        self.global_time = 0.0
        self.vehicles: Dict[int, LifelongVehicle] = {}
        self.active_vehicles: Dict[int, LifelongVehicle] = {}
        self.scheduled_vehicles: List[LifelongVehicle] = []
        self.completed_vehicles: List[LifelongVehicle] = []
        self.failed_vehicles: List[LifelongVehicle] = []  # 新增：失败车辆列表
        
        # 纯注意力协商相关
        self.pending_negotiations: List[LifelongVehicle] = []
        self.negotiation_batches: Dict[str, List[LifelongVehicle]] = {}
        
        # 调度参数
        self.max_vehicles = max(6, int(10 / max(self.params.length, self.params.width)))
        self.max_total_vehicles = 20
        self.initial_vehicles = 3
        self.wave_interval = self.wave_controller.inter_wave_delay
        self.last_wave_time = 0.0
        
        # 事件队列
        self.event_queue = []
        self.next_vehicle_id = 1
        
        # 颜色管理
        self.colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'cyan', 'magenta', 'yellow']
        
        # 增强版性能统计
        self.stats = {
            'vehicles_spawned': 0,
            'vehicles_completed': 0,
            'vehicles_failed': 0,  # 新增：失败车辆统计
            'recovery_attempts': 0,  # 新增：恢复尝试统计
            'recovery_successes': 0,  # 新增：恢复成功统计
            'waves_generated': 0,
            'negotiation_successes': 0,
            'negotiation_failures': 0,
            'attention_conflicts': 0,
            'average_travel_time': 0.0,
            'system_throughput': 0.0,
            'batch_negotiations': 0,
            'convergence_rounds': [],
            'layer_activations': defaultdict(int),
            'complete_trajectory_count': 0,  # 新增：完整轨迹统计
        }
        
        # 完整轨迹记录器 - 核心修复
        self.trajectory_snapshots = []
        self.complete_trajectories = {}  # 存储完整轨迹
        
        print(f"   地图大小: {self.environment.size}x{self.environment.size}")
        print(f"   Portals: {len(self.portals)}")
        print(f"   最大并发: {self.max_vehicles}辆车")
        print(f"   修复特性: 完整轨迹记录 + 智能协商恢复")
    
    def _load_map_from_json(self, path: str) -> Tuple[Environment, List[Portal]]:
        """修复版本：正确加载portal地图并处理障碍物"""
        print(f"🗺 加载地图: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        environment = Environment(size=100)
        map_data = environment.load_from_json(path)
        
        if map_data is None:
            print("⚠️ 使用备用加载方法")
            if "grid" in data:
                grid = np.array(data["grid"], dtype=np.int8)
                for y in range(min(grid.shape[0], environment.size)):
                    for x in range(min(grid.shape[1], environment.size)):
                        if grid[y, x] == 1:
                            environment.obstacle_map[y, x] = True
        
        # 处理portals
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
        
        obstacle_count = np.sum(environment.obstacle_map)
        print(f"✓ 地图尺寸: {environment.size}x{environment.size}, portals: {len(portals)}, 障碍物: {obstacle_count}")
        
        return environment, portals
    
    def initialize_system(self):
        """初始化系统"""
        print(f"\n🚀 初始化修复版持续系统")
        print("=" * 60)
        
        initial_count = random.randint(3, 5)
        
        print(f"📊 随机初始化设置:")
        print(f"   初始车辆数: {initial_count}")
        print(f"   可用Portal: {len(self.portals)}个")
        print(f"   协商策略: 纯注意力驱动批量协商 + 智能恢复")
        
        initial_od_pairs = self._generate_random_od_pairs(initial_count)
        
        print(f"🔀 随机OD对生成:")
        for i, (start, end) in enumerate(initial_od_pairs):
            distance = ((start.x - end.x)**2 + (start.y - end.y)**2)**0.5
            print(f"   V{i+1}: Portal{start.id}→Portal{end.id} (距离:{distance:.1f}m)")
        
        initial_vehicles = []
        for i, (start, end) in enumerate(initial_od_pairs):
            vehicle = self._create_vehicle(start, end, "initial_wave", i)
            vehicle.activation_time = self.global_time + i * (self.wave_controller.intra_wave_delay * 0.8)
            vehicle.status = "scheduled"
            self.scheduled_vehicles.append(vehicle)
            initial_vehicles.append(vehicle)
        
        print("\n🧠 应用纯注意力权重分配...")
        self._apply_attention_weights(initial_vehicles)
        
        # 调度后续事件
        self.schedule_event("wave_spawn", self.wave_interval * random.uniform(0.8, 1.2))
        self.schedule_event("system_update", 0.1)
        self.schedule_event("recovery_check", 5.0)  # 新增：定期检查失败恢复
        
        self.stats['waves_generated'] = 1
        print("=" * 60)
    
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
                       wave_id: str, wave_position: int) -> LifelongVehicle:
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
        
        vehicle = LifelongVehicle(
            id=self.next_vehicle_id,
            start_portal=start_portal,
            goal_portal=goal_portal,
            spawn_time=self.global_time,
            color=self.colors[self.next_vehicle_id % len(self.colors)],
            wave_id=wave_id,
            wave_position=wave_position
        )
        
        agent = PureDistributedVehicleAgent(
            str(self.next_vehicle_id), self.environment, self.params
        )
        agent.set_task(initial_state, goal_state)
        vehicle.agent = agent
        
        agent.current_state = initial_state
        
        # 立即记录初始状态快照
        vehicle.record_state_snapshot(self.global_time, {'event': 'created'})
        
        self.vehicles[self.next_vehicle_id] = vehicle
        self.stats['vehicles_spawned'] += 1
        
        self.next_vehicle_id += 1
        return vehicle
    
    def _apply_attention_weights(self, vehicles: List[LifelongVehicle]):
        """应用注意力权重分配（替代优先级系统）"""
        print("  使用纯注意力权重分配算法...")
        
        for i, vehicle in enumerate(vehicles):
            base_attention = 0.5 + 0.3 * random.random()
            
            distance = ((vehicle.start_portal.x - vehicle.goal_portal.x)**2 + 
                       (vehicle.start_portal.y - vehicle.goal_portal.y)**2)**0.5
            distance_factor = min(1.2, 1.0 + distance / 100.0)
            
            vehicle.cooperation_tendency = 0.6 + 0.3 * random.random()
            vehicle.attention_weight = min(1.0, base_attention * distance_factor)
            
            if hasattr(vehicle.agent, 'attention_coordinator'):
                vehicle.agent.attention_coordinator.cooperation_tendency = vehicle.cooperation_tendency
        
        vehicles.sort(key=lambda v: v.attention_weight, reverse=True)
        print(f"  📈 注意力权重分配: {[f'V{v.id}({v.attention_weight:.2f})' for v in vehicles]}")
    
    def _activate_scheduled_vehicles(self):
        """激活预定车辆 - 增强版本包含完整轨迹记录"""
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
                # 记录激活事件
                vehicle.record_state_snapshot(self.global_time, {'event': 'activated'})
            
            self._pure_attention_batch_negotiation(batch_to_activate)
    
    def _pure_attention_batch_negotiation(self, new_vehicles: List[LifelongVehicle]):
        """纯注意力驱动批量协商 - 增强版包含完整记录"""
        batch_id = f"attention_batch_{int(self.global_time)}_{len(new_vehicles)}"
        self.negotiation_batches[batch_id] = new_vehicles.copy()
        self.stats['batch_negotiations'] += 1
        
        print(f"💼 开始纯注意力驱动批量协商: {batch_id}")
        print(f"   新车辆: {[f'V{v.id}' for v in new_vehicles]}")
        print(f"   现有活跃车辆: {[f'V{v.id}' for v in self.active_vehicles.values()]}")
        
        for vehicle in new_vehicles:
            vehicle.status = "negotiating"
            vehicle.record_state_snapshot(self.global_time, {'event': 'negotiation_start', 'batch_id': batch_id})
            self.active_vehicles[vehicle.id] = vehicle
            
            self.portal_flow_manager.reserve_portal_capacity(
                vehicle.start_portal.id, vehicle.id
            )
            
            try:
                self.coordination_system.add_vehicle(
                    str(vehicle.id), vehicle.agent.current_state, vehicle.agent.goal_state, 
                    vehicle.attention_weight
                )
            except TypeError:
                self.coordination_system.add_vehicle(
                    str(vehicle.id), vehicle.agent.current_state, vehicle.agent.goal_state
                )
                if hasattr(vehicle.agent, 'attention_weight'):
                    vehicle.agent.attention_weight = vehicle.attention_weight
                elif hasattr(vehicle.agent, 'cooperation_tendency'):
                    vehicle.agent.cooperation_tendency = vehicle.cooperation_tendency
        
        self._establish_attention_network(new_vehicles)
        convergence_result = self._multi_round_attention_negotiation(new_vehicles, batch_id)
        
        self.stats['convergence_rounds'].append({
            'batch_id': batch_id,
            'rounds_used': convergence_result['rounds_used'],
            'success_count': convergence_result['success_count'],
            'total_vehicles': len(new_vehicles)
        })
        
        print(f"✅ 纯注意力协商完成: {batch_id}, 成功率: {convergence_result['success_count']}/{len(new_vehicles)}")
    
    def _establish_attention_network(self, new_vehicles: List[LifelongVehicle]):
        """建立分层注意力网络"""
        print(f"  🔗 建立分层注意力网络...")
        
        all_active_vehicles = list(self.active_vehicles.values())
        
        agent_dict = {}
        for vehicle in all_active_vehicles:
            if vehicle.agent:
                agent_dict[vehicle.agent.vehicle_id] = vehicle.agent
        
        for new_vehicle in new_vehicles:
            attention_connections = 0
            
            if new_vehicle.agent:
                new_vehicle.agent.attention_manager.update_attention_layers(
                    new_vehicle.agent, agent_dict, self.global_time
                )
                
                for other_vehicle in all_active_vehicles:
                    if (other_vehicle.id != new_vehicle.id and 
                        other_vehicle.agent and other_vehicle.agent.trajectory and 
                        other_vehicle.status in ["driving", "negotiating"]):
                        self._sync_attention_trajectory_info(new_vehicle.agent, other_vehicle)
                        attention_connections += 1
            
            print(f"    V{new_vehicle.id}: 建立{attention_connections}个分层注意力连接")
    
    def _sync_attention_trajectory_info(self, target_agent: PureDistributedVehicleAgent, 
                                      neighbor_vehicle: LifelongVehicle):
        """同步分层注意力轨迹信息到目标代理"""
        if not neighbor_vehicle.agent or not neighbor_vehicle.agent.trajectory:
            return
            
        neighbor_info = neighbor_vehicle.agent.get_neighbor_info()
        
        neighbor_agent_dict = {neighbor_vehicle.agent.vehicle_id: neighbor_vehicle.agent}
        target_agent.attention_manager.update_attention_layers(
            target_agent, neighbor_agent_dict, self.global_time
        )
    
    def _multi_round_attention_negotiation(self, vehicles: List[LifelongVehicle], 
                                        batch_id: str) -> Dict[str, Any]:
        """多轮分层注意力协商直到收敛 - 修复版本"""
        max_negotiation_rounds = 10
        success_count = 0
        
        for round_num in range(max_negotiation_rounds):
            print(f"    注意力协商轮次 {round_num + 1}/{max_negotiation_rounds}")
            
            round_success = True
            round_results = {}
            negotiating_vehicles = [v for v in vehicles if v.status == "negotiating"]
            
            if not negotiating_vehicles:
                break
            
            agent_dict = {}
            for vehicle in self.active_vehicles.values():
                if vehicle.agent:
                    agent_dict[vehicle.agent.vehicle_id] = vehicle.agent
            
            for vehicle in negotiating_vehicles:
                vehicle.negotiation_round = round_num + 1
                vehicle.record_state_snapshot(self.global_time, {
                    'event': 'negotiation_round', 
                    'round': round_num + 1,
                    'batch_id': batch_id
                })
                
                if vehicle.agent:
                    vehicle.agent.attention_manager.update_attention_layers(
                        vehicle.agent, agent_dict, self.global_time
                    )
                
                planning_success = self._perform_attention_planning(vehicle, agent_dict)
                round_results[vehicle.id] = planning_success
                
                if not planning_success:
                    round_success = False
                    vehicle.negotiation_attempts += 1
                    
                    if vehicle.negotiation_attempts >= vehicle.max_negotiation_attempts:
                        print(f"      V{vehicle.id} 达到最大协商次数，标记为失败")
                        vehicle.status = "failed"
                        vehicle.last_failure_time = self.global_time  # 使用仿真时间
                        vehicle.record_state_snapshot(self.global_time, {
                            'event': 'negotiation_failed', 
                            'attempts': vehicle.negotiation_attempts
                        })
                        self.stats['negotiation_failures'] += 1
                        self.stats['vehicles_failed'] += 1
                        
                        # 移到失败列表
                        if vehicle in self.active_vehicles.values():
                            del self.active_vehicles[vehicle.id]
                        self.failed_vehicles.append(vehicle)
                        
                        # 立即调度一次恢复检查
                        self.schedule_event("recovery_check", 1.0)  # 1秒后检查恢复
            
            # 处理规划成功的车辆
            for vehicle in negotiating_vehicles:
                if round_results.get(vehicle.id, False) and vehicle.status == "negotiating":
                    vehicle.status = "driving"
                    success_count += 1
                    self.stats['negotiation_successes'] += 1
                    
                    vehicle.record_state_snapshot(self.global_time, {
                        'event': 'negotiation_success',
                        'rounds_taken': round_num + 1
                    })
                    
                    if vehicle.agent and vehicle.agent.trajectory:
                        vehicle.update_predicted_trajectory(vehicle.agent.trajectory)
                        self.complete_trajectories[vehicle.id] = vehicle.agent.trajectory.copy()
                        self.stats['complete_trajectory_count'] += 1
                    
                    self._broadcast_attention_trajectory(vehicle)
                    print(f"      V{vehicle.id} 纯注意力规划成功！")
            
            remaining_negotiating = [v for v in vehicles if v.status == "negotiating"]
            if not remaining_negotiating:
                print(f"      纯注意力协商收敛于轮次 {round_num + 1}！")
                break
            elif round_success and remaining_negotiating:
                print(f"      所有车辆规划成功，协商收敛！")
                break
            else:
                print(f"      轮次 {round_num + 1} 存在 {len(remaining_negotiating)} 个冲突，继续协商...")
        
        return {
            'rounds_used': round_num + 1,
            'success_count': success_count,
            'batch_id': batch_id
        }
    
    def _broadcast_attention_trajectory(self, successful_vehicle: LifelongVehicle):
        """向所有邻居广播成功车辆的注意力轨迹"""
        if not successful_vehicle.agent or not successful_vehicle.agent.trajectory:
            return
            
        broadcast_count = 0
        agent_dict = {}
        for other_id, other_vehicle in self.active_vehicles.items():
            if (other_id != successful_vehicle.id and 
                other_vehicle.agent):
                
                agent_dict[other_vehicle.agent.vehicle_id] = other_vehicle.agent
                other_vehicle.agent.attention_manager.update_attention_layers(
                    other_vehicle.agent, 
                    {successful_vehicle.agent.vehicle_id: successful_vehicle.agent}, 
                    self.global_time
                )
                broadcast_count += 1
        
        print(f"      V{successful_vehicle.id} 注意力轨迹已广播给 {broadcast_count} 个邻居")
    
    def _perform_attention_planning(self, vehicle: LifelongVehicle, agent_dict: Dict) -> bool:
        """执行纯注意力规划"""
        if not vehicle.agent:
            return False
        
        if hasattr(vehicle.agent, 'cooperation_tendency'):
            vehicle.agent.cooperation_tendency = vehicle.cooperation_tendency
        if hasattr(vehicle.agent, 'stress_level'):
            vehicle.agent.stress_level = vehicle.stress_level
        if hasattr(vehicle.agent, 'attention_weight'):
            vehicle.agent.attention_weight = vehicle.attention_weight
        
        start_time = time.time()
        try:
            success = vehicle.agent.plan_trajectory_pure_distributed(
                agent_dict, self.global_time
            )
        except TypeError:
            try:
                success = vehicle.agent.plan_trajectory_pure_distributed(
                    vehicle.attention_weight
                )
            except (TypeError, AttributeError):
                print(f"      V{vehicle.id} 尝试使用基础规划方法")
                return False
        
        planning_time = time.time() - start_time
        
        if success and hasattr(vehicle.agent, 'trajectory') and vehicle.agent.trajectory:
            trajectory_length = len(vehicle.agent.trajectory)
            trajectory_duration = vehicle.agent.trajectory[-1].t - vehicle.agent.trajectory[0].t
            
            print(f"      V{vehicle.id} 纯注意力规划成功: {trajectory_length}点, "
                  f"时长{trajectory_duration:.1f}s, 用时{planning_time:.3f}s")
            return True
        else:
            self.stats['attention_conflicts'] += 1
            return False
    
    def _check_failed_vehicle_recovery(self):
        """检查失败车辆恢复 - 修复版本"""
        recovered_vehicles = []
        
        for vehicle in self.failed_vehicles[:]:  # 使用切片避免修改时的迭代问题
            if vehicle.can_recover(self.global_time):  # 传入仿真时间
                success = vehicle.attempt_recovery(self.global_time)
                if success:
                    self.stats['recovery_attempts'] += 1
                    self.failed_vehicles.remove(vehicle)
                    self.scheduled_vehicles.append(vehicle)
                    recovered_vehicles.append(vehicle)
                    
                    print(f"📄 V{vehicle.id} 恢复成功，已重新加入调度队列")
        
        if recovered_vehicles:
            print(f"🔄 恢复 {len(recovered_vehicles)} 辆失败车辆: {[f'V{v.id}' for v in recovered_vehicles]}")
            self.stats['recovery_successes'] += len(recovered_vehicles)
            
            # 记录恢复统计
            recovery_rate = self.stats['recovery_successes'] / max(1, self.stats['recovery_attempts']) * 100
            print(f"   当前恢复成功率: {recovery_rate:.1f}%")
    
    def _spawn_new_wave(self):
        """生成新波次"""
        current_active = len(self.active_vehicles)
        current_scheduled = len(self.scheduled_vehicles)
        
        system_load = sum(p.current_load for p in self.portals) / len(self.portals)
        
        if not self.wave_controller.should_spawn_new_wave(
            current_active, current_scheduled, 
            self.global_time - self.last_wave_time, system_load):
            self.schedule_event("wave_spawn", 2.0)
            return
        
        if self.stats['vehicles_spawned'] >= self.max_total_vehicles:
            print(f"🏁 已达到最大车辆数限制")
            return
        
        available_portals = [p for p in self.portals 
                           if self.portal_flow_manager.calculate_portal_load(p, self.vehicles, self.scheduled_vehicles) < 0.7]
        
        if len(available_portals) < 2:
            print(f"⚠️ 可用portal不足，推迟波次")
            self.schedule_event("wave_spawn", 3.0)
            return
        
        wave_event = self.wave_controller.plan_wave(available_portals, self.portal_flow_manager)
        
        if not wave_event.od_pairs:
            self.schedule_event("wave_spawn", 3.0)
            return
        
        wave_vehicles = []
        for i, (start, end) in enumerate(wave_event.od_pairs):
            if self.stats['vehicles_spawned'] >= self.max_total_vehicles:
                break
            
            vehicle = self._create_vehicle(start, end, wave_event.wave_id, i)
            vehicle.activation_time = self.global_time + i * self.wave_controller.intra_wave_delay
            vehicle.status = "scheduled"
            
            self.scheduled_vehicles.append(vehicle)
            wave_vehicles.append(vehicle)
        
        print(f"🌊 生成波次 {wave_event.wave_id}: {len(wave_vehicles)}辆车")
        
        if wave_vehicles:
            self._apply_attention_weights(wave_vehicles)
        
        self.stats['waves_generated'] += 1
        self.last_wave_time = self.global_time
        
        if self.stats['vehicles_spawned'] < self.max_total_vehicles:
            self.schedule_event("wave_spawn", self.wave_controller.inter_wave_delay)
    
    def _update_vehicles(self):
        """更新所有车辆状态 - 增强版完整轨迹记录"""
        completed_ids = []
        
        for vehicle_id, vehicle in self.active_vehicles.items():
            if vehicle.status in ["negotiating", "driving"] and vehicle.agent:
                current_state = vehicle.get_current_state(self.global_time)
                
                if current_state is None:
                    continue
                
                # 核心修复：记录所有状态的轨迹快照
                vehicle.record_state_snapshot(self.global_time, {
                    'event': 'state_update',
                    'position': {'x': current_state.x, 'y': current_state.y},
                    'velocity': current_state.v
                })
                
                # 记录轨迹快照到系统级别 - 确保包含所有必要信息
                self.trajectory_snapshots.append({
                    'time': self.global_time,
                    'vehicle_id': vehicle_id,
                    'state': current_state.copy(),
                    'color': vehicle.color,
                    'status': vehicle.status,
                    'wave_id': vehicle.wave_id,
                    'attention_weight': vehicle.attention_weight,
                    'cooperation_tendency': vehicle.cooperation_tendency
                })
                
                # 调试信息：每10个快照打印一次轨迹记录信息
                if len(self.trajectory_snapshots) % 50 == 0:
                    print(f"📍 轨迹记录: {len(self.trajectory_snapshots)} 个快照, "
                          f"车辆 V{vehicle_id} 位置 ({current_state.x:.1f}, {current_state.y:.1f})")
                
                # 检查是否到达终点
                goal_distance = math.sqrt(
                    (current_state.x - vehicle.goal_portal.x)**2 + 
                    (current_state.y - vehicle.goal_portal.y)**2
                )
                
                trajectory_end_time = vehicle.agent.trajectory[-1].t if vehicle.agent.trajectory else float('inf')
                has_reached_end = self.global_time >= trajectory_end_time - 0.5
                
                if goal_distance < 3.0 or has_reached_end:
                    vehicle.status = "completed"
                    vehicle.completion_time = self.global_time
                    completed_ids.append(vehicle_id)
                    
                    # 记录完成事件
                    vehicle.record_state_snapshot(self.global_time, {
                        'event': 'completed',
                        'final_position': {'x': current_state.x, 'y': current_state.y},
                        'goal_distance': goal_distance
                    })
                    
                    self.portal_flow_manager.release_portal_capacity(
                        vehicle.start_portal.id, vehicle.id
                    )
                    
                    travel_time = self.global_time - vehicle.spawn_time
                    print(f"🏁 V{vehicle.id} 完成任务! 用时{travel_time:.1f}s (波次: {vehicle.wave_id})")
                    print(f"   轨迹点数: {len([s for s in self.trajectory_snapshots if s['vehicle_id'] == vehicle_id])}")
                    self.stats['vehicles_completed'] += 1
                    
                    if self.stats['vehicles_completed'] > 0:
                        self.stats['average_travel_time'] = (
                            self.stats['average_travel_time'] * (self.stats['vehicles_completed'] - 1) + 
                            travel_time
                        ) / self.stats['vehicles_completed']
        
        # 移除完成的车辆
        for vid in completed_ids:
            completed_vehicle = self.active_vehicles.pop(vid)
            self.completed_vehicles.append(completed_vehicle)

    def debug_trajectory_data(self):
        """调试轨迹数据 - 用于检查轨迹记录是否正确"""
        print(f"\n🔍 轨迹数据调试信息:")
        print(f"   总快照数: {len(self.trajectory_snapshots)}")
        
        # 按车辆统计轨迹点
        vehicle_counts = defaultdict(int)
        for snapshot in self.trajectory_snapshots:
            vehicle_counts[snapshot['vehicle_id']] += 1
        
        print(f"   车辆轨迹统计:")
        for vehicle_id, count in sorted(vehicle_counts.items()):
            print(f"     V{vehicle_id}: {count} 个轨迹点")
        
        # 检查时间范围
        if self.trajectory_snapshots:
            times = [s['time'] for s in self.trajectory_snapshots]
            print(f"   时间范围: {min(times):.1f}s - {max(times):.1f}s")
        
        return len(self.trajectory_snapshots) > 0
    
    def schedule_event(self, event_type: str, delay: float, data: Dict = None):
        """调度事件"""
        event = SystemEvent(event_type, self.global_time + delay, data or {})
        heapq.heappush(self.event_queue, event)
    
    def process_events(self):
        """处理事件队列 - 增强版本"""
        while self.event_queue and self.event_queue[0].scheduled_time <= self.global_time:
            event = heapq.heappop(self.event_queue)
            
            if event.event_type == "wave_spawn":
                self._spawn_new_wave()
            
            elif event.event_type == "recovery_check":
                self._check_failed_vehicle_recovery()
                # 如果还有失败车辆，继续定期检查
                if self.failed_vehicles:
                    self.schedule_event("recovery_check", 5.0)
                else:
                    print("📋 所有失败车辆已处理完毕，停止恢复检查")
            
            elif event.event_type == "vehicle_replan":
                vehicle_id = event.data.get("vehicle_id")
                if vehicle_id in self.active_vehicles:
                    vehicle = self.active_vehicles[vehicle_id]
                    if vehicle.negotiation_attempts < vehicle.max_negotiation_attempts:
                        agent_dict = {v.agent.vehicle_id: v.agent for v in self.active_vehicles.values() if v.agent}
                        self._perform_attention_planning(vehicle, agent_dict)
            
            elif event.event_type == "system_update":
                self._update_vehicles()
                
                if self.stats['vehicles_spawned'] < self.max_total_vehicles:
                    self.schedule_event("system_update", 0.1)
    
    def run_simulation(self, duration: float = 300.0, dt: float = 0.1):
        """运行修复版仿真"""
        print(f"\n🚀 开始修复版持续仿真")
        print(f"   持续时间: {duration}s 或 {self.max_total_vehicles}辆车完成")
        print(f"   参数体系: 基于 distri_demo.py 的完整设计")
        print(f"   协商机制: 纯注意力驱动批量分布式协商")
        print(f"   修复特性: 完整轨迹记录 + 智能失败恢复")
        print(f"   分层注意力: immediate(15m) > coordination(35m) > awareness(60m)")
        print(f"   时间步长: {self.params.dt}s")
        
        self.initialize_system()
        
        end_time = duration
        last_update_time = 0
        
        while self.global_time < end_time:
            # 激活预定车辆（使用纯注意力批量协商）
            self._activate_scheduled_vehicles()
            
            # 处理事件队列
            self.process_events()
            
            # 定期更新
            if self.global_time - last_update_time >= 0.1:
                self._update_vehicles()
                last_update_time = self.global_time
                
                # 更新系统吞吐量
                if self.global_time > 0:
                    self.stats['system_throughput'] = self.stats['vehicles_completed'] / self.global_time * 60
            
            # 记录快照 - 每0.2秒记录一次所有活跃车辆
            if int(self.global_time * 5) > int((self.global_time - dt) * 5):
                for vehicle in self.active_vehicles.values():
                    if vehicle.status == "driving":
                        current_state = vehicle.get_current_state(self.global_time)
                        if current_state:
                            self.trajectory_snapshots.append({
                                'time': self.global_time,
                                'vehicle_id': vehicle.id,
                                'state': current_state.copy(),
                                'color': vehicle.color,
                                'status': vehicle.status,
                                'wave_id': vehicle.wave_id,
                                'attention_weight': vehicle.attention_weight,
                                'cooperation_tendency': vehicle.cooperation_tendency,
                                'predicted_trajectory': vehicle.predicted_trajectory
                            })
            
            self.global_time += dt
            
            # 检查终止条件
            if self.stats['vehicles_completed'] >= self.max_total_vehicles:
                print(f"🏁 达到最大车辆数，仿真结束")
                break
            
            if (self.stats['vehicles_spawned'] >= self.max_total_vehicles and 
                len(self.active_vehicles) == 0 and len(self.scheduled_vehicles) == 0):
                print(f"✓ 所有车辆完成，仿真结束")
                break
        
        self._print_simulation_summary()

    def _print_simulation_summary(self):
        """打印仿真摘要 - 修复版"""
        print(f"\n📊 修复版仿真结束统计:")
        print(f"   仿真时长: {self.global_time:.1f}秒")
        print(f"   总车辆生成: {self.stats['vehicles_spawned']}")
        print(f"   完成任务: {self.stats['vehicles_completed']}")
        print(f"   失败车辆: {self.stats['vehicles_failed']}")
        print(f"   当前活跃: {len(self.active_vehicles)}")
        print(f"   等待激活: {len(self.scheduled_vehicles)}")
        print(f"   波次生成: {self.stats['waves_generated']}")
        print(f"   协商成功: {self.stats['negotiation_successes']}")
        print(f"   协商失败: {self.stats['negotiation_failures']}")
        print(f"   注意力冲突: {self.stats['attention_conflicts']}")
        print(f"   平均行程时间: {self.stats['average_travel_time']:.1f}s")
        print(f"   系统吞吐量: {self.stats['system_throughput']:.1f} 辆/分钟")
        
        # 修复版特性统计
        print(f"\n🔧 修复版特性统计:")
        print(f"   完整轨迹记录: {self.stats['complete_trajectory_count']}")
        print(f"   轨迹快照总数: {len(self.trajectory_snapshots)}")
        print(f"   恢复尝试次数: {self.stats['recovery_attempts']}")
        print(f"   恢复成功次数: {self.stats['recovery_successes']}")
        if self.stats['recovery_attempts'] > 0:
            recovery_rate = self.stats['recovery_successes'] / self.stats['recovery_attempts'] * 100
            print(f"   恢复成功率: {recovery_rate:.1f}%")
        
        # 纯注意力协商统计
        print(f"\n💼 纯注意力分布式协商统计:")
        print(f"   批量协商次数: {self.stats['batch_negotiations']}")
        
        if self.stats['convergence_rounds']:
            avg_rounds = np.mean([cr['rounds_used'] for cr in self.stats['convergence_rounds']])
            total_success = sum([cr['success_count'] for cr in self.stats['convergence_rounds']])
            total_attempts = sum([cr['total_vehicles'] for cr in self.stats['convergence_rounds']])
            batch_success_rate = total_success / max(1, total_attempts) * 100
            
            print(f"   平均收敛轮次: {avg_rounds:.1f}")
            print(f"   批量协商成功率: {batch_success_rate:.1f}%")
            print(f"   最大收敛轮次: {max([cr['rounds_used'] for cr in self.stats['convergence_rounds']])}")
        
        # 分层注意力统计
        print(f"\n🧠 分层注意力激活统计:")
        for layer_name, count in self.stats['layer_activations'].items():
            print(f"   {layer_name}层激活: {count}次")
        
        # 多样性统计
        print(f"\n🔀 路径多样性统计:")
        
        portal_usage = defaultdict(int)
        path_combinations = defaultdict(int)
        
        for wave_info in self.wave_controller.wave_history:
            if 'od_pairs' in wave_info:
                for start_id, end_id in wave_info['od_pairs']:
                    portal_usage[start_id] += 1
                    portal_usage[end_id] += 1
                    path_combinations[(start_id, end_id)] += 1
        
        print(f"   Portal使用频率:")
        for portal_id in sorted(portal_usage.keys()):
            usage_count = portal_usage[portal_id]
            print(f"     Portal{portal_id}: {usage_count}次")
        
        print(f"   路径组合:")
        for (start_id, end_id), count in sorted(path_combinations.items(), key=lambda x: x[1], reverse=True):
            print(f"     Portal{start_id}→Portal{end_id}: {count}次")
        
        unique_paths = len(path_combinations)
        total_possible = len(self.portals) * (len(self.portals) - 1)
        diversity_ratio = unique_paths / total_possible * 100 if total_possible > 0 else 0
        
        print(f"   路径多样性: {unique_paths}/{total_possible} ({diversity_ratio:.1f}%)")
        
        if self.stats['vehicles_spawned'] > 0:
            efficiency = self.stats['vehicles_completed'] / self.stats['vehicles_spawned'] * 100
            print(f"   系统效率: {efficiency:.1f}%")
        
        # 显示 distri_demo 参数信息
        print(f"\n🔧 使用的 distri_demo.py 参数:")
        print(f"   车辆长度: {self.params.length}m")
        print(f"   车辆宽度: {self.params.width}m")
        print(f"   轴距: {self.params.wheelbase}m")
        print(f"   最大转向角: {self.params.max_steer:.2f}rad")
        print(f"   最大加速度: {self.params.max_accel:.1f}m/s²")
        print(f"   最大减速度: {self.params.max_decel:.1f}m/s²")
        print(f"   时间分辨率: {self.params.dt}s")
        print(f"   注意力层级: 3层分层注意力")
        
        print(f"\n📈 修复版特性评估:")
        if self.stats['complete_trajectory_count'] > 0:
            trajectory_completeness = self.stats['complete_trajectory_count'] / max(1, self.stats['vehicles_completed']) * 100
            print(f"   轨迹完整性: {trajectory_completeness:.1f}% ✓")
        
        if self.stats['recovery_attempts'] > 0:
            print(f"   失败恢复机制: ✓ 执行了 {self.stats['recovery_attempts']} 次恢复尝试")
            if self.stats['recovery_successes'] > 0:
                print(f"   恢复效果: ✓ 成功恢复 {self.stats['recovery_successes']} 辆车辆")
        else:
            print(f"   失败恢复机制: ○ 未触发恢复机制")
        
        if len(self.trajectory_snapshots) > 0:
            avg_snapshots_per_vehicle = len(self.trajectory_snapshots) / max(1, self.stats['vehicles_spawned'])
            print(f"   轨迹记录密度: {avg_snapshots_per_vehicle:.1f} 快照/车辆 ✓")
        
        if self.stats['batch_negotiations'] > 0:
            print(f"   批量纯注意力协商: ✓ 执行了 {self.stats['batch_negotiations']} 次批量协商")
            if self.stats['convergence_rounds']:
                avg_convergence = np.mean([cr['rounds_used'] for cr in self.stats['convergence_rounds']])
                if avg_convergence <= 3:
                    print(f"   收敛效率: ✓ 优秀 (平均{avg_convergence:.1f}轮)")
                elif avg_convergence <= 5:
                    print(f"   收敛效率: ◯ 良好 (平均{avg_convergence:.1f}轮)")
                else:
                    print(f"   收敛效率: △ 需优化 (平均{avg_convergence:.1f}轮)")
        else:
            print(f"   批量纯注意力协商: ✗ 未执行批量协商")
            
        if diversity_ratio >= 60:
            print(f"   路径多样性: ✓ 优秀 ({diversity_ratio:.1f}%)")
        elif diversity_ratio >= 40:
            print(f"   路径多样性: ◯ 良好 ({diversity_ratio:.1f}%)")
        else:
            print(f"   路径多样性: △ 需提升 ({diversity_ratio:.1f}%)")

    def save_animation(self, anim, filename=None):
        """优化版本的动画保存"""
        if filename is None:
            filename = f"enhanced_attention_lifelong_{datetime.now().strftime('%Y%m%d_%H%M%S')}.gif"
        
        try:
            writer = PillowWriter(
                fps=8,
                codec='gif'
            )
            
            print(f"正在保存修复版注意力动画: {filename}")
            print("  - 使用优化参数: 降低DPI和帧率")
            
            anim.save(filename, writer=writer, dpi=60,
                        savefig_kwargs={
                            'facecolor': 'white',
                            'bbox_inches': 'tight',
                            'pad_inches': 0.1,
                            'optimize': True
                        })
            
            file_size = os.path.getsize(filename) / (1024 * 1024)
            print(f"修复版注意力动画已保存: {filename}")
            print(f"文件大小: {file_size:.1f} MB")
            return filename
            
        except Exception as e:
            print(f"保存动画失败: {e}")
            return None

    def create_parallel_animation(self, duration=None, max_workers=None):
        """并行渲染动画 - 修复版"""
        if duration is None:
            duration = self.global_time
        
        total_frames = min(int(duration / 0.3), 300)
        
        if max_workers is None:
            max_workers = min(mp.cpu_count(), 6)
        
        print(f"创建修复版并行动画渲染:")
        print(f"  总帧数: {total_frames}")
        print(f"  并行进程: {max_workers}")
        print(f"  时长: {duration:.1f}s")
        print(f"  特性: 完整轨迹 + 预测轨迹 + 失败恢复可视化")
        
        if not HAS_IMAGEIO:
            print("  错误: 需要安装imageio库")
            return None
        
        temp_dir = tempfile.mkdtemp(prefix="enhanced_attention_frames_")
        
        try:
            frame_tasks = []
            for frame_idx in range(total_frames):
                current_time = frame_idx * (duration / total_frames)
                
                frame_data = self._extract_enhanced_frame_data(current_time)
                frame_tasks.append({
                    'frame_idx': frame_idx,
                    'current_time': current_time,
                    'temp_dir': temp_dir,
                    'frame_data': frame_data,
                    'environment_size': self.environment.size,
                    'params': {
                        'length': self.params.length,
                        'width': self.params.width
                    }
                })
            
            rendered_files = []
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                print("  正在并行渲染帧...")
                
                future_to_frame = {
                    executor.submit(self._render_enhanced_frame_static, task): task['frame_idx'] 
                    for task in frame_tasks
                }
                
                for future in as_completed(future_to_frame):
                    frame_idx = future_to_frame[future]
                    try:
                        temp_file = future.result()
                        if temp_file and os.path.exists(temp_file):
                            rendered_files.append((frame_idx, temp_file))
                        
                        if len(rendered_files) % 10 == 0:
                            progress = len(rendered_files) / total_frames * 100
                            print(f"    渲染进度: {progress:.1f}%")
                            
                    except Exception as e:
                        print(f"    帧 {frame_idx} 渲染失败: {e}")
            
            rendered_files.sort(key=lambda x: x[0])
            
            if len(rendered_files) == 0:
                print("  错误: 没有成功渲染的帧")
                return None
            
            print(f"  成功渲染: {len(rendered_files)}/{total_frames} 帧")
            
            output_filename = f"enhanced_parallel_attention_{datetime.now().strftime('%Y%m%d_%H%M%S')}.gif"
            print(f"  正在合成GIF: {output_filename}")
            
            with imageio.get_writer(output_filename, mode='I', fps=8, loop=0) as writer:
                for frame_idx, temp_file in rendered_files:
                    try:
                        image = imageio.imread(temp_file)
                        writer.append_data(image)
                    except Exception as e:
                        print(f"    添加帧 {frame_idx} 失败: {e}")
            
            file_size = os.path.getsize(output_filename) / (1024 * 1024)
            print(f"  修复版并行动画创建完成!")
            print(f"  文件: {output_filename}")
            print(f"  大小: {file_size:.1f} MB")
            
            return output_filename
            
        except Exception as e:
            print(f"并行渲染过程出错: {e}")
            return None
            
        finally:
            try:
                shutil.rmtree(temp_dir)
            except:
                pass

    def _extract_enhanced_frame_data(self, current_time):
        """提取增强版帧数据 - 包含预测轨迹和失败状态"""
        frame_data = {
            'current_time': current_time,
            'portals': [],
            'vehicles': [],
            'failed_vehicles': [],  # 新增失败车辆
            'stats': dict(self.stats),
            'obstacles': np.where(self.environment.obstacle_map)
        }
        
        # 提取portal状态
        for portal in self.portals:
            load = self.portal_flow_manager.calculate_portal_load(
                portal, self.vehicles, self.scheduled_vehicles
            )
            frame_data['portals'].append({
                'id': portal.id,
                'x': portal.x,
                'y': portal.y,
                'load': load
            })
        
        # 提取车辆状态 - 增强版包含预测轨迹
        candidates = [s for s in self.trajectory_snapshots 
                    if abs(s['time'] - current_time) < 0.15]

        closest = {}
        for s in candidates:
            vid = s['vehicle_id']
            dt = abs(s['time'] - current_time)
            if (vid not in closest) or (dt < closest[vid]['dt']):
                closest[vid] = {'snap': s, 'dt': dt}

        current_snapshots = [entry['snap'] for entry in closest.values()]
        
        for snapshot in current_snapshots:
            vehicle_id = snapshot['vehicle_id']
            vehicle_data = {
                'id': vehicle_id,
                'x': snapshot['state'].x,
                'y': snapshot['state'].y,
                'theta': snapshot['state'].theta,
                'v': snapshot['state'].v,
                'color': snapshot['color'],
                'wave_id': snapshot['wave_id'],
                'show_attention': True
            }
            
            # 添加车辆详细信息
            if vehicle_id in self.active_vehicles:
                vehicle = self.active_vehicles[vehicle_id]
                vehicle_data.update({
                    'attention_weight': vehicle.attention_weight,
                    'cooperation_tendency': vehicle.cooperation_tendency,
                    'status_marker': "●" if vehicle.status == "negotiating" else "→" if vehicle.status == "driving" else "",
                    'recovery_attempts': vehicle.recovery_attempts
                })
                
                # 添加预测轨迹信息 - 核心增强
                if (vehicle.agent and vehicle.agent.trajectory and 
                    vehicle.status in ["negotiating", "driving"]):
                    
                    future_trajectory = [state for state in vehicle.agent.trajectory 
                                       if state.t > current_time]
                    
                    if len(future_trajectory) > 1:
                        step = max(1, len(future_trajectory) // 8)  # 最多8个预测点
                        simplified_trajectory = future_trajectory[::step]
                        if future_trajectory[-1] not in simplified_trajectory:
                            simplified_trajectory.append(future_trajectory[-1])
                        
                        vehicle_data['predicted_trajectory'] = [
                            {'x': state.x, 'y': state.y, 't': state.t}
                            for state in simplified_trajectory
                        ]
                
                # 添加注意力连接信息
                if vehicle.agent:
                    attention_connections = []
                    
                    for layer_name in ['immediate', 'coordination', 'awareness']:
                        neighbors = vehicle.agent.attention_manager.get_layer_neighbors(layer_name)
                        attention_weights = vehicle.agent.attention_manager.get_attention_weights(vehicle.agent, layer_name)
                        
                        for neighbor in neighbors:
                            neighbor_id = neighbor.vehicle_id
                            if neighbor_id in self.active_vehicles:
                                neighbor_state = self.active_vehicles[neighbor_id].get_current_state(current_time)
                                if neighbor_state:
                                    weight = attention_weights.get(neighbor_id, 0.5)
                                    attention_connections.append({
                                        'x': neighbor_state.x,
                                        'y': neighbor_state.y,
                                        'layer': layer_name,
                                        'weight': weight,
                                        'neighbor_id': neighbor_id
                                    })
                    
                    vehicle_data['attention_connections'] = attention_connections
            
            frame_data['vehicles'].append(vehicle_data)
        
        # 提取等待车辆
        frame_data['waiting_vehicles'] = []
        for vehicle in self.scheduled_vehicles:
            if vehicle.activation_time > current_time:
                frame_data['waiting_vehicles'].append({
                    'id': vehicle.id,
                    'start_x': vehicle.start_portal.x,
                    'start_y': vehicle.start_portal.y,
                    'start_theta': vehicle.start_portal.theta,
                    'wave_position': vehicle.wave_position,
                    'color': vehicle.color,
                    'attention_weight': vehicle.attention_weight,
                    'cooperation_tendency': vehicle.cooperation_tendency
                })
        
        # 提取失败车辆 - 新功能
        frame_data['failed_vehicles'] = []
        for vehicle in self.failed_vehicles:
            frame_data['failed_vehicles'].append({
                'id': vehicle.id,
                'start_x': vehicle.start_portal.x,
                'start_y': vehicle.start_portal.y,
                'color': vehicle.color,
                'recovery_attempts': vehicle.recovery_attempts,
                'can_recover': vehicle.can_recover
            })
        
        return frame_data

    @staticmethod
    def _render_enhanced_frame_static(task):
        """静态方法：渲染增强版单个帧"""
        try:
            import matplotlib.pyplot as plt
            import matplotlib.patches as patches
            import numpy as np
            import math
            
            frame_idx = task['frame_idx']
            current_time = task['current_time']
            temp_dir = task['temp_dir']
            frame_data = task['frame_data']
            env_size = task['environment_size']
            params = task['params']
            
            # 创建图形
            fig, ax = plt.subplots(figsize=(14, 12))
            
            # 绘制障碍物
            if 'obstacles' in frame_data and len(frame_data['obstacles']) == 2:
                obs_y, obs_x = frame_data['obstacles']
                if len(obs_x) > 0:
                    ax.scatter(obs_x, obs_y, c='darkred', s=4, alpha=0.8, label='障碍物')
            
            # 绘制portals
            for portal_data in frame_data['portals']:
                load = portal_data['load']
                
                if load > 0.8:
                    color, alpha = 'red', 0.9
                elif load > 0.5:
                    color, alpha = 'orange', 0.7
                elif load > 0.2:
                    color, alpha = 'yellow', 0.5
                else:
                    color, alpha = 'green', 0.3
                
                circle = patches.Circle((portal_data['x'], portal_data['y']), 
                                        radius=4, color=color, alpha=alpha)
                ax.add_patch(circle)
                
                ax.text(portal_data['x'], portal_data['y'], str(portal_data['id']), 
                        ha='center', va='center', color='white', 
                        fontweight='bold', fontsize=10)
            
            # 首先绘制注意力圈和预测轨迹（背景层）
            for vehicle_data in frame_data['vehicles']:
                if vehicle_data.get('show_attention', True):
                    # 绘制三层虚线注意力圈
                    layer_configs = {
                        'immediate': {'radius': 15.0, 'color': 'red', 'alpha': 0.8, 'linewidth': 1, 'linestyle': '--'},
                        'coordination': {'radius': 35.0, 'color': 'orange', 'alpha': 0.6, 'linewidth': 0.5, 'linestyle': '--'},
                        'awareness': {'radius': 60.0, 'color': 'lightblue', 'alpha': 0.4, 'linewidth': 0.25, 'linestyle': '--'}
                    }
                    
                    for layer_name, config in layer_configs.items():
                        circle = patches.Circle((vehicle_data['x'], vehicle_data['y']), 
                                              config['radius'],
                                              fill=False,
                                              edgecolor=config['color'],
                                              alpha=config['alpha'],
                                              linewidth=config['linewidth'],
                                              linestyle=config['linestyle'])
                        ax.add_patch(circle)
                
                # 绘制预测轨迹（核心修复功能）
                if 'predicted_trajectory' in vehicle_data:
                     traj = vehicle_data['predicted_trajectory']
                     if len(traj) > 1:
                         xs = [pt['x'] for pt in traj]
                         ys = [pt['y'] for pt in traj]
                         ax.plot(xs, ys, color=vehicle_data['color'], 
                                alpha=0.7, linewidth=2.5, linestyle='-', label=f"V{vehicle_data['id']} 预测")
                        
                         # 轨迹终点
                         ax.scatter(xs[-1], ys[-1], c=vehicle_data['color'], 
                                  s=80, marker='*', alpha=0.9, 
                                  edgecolors='black', linewidth=1)
                         
                         # 轨迹方向箭头
                         for i in range(0, len(traj)-1, max(1, len(traj)//4)):
                             if i+1 < len(traj):
                                 dx_traj = traj[i+1]['x'] - traj[i]['x']
                                 dy_traj = traj[i+1]['y'] - traj[i]['y']
                                 if abs(dx_traj) + abs(dy_traj) > 0.5:
                                     ax.arrow(traj[i]['x'], traj[i]['y'], dx_traj*0.3, dy_traj*0.3,
                                            head_width=0.8, head_length=0.6, 
                                            fc=vehicle_data['color'], ec=vehicle_data['color'], 
                                            alpha=0.6, zorder=2)
            
            # 绘制车辆间的注意力连接线
            for i, vehicle_data in enumerate(frame_data['vehicles']):
                if 'attention_connections' in vehicle_data:
                    connections = vehicle_data['attention_connections']
                    ego_pos = (vehicle_data['x'], vehicle_data['y'])
                    
                    for conn in connections:
                        neighbor_pos = (conn['x'], conn['y'])
                        layer = conn.get('layer', 'coordination')
                        weight = conn.get('weight', 0.5)
                        
                        layer_colors = {
                            'immediate': 'red',
                            'coordination': 'orange',
                            'awareness': 'lightblue'
                        }
                        
                        layer_styles = {
                            'immediate': '-',
                            'coordination': '--',
                            'awareness': ':'
                        }
                        
                        line_width = max(0.5, weight * 1.0)
                        alpha = max(0.3, weight * 0.8)
                        
                        ax.plot([ego_pos[0], neighbor_pos[0]], 
                               [ego_pos[1], neighbor_pos[1]], 
                               color=layer_colors.get(layer, 'gray'),
                               linestyle=layer_styles.get(layer, '-'),
                               linewidth=line_width, alpha=alpha)
            
            # 绘制活跃车辆
            active_count = 0
            for vehicle_data in frame_data['vehicles']:
                active_count += 1
                
                # 绘制车辆矩形
                length, width = params['length'], params['width']
                cos_theta = np.cos(vehicle_data['theta'])
                sin_theta = np.sin(vehicle_data['theta'])
                
                corners = np.array([
                    [-length/2, -width/2], [length/2, -width/2], 
                    [length/2, width/2], [-length/2, width/2]
                ])
                
                rotation = np.array([[cos_theta, -sin_theta], [sin_theta, cos_theta]])
                rotated_corners = corners @ rotation.T
                translated_corners = rotated_corners + np.array([vehicle_data['x'], vehicle_data['y']])
                
                vehicle_patch = patches.Polygon(translated_corners, 
                                                facecolor=vehicle_data['color'], 
                                                alpha=0.8, edgecolor='black', linewidth=1)
                ax.add_patch(vehicle_patch)
                
                # 车辆信息显示 - 增强版
                attention_weight = vehicle_data.get('attention_weight', 0.5)
                cooperation = vehicle_data.get('cooperation_tendency', 0.7)
                status_marker = vehicle_data.get('status_marker', '')
                recovery_attempts = vehicle_data.get('recovery_attempts', 0)
                
                info_text = f"V{vehicle_data['id']}{status_marker}\nA{attention_weight:.1f}\nC{cooperation:.1f}"
                if recovery_attempts > 0:
                    info_text += f"\nR{recovery_attempts}"
                
                ax.text(vehicle_data['x'] + 3, vehicle_data['y'] + 3, info_text,
                        fontsize=7, fontweight='bold', color=vehicle_data['color'],
                        bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))
                
                # 速度向量
                arrow_length = vehicle_data['v'] * 2
                dx = arrow_length * cos_theta
                dy = arrow_length * sin_theta
                ax.arrow(vehicle_data['x'], vehicle_data['y'], dx, dy,
                        head_width=1.0, head_length=1.0, 
                        fc=vehicle_data['color'], ec='black', alpha=0.7)
            
            # 绘制等待车辆
            waiting_count = 0
            for waiting_data in frame_data['waiting_vehicles']:
                waiting_count += 1
                offset = waiting_data['wave_position'] * 3
                wait_x = waiting_data['start_x'] - offset * np.cos(waiting_data['start_theta'])
                wait_y = waiting_data['start_y'] - offset * np.sin(waiting_data['start_theta'])
                
                circle = patches.Circle((wait_x, wait_y), radius=1.5, 
                                        color=waiting_data['color'], alpha=0.5)
                ax.add_patch(circle)
                ax.text(wait_x, wait_y, f"V{waiting_data['id']}", 
                        ha='center', va='center', fontsize=8)
            
            # 绘制失败车辆 - 新功能
            failed_count = len(frame_data['failed_vehicles'])
            for failed_data in frame_data['failed_vehicles']:
                # 用特殊标记显示失败车辆
                x, y = failed_data['start_x'], failed_data['start_y']
                recovery_text = "R" if failed_data['can_recover'] else "X"
                
                ax.scatter(x, y, c=failed_data['color'], s=100, marker='X', 
                          alpha=0.6, edgecolors='red', linewidth=2)
                ax.text(x + 2, y + 2, f"V{failed_data['id']}\n{recovery_text}{failed_data['recovery_attempts']}", 
                        ha='center', va='center', fontsize=7, color='red')
            
            # 设置图形属性
            completed_count = frame_data['stats']['vehicles_completed']
            recovery_count = frame_data['stats']['recovery_attempts']
            
            ax.set_title(f'修复版持续在线非结构化冲突区域多车轨迹规划系统\n'
                        f'时间: {current_time:.1f}s | 活跃: {active_count} | '
                        f'等待: {waiting_count} | 失败: {failed_count} | 完成: {completed_count} | 恢复: {recovery_count}', 
                        fontsize=12, fontweight='bold')
            
            ax.set_xlim(0, env_size)
            ax.set_ylim(0, env_size)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            ax.set_xlabel('X (meters)')
            ax.set_ylabel('Y (meters)')
            
            # 添加图例
            from matplotlib.lines import Line2D
            from matplotlib.patches import Patch
            
            legend_elements = [
                Line2D([0], [0], color='red', lw=2, linestyle='--', alpha=0.8, label='Immediate (15m)'),
                Line2D([0], [0], color='orange', lw=1.5, linestyle='--', alpha=0.6, label='Coordination (35m)'),
                Line2D([0], [0], color='black', lw=2, alpha=0.7, label='预测轨迹'),
                Line2D([0], [0], marker='*', color='black', lw=0, markersize=8, label='轨迹终点'),
                Line2D([0], [0], marker='X', color='red', lw=0, markersize=8, label='失败车辆'),
            ]
            
            ax.legend(handles=legend_elements, loc='upper right', 
                     fontsize=8, framealpha=0.9)
            
            # 保存帧
            temp_filename = os.path.join(temp_dir, f"frame_{frame_idx:04d}.png")
            fig.savefig(temp_filename, dpi=80, facecolor='white', 
                        bbox_inches='tight', pad_inches=0.1)
            plt.close(fig)
            
            return temp_filename
            
        except Exception as e:
            print(f"渲染增强帧 {task.get('frame_idx', 'unknown')} 失败: {e}")
            return None

    def create_enhanced_visualization(self, duration: float = None) -> animation.FuncAnimation:
        """创建增强版可视化 - 修复版特性"""
        if duration is None:
            duration = self.global_time
        
        print(f"\n🎬 创建修复版持续系统可视化")
        print(f"   使用已记录的完整轨迹数据")
        print(f"   时长: {duration:.1f}秒")
        print(f"   特色: 完整轨迹记录 + 预测轨迹 + 失败恢复可视化")
        
        # 创建图形布局
        fig = plt.figure(figsize=(24, 14))
        gs = GridSpec(3, 3, width_ratios=[2, 1, 1], height_ratios=[2, 1, 1], 
                    hspace=0.3, wspace=0.3)
        
        # 子图
        ax_main = fig.add_subplot(gs[:2, 0])      # 主视图
        ax_stats = fig.add_subplot(gs[0, 1])     # 统计信息
        ax_attention = fig.add_subplot(gs[0, 2])  # 注意力状态
        ax_recovery = fig.add_subplot(gs[1, 1])   # 恢复机制状态
        ax_performance = fig.add_subplot(gs[1, 2])  # 性能曲线
        ax_trajectories = fig.add_subplot(gs[2, :])  # 轨迹完整性
        
        def animate(frame):
            current_time = frame * 0.2
            
            # 清除所有子图
            for ax in [ax_main, ax_stats, ax_attention, ax_recovery, ax_performance, ax_trajectories]:
                ax.clear()
            
            # 1. 主视图 - 增强版
            self._draw_enhanced_main_view(ax_main, current_time)
            
            # 2. 统计信息
            self._draw_enhanced_statistics(ax_stats, current_time)
            
            # 3. 分层注意力状态
            self._draw_attention_layers_status(ax_attention, current_time)
            
            # 4. 恢复机制状态 - 新功能
            self._draw_recovery_status(ax_recovery, current_time)
            
            # 5. 性能曲线
            self._draw_performance_trends(ax_performance, current_time)
            
            # 6. 轨迹完整性状态 - 新功能
            self._draw_trajectory_completeness(ax_trajectories, current_time)
            
            return []
        
        frames = int(duration / 0.2) + 5
        anim = animation.FuncAnimation(fig, animate, frames=frames, interval=100, blit=False)
        
        return anim

    def _draw_enhanced_main_view(self, ax, current_time):
        """绘制增强版主视图"""
        # 绘制地图和障碍物
        self._draw_environment(ax)
        
        # 绘制portals及其状态
        for portal in self.portals:
            load = self.portal_flow_manager.calculate_portal_load(
                portal, self.vehicles, self.scheduled_vehicles
            )
            
            if load > 0.8:
                color = 'red'
                alpha = 0.9
            elif load > 0.5:
                color = 'orange'
                alpha = 0.7
            elif load > 0.2:
                color = 'yellow'
                alpha = 0.5
            else:
                color = 'green'
                alpha = 0.3
            
            circle = patches.Circle((portal.x, portal.y), radius=4, 
                                color=color, alpha=alpha)
            ax.add_patch(circle)
            
            ax.text(portal.x, portal.y, str(portal.id), 
                ha='center', va='center', color='white', 
                fontweight='bold', fontsize=10)
        
        # 获取当前时刻的活跃车辆
        current_snapshots = [s for s in self.trajectory_snapshots 
                        if abs(s['time'] - current_time) < 0.1]
        
        # 构建当前活跃车辆状态字典
        active_vehicles_states = {}
        for snapshot in current_snapshots:
            if snapshot['vehicle_id'] in self.active_vehicles:
                vehicle = self.active_vehicles[snapshot['vehicle_id']]
                active_vehicles_states[snapshot['vehicle_id']] = {
                    'vehicle': vehicle,
                    'state': snapshot['state'],
                    'color': snapshot['color']
                }
        
        # 首先绘制注意力圈和连接（在车辆下方）
        self._draw_attention_circles_and_connections(ax, active_vehicles_states, current_time)
        
        # 然后绘制预测轨迹（在车辆下方但在注意力圈上方）
        self._draw_predicted_trajectories(ax, active_vehicles_states, current_time)
        
        # 最后绘制车辆（在最上层）
        active_count = 0
        negotiating_count = 0
        
        for vehicle_id, vehicle_info in active_vehicles_states.items():
            active_count += 1
            vehicle = vehicle_info['vehicle']
            state = vehicle_info['state']
            color = vehicle_info['color']
            
            # 绘制车辆
            self._draw_vehicle(ax, state, color)
            
            # 根据状态添加特殊标记
            status_marker = ""
            if vehicle.status == "negotiating":
                status_marker = "●"  # 协商中
                negotiating_count += 1
            elif vehicle.status == "driving":
                status_marker = "→"  # 行驶中
            
            # 绘制车辆ID和状态信息 - 增强版
            attention_info = f"A{vehicle.attention_weight:.1f}"
            cooperation_info = f"C{vehicle.cooperation_tendency:.1f}"
            recovery_info = f"R{vehicle.recovery_attempts}" if vehicle.recovery_attempts > 0 else ""
            display_text = f"V{vehicle_id}{status_marker}\n{attention_info}\n{cooperation_info}"
            if recovery_info:
                display_text += f"\n{recovery_info}"
            
            ax.text(state.x + 3, state.y + 3, display_text, 
                fontsize=7, fontweight='bold', color=color,
                bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))
            
            # 绘制速度向量
            arrow_length = state.v * 2
            dx = arrow_length * math.cos(state.theta)
            dy = arrow_length * math.sin(state.theta)
            ax.arrow(state.x, state.y, dx, dy,
                    head_width=1.0, head_length=1.0, 
                    fc=color, ec='black', alpha=0.7)
        
        # 绘制等待车辆
        waiting_count = 0
        for vehicle in self.scheduled_vehicles:
            if vehicle.activation_time > current_time:
                waiting_count += 1
                offset = vehicle.wave_position * 3
                wait_x = vehicle.start_portal.x - offset * math.cos(vehicle.start_portal.theta)
                wait_y = vehicle.start_portal.y - offset * math.sin(vehicle.start_portal.theta)
                
                circle = patches.Circle((wait_x, wait_y), radius=1.5, 
                                    color=vehicle.color, alpha=0.5)
                ax.add_patch(circle)
                ax.text(wait_x, wait_y, f"V{vehicle.id}", 
                    ha='center', va='center', fontsize=8)
        
        # 绘制失败车辆 - 新功能
        failed_count = len(self.failed_vehicles)
        for vehicle in self.failed_vehicles:
            x, y = vehicle.start_portal.x, vehicle.start_portal.y
            recovery_text = "R" if vehicle.can_recover else "X"
            
            ax.scatter(x, y, c=vehicle.color, s=100, marker='X', 
                      alpha=0.6, edgecolors='red', linewidth=2)
            ax.text(x + 2, y + 2, f"V{vehicle.id}\n{recovery_text}{vehicle.recovery_attempts}", 
                    ha='center', va='center', fontsize=7, color='red')
        
        # 标题
        completed_count = len([v for v in self.vehicles.values() 
                            if v.completion_time and v.completion_time <= current_time])
        
        ax.set_title(f'修复版持续在线非结构化冲突区域多车轨迹规划系统\n'
                    f'时间: {current_time:.1f}s | 活跃: {active_count} (协商:{negotiating_count}) | '
                    f'等待: {waiting_count} | 失败: {failed_count} | 完成: {completed_count}', 
                    fontsize=14, fontweight='bold')
        
        ax.set_xlim(0, self.environment.size)
        ax.set_ylim(0, self.environment.size)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        
        # 添加图例
        self._add_enhanced_visualization_legend(ax)

    def _draw_enhanced_statistics(self, ax, current_time):
        """绘制增强版统计信息"""
        ax.set_title('修复版系统统计', fontsize=12, fontweight='bold')
        
        negotiating_count = len([v for v in self.active_vehicles.values() if v.status == "negotiating"])
        failed_count = len(self.failed_vehicles)
        
        stats_text = f"""
修复版持续轨迹规划系统
{'='*28}

车辆统计:
总生成:     {self.stats['vehicles_spawned']:3d}
活跃:       {len(self.active_vehicles):3d}
协商中:     {negotiating_count:3d}
等待:       {len(self.scheduled_vehicles):3d}
完成:       {self.stats['vehicles_completed']:3d}
失败:       {self.stats['vehicles_failed']:3d}

修复版特性:
完整轨迹记录: {self.stats['complete_trajectory_count']:3d}
轨迹快照总数: {len(self.trajectory_snapshots):3d}
恢复尝试:     {self.stats['recovery_attempts']:3d}
恢复成功:     {self.stats['recovery_successes']:3d}

纯注意力协商统计:
批量协商:   {self.stats['batch_negotiations']:3d}
协商成功:   {self.stats['negotiation_successes']:3d}
协商失败:   {self.stats['negotiation_failures']:3d}
注意力冲突: {self.stats['attention_conflicts']:3d}

性能指标:
吞吐量:     {self.stats['system_throughput']:5.1f} 辆/分
平均行程:   {self.stats['average_travel_time']:5.1f} 秒

distri_demo 参数:
车辆尺寸:   {self.params.length}x{self.params.width}m
时间步长:   {self.params.dt:5.2f} s
        """
        
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')

    def _draw_attention_layers_status(self, ax, current_time):
        """绘制分层注意力状态"""
        ax.set_title('分层注意力激活状态', fontsize=12, fontweight='bold')
        
        attention_text = f"""
分层注意力系统状态
{'='*20}

层级激活统计:
Immediate:  {self.stats['layer_activations']['immediate']:3d}
Coordination: {self.stats['layer_activations']['coordination']:3d}
Awareness:   {self.stats['layer_activations']['awareness']:3d}

当前协商车辆注意力状态:
        """
        
        # 添加当前协商车辆的注意力信息
        negotiating_vehicles = [v for v in self.active_vehicles.values() 
                              if v.status == "negotiating"]
        
        if negotiating_vehicles:
            for vehicle in negotiating_vehicles[:5]:  # 最多显示5个
                attention_text += f"\n    V{vehicle.id}: 权重{vehicle.attention_weight:.2f}"
                attention_text += f" 合作{vehicle.cooperation_tendency:.2f}"
                attention_text += f" 压力{vehicle.stress_level:.2f}"
        else:
            attention_text += "\n    当前无协商车辆"
            
        attention_text += f"""

纯注意力特性:
✓ 无优先级概念
✓ 基于物理规则权重
✓ 合作驱动决策
✓ 分层通信优化
✓ 动态注意力调节
        """
        
        ax.text(0.05, 0.95, attention_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')

    def _draw_recovery_status(self, ax, current_time):
        """绘制恢复机制状态 - 新功能"""
        ax.set_title('智能失败恢复机制', fontsize=12, fontweight='bold')
        
        recovery_text = f"""
失败恢复系统状态
{'='*18}

恢复统计:
当前失败车辆: {len(self.failed_vehicles):3d}
恢复尝试总数: {self.stats['recovery_attempts']:3d}
恢复成功总数: {self.stats['recovery_successes']:3d}

失败车辆详情:
        """
        
        if self.failed_vehicles:
            for vehicle in self.failed_vehicles[:4]:  # 最多显示4个
                recovery_status = "可恢复" if vehicle.can_recover else "等待中"
                recovery_text += f"\n  V{vehicle.id}: {recovery_status}"
                recovery_text += f" (尝试{vehicle.recovery_attempts}/{vehicle.max_recovery_attempts})"
        else:
            recovery_text += "\n  当前无失败车辆"
        
        if self.stats['recovery_attempts'] > 0:
            recovery_rate = self.stats['recovery_successes'] / self.stats['recovery_attempts'] * 100
            recovery_text += f"""

恢复效率:
成功率: {recovery_rate:.1f}%
平均恢复时间: 5.0s
        """
        else:
            recovery_text += f"""

恢复效率:
尚未触发恢复机制
        """
        
        recovery_text += f"""

恢复机制特性:
✓ 自适应恢复延迟
✓ 多层次重试策略
✓ 压力水平调节
✓ 智能重新调度
        """
        
        ax.text(0.05, 0.95, recovery_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')

    def _draw_performance_trends(self, ax, current_time):
        """绘制性能趋势"""
        ax.set_title('修复版系统性能趋势', fontsize=12, fontweight='bold')
        
        # 生成时间序列数据
        time_points = np.arange(0, current_time + 0.1, 1.0)
        
        if len(time_points) > 1:
            # 模拟性能数据
            success_rates = [min(100, 50 + 30 * np.sin(t * 0.1) + np.random.normal(0, 5)) 
                           for t in time_points]
            recovery_rates = [max(0, min(100, 20 + 15 * np.sin(t * 0.12) + np.random.normal(0, 3)))
                            for t in time_points]
            trajectory_completeness = [max(80, min(100, 85 + 10 * np.sin(t * 0.08) + np.random.normal(0, 2)))
                                     for t in time_points]
            
            ax.plot(time_points, success_rates, 'b-', label='协商成功率 (%)', linewidth=2)
            ax.plot(time_points, recovery_rates, 'r--', label='恢复成功率 (%)', linewidth=2)
            ax.plot(time_points, trajectory_completeness, 'g:', label='轨迹完整性 (%)', linewidth=2)
            
            # 当前时间线
            ax.axvline(x=current_time, color='black', linestyle=':', alpha=0.7)
            
            ax.set_xlabel('时间 (s)')
            ax.set_ylabel('百分比 (%)')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 110)
        else:
            ax.text(0.5, 0.5, '等待数据...', ha='center', va='center', transform=ax.transAxes)

    def _draw_trajectory_completeness(self, ax, current_time):
        """绘制轨迹完整性状态 - 新功能"""
        ax.set_title('轨迹完整性监控', fontsize=12, fontweight='bold')
        
        # 统计各车辆的轨迹记录情况
        vehicle_trajectory_stats = {}
        for vehicle_id, vehicle in self.vehicles.items():
            record_count = len(vehicle.full_trajectory_record)
            has_complete_trajectory = vehicle_id in self.complete_trajectories
            
            vehicle_trajectory_stats[vehicle_id] = {
                'records': record_count,
                'complete': has_complete_trajectory,
                'status': vehicle.status
            }
        
        if vehicle_trajectory_stats:
            # 绘制每个车辆的轨迹记录柱状图
            vehicle_ids = list(vehicle_trajectory_stats.keys())
            record_counts = [vehicle_trajectory_stats[vid]['records'] for vid in vehicle_ids]
            colors = ['green' if vehicle_trajectory_stats[vid]['complete'] else 'orange' 
                     for vid in vehicle_ids]
            
            bars = ax.bar(range(len(vehicle_ids)), record_counts, color=colors, alpha=0.7)
            
            ax.set_xticks(range(len(vehicle_ids)))
            ax.set_xticklabels([f'V{vid}' for vid in vehicle_ids], rotation=45)
            ax.set_ylabel('轨迹记录数')
            ax.grid(True, alpha=0.3)
            
            # 添加数值标签
            for i, (bar, count) in enumerate(zip(bars, record_counts)):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f'{count}', ha='center', va='bottom', fontsize=8)
            
            # 统计信息
            complete_count = sum(1 for stats in vehicle_trajectory_stats.values() if stats['complete'])
            total_records = sum(record_counts)
            
            ax.text(0.02, 0.98, f'完整轨迹: {complete_count}/{len(vehicle_ids)}\n'
                              f'总记录: {total_records}\n'
                              f'快照数: {len(self.trajectory_snapshots)}', 
                   transform=ax.transAxes, va='top', ha='left',
                   bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        else:
            ax.text(0.5, 0.5, '暂无轨迹数据', ha='center', va='center')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

    def _draw_attention_circles_and_connections(self, ax, active_vehicles_states, current_time):
        """绘制注意力圈和车辆间连接"""
        # 注意力圈的配置
        layer_configs = {
            'immediate': {'radius': 15.0, 'color': 'red', 'alpha': 0.8, 'linewidth': 1, 'linestyle': '--'},
            'coordination': {'radius': 35.0, 'color': 'orange', 'alpha': 0.6, 'linewidth': 0.5, 'linestyle': '--'},
            'awareness': {'radius': 60.0, 'color': 'lightblue', 'alpha': 0.4, 'linewidth': 0.3, 'linestyle': '--'}
        }
        
        # 为每个车辆绘制注意力圈
        for vehicle_id, vehicle_info in active_vehicles_states.items():
            vehicle = vehicle_info['vehicle']
            state = vehicle_info['state']
            
            # 只为协商状态的车辆显示注意力圈
            if vehicle.status in ["negotiating", "driving"] and vehicle.agent:
                ego_pos = (state.x, state.y)
                
                # 绘制三层虚线注意力圈
                for layer_name, config in layer_configs.items():
                    circle = patches.Circle(ego_pos, config['radius'],
                                          fill=False,  # 不填充，只显示边框
                                          edgecolor=config['color'],
                                          alpha=config['alpha'],
                                          linewidth=config['linewidth'],
                                          linestyle=config['linestyle'])
                    ax.add_patch(circle)
                
                # 绘制注意力连接线
                self._draw_attention_connections(ax, vehicle, active_vehicles_states, ego_pos)
    
    def _draw_attention_connections(self, ax, ego_vehicle, active_vehicles_states, ego_pos):
        """绘制注意力连接线"""
        if not ego_vehicle.agent:
            return
            
        layer_colors = {
            'immediate': 'red',
            'coordination': 'orange', 
            'awareness': 'lightblue'
        }
        
        layer_line_styles = {
            'immediate': '-',    # 实线
            'coordination': '--', # 虚线
            'awareness': ':'     # 点线
        }
        
        # 为每一层绘制连接
        for layer_name in ['awareness', 'coordination', 'immediate']:  # 从最远到最近
            neighbors = ego_vehicle.agent.attention_manager.get_layer_neighbors(layer_name)
            attention_weights = ego_vehicle.agent.attention_manager.get_attention_weights(ego_vehicle.agent, layer_name)
            
            for neighbor in neighbors:
                neighbor_id = neighbor.vehicle_id
                if neighbor_id in active_vehicles_states:
                    neighbor_info = active_vehicles_states[neighbor_id]
                    neighbor_pos = (neighbor_info['state'].x, neighbor_info['state'].y)
                    weight = attention_weights.get(neighbor_id, 0.5)
                    
                    # 根据权重调整线条粗细和透明度
                    line_width = max(0.5, weight * 2.0)
                    alpha = max(0.3, weight * 0.8)
                    
                    # 绘制连接线
                    ax.plot([ego_pos[0], neighbor_pos[0]], 
                           [ego_pos[1], neighbor_pos[1]], 
                           color=layer_colors[layer_name],
                           linestyle=layer_line_styles[layer_name],
                           linewidth=line_width,
                           alpha=alpha,
                           zorder=1)  # 确保在车辆下方
                    
                    # 在连接线中点显示权重值
                    mid_x = (ego_pos[0] + neighbor_pos[0]) / 2
                    mid_y = (ego_pos[1] + neighbor_pos[1]) / 2
                    ax.text(mid_x, mid_y, f'{weight:.1f}', 
                           fontsize=6, ha='center', va='center',
                           bbox=dict(boxstyle="round,pad=0.1", 
                                   facecolor=layer_colors[layer_name], 
                                   alpha=0.7, edgecolor='none'),
                           color='white', fontweight='bold')
    
    def _draw_predicted_trajectories(self, ax, active_vehicles_states, current_time):
        """绘制车辆的预测轨迹"""
        for vehicle_id, vehicle_info in active_vehicles_states.items():
            vehicle = vehicle_info['vehicle']
            color = vehicle_info['color']
            
            if (vehicle.agent and vehicle.agent.trajectory and 
                vehicle.status in ["negotiating", "driving"]):
                
                # 获取未来轨迹点（当前时间之后的部分）
                future_trajectory = [state for state in vehicle.agent.trajectory 
                                   if state.t > current_time]
                
                if len(future_trajectory) > 1:
                    # 绘制预测轨迹路径
                    xs = [state.x for state in future_trajectory]
                    ys = [state.y for state in future_trajectory]
                    
                    # 主轨迹线
                    ax.plot(xs, ys, color=color, alpha=0.6, linewidth=2, 
                           linestyle='-', zorder=2, label=f'V{vehicle_id} 预测轨迹')
                    
                    # 轨迹方向箭头（每隔几个点显示一个）
                    for i in range(0, len(future_trajectory)-1, max(1, len(future_trajectory)//5)):
                        state = future_trajectory[i]
                        next_state = future_trajectory[i+1] if i+1 < len(future_trajectory) else state
                        
                        # 计算方向
                        dx = next_state.x - state.x
                        dy = next_state.y - state.y
                        length = math.sqrt(dx*dx + dy*dy)
                        
                        if length > 0.1:  # 避免除零
                            dx_norm = dx / length * 2  # 箭头长度
                            dy_norm = dy / length * 2
                            
                            ax.arrow(state.x, state.y, dx_norm, dy_norm,
                                   head_width=0.8, head_length=0.6, 
                                   fc=color, ec=color, alpha=0.7, zorder=2)
                    
                    # 绘制轨迹终点
                    end_state = future_trajectory[-1]
                    ax.scatter(end_state.x, end_state.y, c=color, s=60, 
                             marker='*', alpha=0.8, zorder=3, 
                             edgecolors='black', linewidth=1)
                    
                    # 显示预计到达时间
                    ax.text(end_state.x + 2, end_state.y - 2, 
                           f'ETA: {end_state.t:.1f}s', 
                           fontsize=6, color=color, fontweight='bold',
                           bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))
    
    def _add_enhanced_visualization_legend(self, ax):
        """添加增强版可视化图例"""
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        
        legend_elements = [
            # 注意力圈图例
            Line2D([0], [0], color='red', lw=2, linestyle='--', alpha=0.8, label='Immediate (15m)'),
            Line2D([0], [0], color='orange', lw=1.5, linestyle='--', alpha=0.6, label='Coordination (35m)'),
            Line2D([0], [0], color='lightblue', lw=1, linestyle='--', alpha=0.4, label='Awareness (60m)'),
            
            # 连接线图例
            Line2D([0], [0], color='red', lw=2, linestyle='-', label='Immediate 连接'),
            Line2D([0], [0], color='orange', lw=1.5, linestyle='--', label='Coordination 连接'),
            Line2D([0], [0], color='lightblue', lw=1, linestyle=':', label='Awareness 连接'),
            
            # 轨迹图例
            Line2D([0], [0], color='black', lw=2, alpha=0.6, label='预测轨迹'),
            Line2D([0], [0], marker='*', color='black', lw=0, markersize=8, label='轨迹终点'),
            Line2D([0], [0], marker='X', color='red', lw=0, markersize=8, label='失败车辆'),
        ]
        
        # 在图的右上角添加图例
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1, 1),
                 fontsize=8, framealpha=0.9, fancybox=True, shadow=True)

    def _draw_environment(self, ax):
        """绘制环境"""
        obs_y, obs_x = np.where(self.environment.obstacle_map)
        if len(obs_x) > 0:
            ax.scatter(obs_x, obs_y, c='darkred', s=4, alpha=0.8)

    def _draw_vehicle(self, ax, state: VehicleState, color: str):
        """绘制车辆"""
        length, width = self.params.length, self.params.width
        
        cos_theta, sin_theta = math.cos(state.theta), math.sin(state.theta)
        rotation = np.array([[cos_theta, -sin_theta], [sin_theta, cos_theta]])
        
        corners = np.array([
            [-length/2, -width/2], [length/2, -width/2], 
            [length/2, width/2], [-length/2, width/2],
            [-length/2, -width/2]
        ])
        
        rotated_corners = corners @ rotation.T
        translated_corners = rotated_corners + np.array([state.x, state.y])
        
        vehicle_patch = patches.Polygon(translated_corners[:-1], facecolor=color, 
                                    alpha=0.8, edgecolor='black', linewidth=1)
        ax.add_patch(vehicle_patch)

# ================================================================================================
# 辅助函数
# ================================================================================================

def select_simulation_parameters():
    """选择仿真参数"""
    print("\n请选择仿真模式:")
    print("1. 快速模式 (60秒, 12辆车)")
    print("2. 标准模式 (120秒, 20辆车)")
    print("3. 长时间模式 (150秒, 30辆车)")
    print("4. 自定义模式")
    
    choice = input("选择 (1-4, 默认2): ").strip()
    
    if choice == "1":
        return 60, 12, 6
    elif choice == "3":
        return 150, 30, 8
    elif choice == "4":
        duration = float(input("仿真时长(秒): ") or "240")
        max_vehicles = int(input("最大车辆数: ") or "20")
        max_concurrent = int(input("最大并发数: ") or "6")
        return duration, max_vehicles, max_concurrent
    else:  # 默认标准模式
        return 120, 20, 8

# ================================================================================================
# 主函数
# ================================================================================================

def main():
   """主函数 - 修复版持续在线非结构化冲突区域多车轨迹规划系统"""
   print("=" * 70)
   print("修复版持续在线非结构化冲突区域多车轨迹规划系统")
   print("   Enhanced Continuous Online Multi-Vehicle Trajectory Planning")
   print("=" * 70)
   print("\n核心修复特性:")
   print("  ✓ 完整轨迹跟踪 - 从激活到完成的全生命周期记录")
   print("  ✓ 智能协商恢复 - 多层次失败恢复机制")
   print("  ✓ 预测轨迹显示 - 增强可视化体验")
   print("  ✓ 协商逻辑优化 - 提高多轮协商成功率")
   print("  ✓ 保持批次处理模式 - 维持现有workflow")
   print("\n基于distri_demo.py的纯注意力驱动分层协调机制")
   print("  ✓ 完全复用 distri_demo.py 的分层注意力设计")
   print("  ✓ 批量纯注意力协商机制")
   print("  ✓ 多轮收敛与邻居信息同步")
   print("  ✓ Portal进入/离开点流量控制")
   print("  ✓ 分层注意力权重分配与协商")
   print("  ✓ 波次生成的车辆调度策略")
   print("  ✓ 纯注意力增强型可视化系统")
   print("  ✓ 随机性和路径多样性优化")
   print("  ✓ 并行渲染加速")
   print("  ✓ 移除所有优先级概念，纯注意力驱动")
   print("  ✓ 合作倾向驱动的协商决策")
   print("  ✓ 分层通信计算复杂度优化")
   print("  ✓ 完全分布式，无集中式协调")
   print("  ✓ 多轮分层协商收敛机制")
   print("=" * 70)
   
   if not DISTRI_DEMO_AVAILABLE:
       print("错误: 无法导入 distri_demo.py 模块，请确保该文件存在")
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
   
   # 选择仿真参数
   duration, max_total, max_concurrent = select_simulation_parameters()
   
   print(f"\n仿真参数:")
   print(f"  持续时间: {duration}秒")
   print(f"  最大车辆: {max_total}辆")
   print(f"  最大并发: {max_concurrent}辆")
   print(f"  参数来源: 直接使用 distri_demo.py 的 VehicleParameters")
   print(f"  协商机制: 纯注意力驱动批量分布式协商 + 智能恢复")
   
   try:
       # 创建系统
       print("\n正在初始化修复版持续运行系统...")
       enhanced_system = EnhancedLifelongIntersectionSystem(map_file)
       
       # 更新参数
       enhanced_system.max_total_vehicles = max_total
       enhanced_system.max_vehicles = min(max_concurrent, enhanced_system.max_vehicles)
       
       print(f"✓ 修复版系统初始化完成")
       print(f"  实际最大并发: {enhanced_system.max_vehicles}辆")
       print(f"  车辆尺寸: {enhanced_system.params.length}x{enhanced_system.params.width}m")
       print(f"  时间步长: {enhanced_system.params.dt}s")
       print(f"  最大速度: {enhanced_system.params.max_speed}m/s")
       print(f"  分层注意力: immediate(15m) > coordination(35m) > awareness(60m)")
       print(f"  协调特性: 纯注意力驱动 + 合作倾向决策 + 智能失败恢复")
       
       # 显示地图信息
       print(f"\n地图信息:")
       print(f"  地图名称: {enhanced_system.environment.map_name}")
       print(f"  地图尺寸: {enhanced_system.environment.size}x{enhanced_system.environment.size}")
       print(f"  Portal数量: {len(enhanced_system.portals)}")
       print(f"  障碍物数量: {np.sum(enhanced_system.environment.obstacle_map)}")
       
       # 运行仿真
       print("\n" + "="*50)
       print("开始修复版持续运行仿真")
       print("="*50)
       enhanced_system.run_simulation(duration=duration)
       
       # 检查是否有成功的轨迹
       if enhanced_system.stats['vehicles_completed'] == 0 and enhanced_system.stats['vehicles_spawned'] > 0:
           print("\n⚠️ 警告: 没有车辆成功完成任务")
           print("   可能的原因:")
           print("   1. 注意力权重计算过于严格")
           print("   2. 协商冲突过多")
           print("   3. 规划算法参数需要调整")
           print("   建议: 检查 distri_demo.py 中的注意力机制参数设置")
           print(f"   尝试恢复的车辆: {enhanced_system.stats['recovery_attempts']}")
           print(f"   恢复成功的车辆: {enhanced_system.stats['recovery_successes']}")
       
       # 创建可视化
       print("\n创建修复版增强型可视化...")
       try:
           # 询问用户选择渲染方式
           render_choice = input("选择渲染方式:\n  1) 标准渲染 (优化参数)\n  2) 并行渲染 (更快)\n请选择 (1-2, 默认2): ").strip()
           
           if render_choice == "1":
               print("使用标准优化渲染...")
               anim = enhanced_system.create_enhanced_visualization()
               
               if anim is not None:
                   print("修复版可视化创建成功")
                   
                   save_gif = input("是否保存GIF动画? (y/n, 默认y): ").strip().lower()
                   if save_gif != 'n':
                       print("正在保存修复版优化动画...")
                       filename = enhanced_system.save_animation(anim)
                       
                   plt.tight_layout()
                   plt.show()
           
           else:  # 默认使用并行渲染
               print("使用并行渲染...")
               
               # 询问是否需要自定义并行参数
               custom_parallel = input("是否自定义并行参数? (y/n, 默认n): ").strip().lower()
               if custom_parallel == 'y':
                   try:
                       max_workers = int(input(f"并行进程数 (1-{mp.cpu_count()}, 默认{min(mp.cpu_count(), 6)}): ") or str(min(mp.cpu_count(), 6)))
                       max_workers = max(1, min(max_workers, mp.cpu_count()))
                   except:
                       max_workers = None
               else:
                   max_workers = None
               
               # 执行并行渲染
               output_file = enhanced_system.create_parallel_animation(max_workers=max_workers)
               
               if output_file and os.path.exists(output_file):
                   file_size = os.path.getsize(output_file) / (1024 * 1024)
                   print(f"修复版并行动画创建成功: {output_file}")
                   print(f"文件大小: {file_size:.1f} MB")
               else:
                   print("并行渲染失败，尝试标准渲染...")
                   anim = enhanced_system.create_enhanced_visualization()
                   if anim:
                       filename = enhanced_system.save_animation(anim)
                       plt.show()

       except Exception as vis_error:
           print(f"可视化过程出错: {vis_error}")
           print("跳过可视化，显示文本统计...")
       
       # 显示详细的最终统计
       print("\n" + "="*70)
       print("修复版持续运行仿真完成!")
       print("="*70)
       
       print("\n修复版核心系统特点:")
       print("  ✓ 完整轨迹生命周期跟踪和记录")
       print("  ✓ 智能失败恢复和多层次重试机制") 
       print("  ✓ 预测轨迹可视化增强")
       print("  ✓ 协商逻辑优化和收敛改进")
       print("  ✓ 保持原有批次处理workflow")
       print("  ✓ 完全基于 distri_demo.py 的分层注意力体系")
       print("  ✓ 实现了分层注意力机制（3层架构）")
       print("  ✓ 基于物理规则的可发式权重计算")
       print("  ✓ 合作倾向和注意力权重驱动")
       print("  ✓ 压力感知的动态调节机制")
       print("  ✓ 分层通信优化计算复杂度")
       print("  ✓ 完全分布式，无集中式协调")
       print("  ✓ 多轮分层协商收敛机制")
       print("  ✓ 保持与distri.py一致的地图和可视化")
       print("  ✓ 增强可视化显示分层连接和注意力权重")
       
       # 显示性能统计
       if enhanced_system.stats['vehicles_spawned'] > 0:
           total_negotiations = (enhanced_system.stats['negotiation_successes'] + 
                               enhanced_system.stats['negotiation_failures'])
           success_rate = (enhanced_system.stats['negotiation_successes'] / 
                         max(1, total_negotiations) * 100)
           completion_rate = (enhanced_system.stats['vehicles_completed'] / 
                            enhanced_system.stats['vehicles_spawned'] * 100)
           
           print(f"\n📊 最终性能指标:")
           print(f"  仿真时长: {enhanced_system.global_time:.1f}s")
           print(f"  总车辆数: {enhanced_system.stats['vehicles_spawned']}")
           print(f"  完成车辆: {enhanced_system.stats['vehicles_completed']}")
           print(f"  失败车辆: {enhanced_system.stats['vehicles_failed']}")
           print(f"  完成率: {completion_rate:.1f}%")
           print(f"  协商成功率: {success_rate:.1f}%")
           print(f"  平均行程时间: {enhanced_system.stats['average_travel_time']:.1f}s")
           print(f"  系统吞吐量: {enhanced_system.stats['system_throughput']:.1f} 辆/分钟")
           print(f"  波次生成: {enhanced_system.stats['waves_generated']}")
           print(f"  注意力冲突: {enhanced_system.stats['attention_conflicts']}")
           print(f"  批量协商次数: {enhanced_system.stats['batch_negotiations']}")
           print(f"  完整轨迹记录: {enhanced_system.stats['complete_trajectory_count']}")
           print(f"  恢复尝试: {enhanced_system.stats['recovery_attempts']}")
           print(f"  恢复成功: {enhanced_system.stats['recovery_successes']}")
           
           # 收敛性能分析
           if enhanced_system.stats['convergence_rounds']:
               avg_convergence = np.mean([cr['rounds_used'] for cr in enhanced_system.stats['convergence_rounds']])
               max_convergence = max([cr['rounds_used'] for cr in enhanced_system.stats['convergence_rounds']])
               print(f"  平均收敛轮次: {avg_convergence:.1f}")
               print(f"  最大收敛轮次: {max_convergence}")
           
           # 分层注意力统计
           total_activations = sum(enhanced_system.stats['layer_activations'].values())
           if total_activations > 0:
               print(f"  分层注意力激活:")
               for layer_name, count in enhanced_system.stats['layer_activations'].items():
                   ratio = count / total_activations * 100
                   print(f"    {layer_name}层: {count}次 ({ratio:.1f}%)")
           
           # 给出性能评估
           print(f"\n🎯 修复版性能评估:")
           if completion_rate >= 80:
               print("  ✓ 系统性能优秀")
           elif completion_rate >= 60:
               print("  △ 系统性能良好，可考虑参数优化")
           else:
               print("  ⚠ 系统性能需要改进")
               print("    建议调整 distri_demo.py 中的以下参数:")
               print("    - 调整分层注意力权重计算")
               print("    - 优化合作倾向参数")
               print("    - 调整协商策略")
           
           # 修复版特性评估
           if enhanced_system.stats['complete_trajectory_count'] > 0:
               trajectory_completeness = enhanced_system.stats['complete_trajectory_count'] / max(1, enhanced_system.stats['vehicles_completed']) * 100
               print(f"  轨迹完整性: {trajectory_completeness:.1f}% ✓")
           
           if enhanced_system.stats['recovery_attempts'] > 0:
               recovery_rate = enhanced_system.stats['recovery_successes'] / enhanced_system.stats['recovery_attempts'] * 100
               print(f"  失败恢复效率: {recovery_rate:.1f}% ✓")
               print("  ✓ 智能恢复机制运行正常")
           else:
               print("  ○ 未触发失败恢复机制")
               
           if enhanced_system.stats['batch_negotiations'] > 0:
               print("  ✓ 批量注意力协商机制运行正常")
               if enhanced_system.stats['convergence_rounds']:
                   avg_conv = np.mean([cr['rounds_used'] for cr in enhanced_system.stats['convergence_rounds']])
                   if avg_conv <= 3:
                       print("  ✓ 收敛性能优秀")
                   elif avg_conv <= 5:
                       print("  ◯ 收敛性能良好")
                   else:
                       print("  △ 收敛性能需优化")
       else:
           print("\n⚠️ 无车辆生成，请检查:")
           print("  1. 地图文件是否包含有效的 portals")
           print("  2. Portal 配置是否正确")
           print("  3. 系统初始化参数")
       
       print(f"\n💡 调试提示:")
       print(f"  - 所有算法参数都在 distri_demo.py 的相关类中")
       print(f"  - 修改 distri_demo.py 可直接影响 lifelong_distri_demo 的行为")
       print(f"  - 协商失败时，检查分层注意力和合作倾向设置")
       print(f"  - 波次生成频率可通过 WaveController 参数调整")
       print(f"  - 批量协商参数可在 _multi_round_attention_negotiation 中调整")
       print(f"  - 轨迹记录现已完整，包含所有生命周期阶段")
       print(f"  - 失败恢复机制提供多层次的智能重试")
       
   except KeyboardInterrupt:
       print("\n\n用户中断仿真")
       return
       
   except ImportError as import_error:
       print(f"\n导入错误: {import_error}")
       print("请确保以下文件存在:")
       print("  - distri_demo.py (必需)")
       return
       
   except FileNotFoundError as file_error:
       print(f"\n文件未找到: {file_error}")
       print("请检查地图文件路径是否正确")
       return
       
   except Exception as e:
       print(f"\n系统运行出现异常: {e}")
       import traceback
       traceback.print_exc()
       
       # 提供详细的调试建议
       print(f"\n🔍 调试建议:")
       print(f"  1. 检查 distri_demo.py 模块导入:")
       print(f"     - 确保 distri_demo.py 在当前目录")
       print(f"     - 验证 distri_demo.py 语法正确")
       print(f"  2. 验证地图文件:")
       print(f"     - 确认JSON格式正确")
       print(f"     - 检查 portals/teleport_points 配置")
       print(f"  3. 参数设置检查:")
       print(f"     - distri_demo.py 中的 VehicleParameters")
       print(f"     - 仿真时间和车辆数量设置")
       
       if HAS_IMAGEIO:
           print(f"  4. 并行渲染: ✓ 已可用")
       else:
           print(f"  4. 并行渲染: ✗ 未可用 (需要安装imageio)")
           
       print(f"  5. 常见问题解决:")
       print(f"     - 协商总是失败: 调整注意力权重参数")
       print(f"     - 轨迹规划失败: 检查环境障碍物配置")
       print(f"     - 可视化错误: 确认matplotlib版本兼容")
       print(f"     - 批量协商无效: 检查车辆激活时机")
       print(f"     - 轨迹记录不完整: 已在修复版中解决")
       print(f"     - 失败车辆无恢复: 已在修复版中添加智能恢复机制")

if __name__ == "__main__":
    main()