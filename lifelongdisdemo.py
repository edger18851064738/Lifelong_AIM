#!/usr/bin/env python3
"""
基于distri_demo的分布式持续运行路口管理系统 (Distributed Lifelong Intersection Management)
基于纯注意力驱动分层协调的持续时间非结构化路口多车轨迹规划系统

核心理念:
- 复用 distri_demo.py 的所有纯分布式分层注意力设计
- 在持续运行框架中包装纯注意力驱动协调能力  
- 保持与 distri_demo.py 完全一致的参数体系

增强版特性:
- 结合分层注意力的分布式协商机制
- 增强邻居信息同步但保持分布式本质
- 批量协商与收敛机制
- 随机性和路径多样性
- 并行渲染加速
- 纯注意力驱动，无优先级概念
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

# ================================================================================================
# 导入纯分布式分层注意力核心组件 - 直接复用 distri_demo.py 的设计
# ================================================================================================

# 分步导入，处理可能不存在的函数
try:
    from distri_demo import (
        # 核心数据结构
        PureDistributedVehicleAgent, PureDistributedCoordinationSystem,
        Environment, VehicleParameters, KinematicModel, VehicleState,
        HierarchicalAttentionManager, PureAttentionCoordinator,
        LayeredNegotiationProtocol, EnhancedHybridAStarPlanner
    )
    print("✓ 成功导入纯分布式分层注意力核心组件")
    DISTRI_DEMO_AVAILABLE = True
    
    # 尝试导入辅助函数（可能不存在）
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

# 可选导入imageio（用于并行渲染）
try:
    import imageio
    HAS_IMAGEIO = True
    print("✓ imageio可用，支持并行GIF渲染")
except ImportError:
    HAS_IMAGEIO = False
    print("⚠ imageio未安装，并行渲染将受限")

# ================================================================================================
# 持续运行专用数据结构
# ================================================================================================

@dataclass
class Portal:
    """路口出入口 - 持续运行系统的核心概念"""
    id: int
    x: float
    y: float
    theta: float = 0.0
    role: str = "general"  # entry, exit, bidirectional
    capacity: int = 3
    current_load: int = 0
    
    def __hash__(self):
        return hash((self.id, self.x, self.y))
    
    def is_available(self) -> bool:
        return self.current_load < self.capacity

@dataclass
class LifelongVehicle:
    """持续运行框架中的车辆实体 - 修复版本"""
    id: int
    start_portal: Portal
    goal_portal: Portal
    agent: Optional[PureDistributedVehicleAgent] = None
    status: str = "waiting"  # waiting, scheduled, observing, negotiating, driving, completed
    spawn_time: float = 0.0
    activation_time: float = 0.0
    completion_time: Optional[float] = None
    color: str = "blue"
    wave_id: Optional[str] = None
    wave_position: int = 0
    
    # 纯注意力驱动协调相关
    attention_weight: float = 0.5  # 替代优先级的注意力权重
    cooperation_tendency: float = 0.7  # 合作倾向
    stress_level: float = 0.0  # 压力水平
    negotiation_attempts: int = 0
    max_negotiation_attempts: int = 8
    observation_deadline: float = 0.0  # 观察期截止时间
    negotiation_round: int = 0  # 当前协商轮次
    
    @property
    def is_active(self) -> bool:
        return self.status in ["observing", "negotiating", "driving"]
    
    @property
    def is_scheduled(self) -> bool:
        return self.status == "scheduled"
    
    # 修复1: 添加current_state属性以兼容distri_demo.py
    @property
    def current_state(self) -> Optional[VehicleState]:
        """获取当前状态 - 兼容distri_demo.py的接口"""
        if self.agent:
            return self.agent.current_state
        return None
    
    # 修复2: 添加vehicle_id属性以兼容distri_demo.py
    @property 
    def vehicle_id(self) -> str:
        """车辆ID - 兼容distri_demo.py的接口"""
        return str(self.id)
    
    def get_current_state(self, current_time: float) -> Optional[VehicleState]:
        """获取当前时刻的状态"""
        if not self.agent or not self.agent.trajectory:
            return self.agent.current_state if self.agent else None
        
        if self.status == "completed" and self.completion_time and current_time > self.completion_time:
            return None
        
        return self.agent.get_current_state(current_time)

@dataclass
class WaveSpawnEvent:
    """波次生成事件"""
    wave_id: str
    spawn_time: float
    od_pairs: List[Tuple[Portal, Portal]]
    attention_assignments: Dict[int, float] = field(default_factory=dict)  # 注意力权重分配

@dataclass
class SystemEvent:
    """系统事件"""
    event_type: str  # wave_spawn, vehicle_activate, system_update, negotiation_timeout, batch_negotiate
    scheduled_time: float
    data: Dict[str, Any] = field(default_factory=dict)
    
    def __lt__(self, other):
        return self.scheduled_time < other.scheduled_time

# ================================================================================================
# 内置辅助函数 - 替代可能缺失的distri_demo函数
# ================================================================================================

def create_scenarios_from_map_data_builtin(map_data: Dict) -> List[Dict]:
    """内置版本：从地图数据创建场景"""
    scenarios = []
    
    if "portals" in map_data and len(map_data["portals"]) >= 2:
        portals = map_data["portals"]
    elif "teleport_points" in map_data and len(map_data["teleport_points"]) >= 2:
        portals = map_data["teleport_points"]
    else:
        print("⚠️ 地图中未找到足够的portal点")
        return scenarios
    
    # 创建简单的测试场景
    for i in range(min(3, len(portals)//2)):  # 最多3个场景
        if i*2+1 < len(portals):
            start_portal = portals[i*2]
            goal_portal = portals[i*2+1]
            
            # 计算初始朝向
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
    print("\n📁 地图文件选择 (内置版本)")
    print("请提供地图文件的完整路径，或输入以下选项:")
    print("1. test - 使用测试地图")
    print("2. 直接输入json文件路径")
    
    user_input = input("请选择: ").strip()
    
    if user_input == "1" or user_input.lower() == "test":
        # 创建简单测试地图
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
        # 尝试在当前目录查找json文件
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
            if i == 50 or j == 50:  # 留出通道
                continue
            test_map["grid"][j][i] = 1
    
    with open(filename, 'w', encoding='utf-8') as f:
        json.dump(test_map, f, indent=2)
    
    print(f"✓ 创建内置测试地图: {filename}")

class PortalFlowManager:
    """Portal 流量管理器 - 直接使用 distri_demo 的参数体系"""
    
    def __init__(self, portals: List[Portal], params: VehicleParameters):
        self.portals = {p.id: p for p in portals}
        self.params = params  # 使用 distri_demo 的参数设计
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
        """计算portal负载 - 使用 distri_demo 的安全距离参数"""
        waiting = len([v for v in vehicles.values() 
                      if v.start_portal.id == portal.id and v.status == "waiting"])
        
        approaching = len([v for v in vehicles.values()
                         if hasattr(v, 'goal_portal') and v.goal_portal.id == portal.id and v.status == "driving"])
        
        scheduled = len([v for v in scheduled_vehicles 
                       if v.start_portal.id == portal.id])
        
        # 负载计算 - 考虑 distri_demo 的安全距离设置
        safety_factor = max(self.params.length, self.params.width) / 10.0  # 简化安全因子计算
        load = (waiting * 1.0 + approaching * 0.5 + scheduled * 0.3) * safety_factor / max(1, portal.capacity)
        portal.current_load = min(1.0, load)
        return portal.current_load
    
    def is_good_flow_direction(self, start: Portal, end: Portal) -> bool:
        """判断是否是好的流向 - 增强版本"""
        start_role = self.portal_roles.get(start.id, "general")
        end_role = self.portal_roles.get(end.id, "general")
        
        # 计算实际几何距离和角度
        dx = end.x - start.x
        dy = end.y - start.y
        distance = (dx**2 + dy**2)**0.5
        
        # 距离过短的路径不推荐（但不完全禁止）
        if distance < 25:
            return random.random() < 0.3  # 30%概率接受短距离路径
        
        # 相同角色的portal（比如都是west_entry）不推荐但允许
        if start_role == end_role and start_role != "general":
            return random.random() < 0.4  # 40%概率接受相同角色
        
        # 优秀的流向组合（提高权重）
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
            return random.random() < 0.9  # 90%概率接受优秀路径
        elif (start_role, end_role) in good_pairs:
            return random.random() < 0.8  # 80%概率接受良好路径
        else:
            return random.random() < 0.6  # 60%概率接受其他路径
    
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
# 波次控制器 - 使用 distri_demo 的调度参数
# ================================================================================================

class WaveController:
    """波次控制器 - 基于 distri_demo 参数的调度策略"""
    
    def __init__(self, params: VehicleParameters):
        self.params = params  # 使用 distri_demo 的参数
        self.current_wave = 0
        self.wave_size = 3
        self.inter_wave_delay = 8.0
        self.intra_wave_delay = self.params.dt * 1.25  # 基于 distri_demo 的时间步长
        self.wave_history = []
        self.adaptive_sizing = True
        
    def should_spawn_new_wave(self, active_count: int, scheduled_count: int, 
                             time_since_last: float, system_load: float) -> bool:
        """判断是否应该生成新波次"""
        # 基于 distri_demo 的最大车辆数考虑
        max_concurrent = max(6, int(10 / max(self.params.length, self.params.width)))  # 简化计算
        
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
        """规划波次 - 增强随机性版本"""
        self.current_wave += 1
        wave_id = f"wave_{self.current_wave}"
        
        # 自适应波次大小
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
        
        # 过滤可用的portal（负载不超过0.8）
        available_starts = [p for p in available_portals 
                           if flow_manager.calculate_portal_load(p, {}, []) < 0.8]
        available_ends = [p for p in available_portals 
                         if flow_manager.calculate_portal_load(p, {}, []) < 0.8]
        
        if len(available_starts) < 2 or len(available_ends) < 2:
            # 如果可用portal太少，放宽条件
            available_starts = available_portals[:max(2, len(available_portals)//2)]
            available_ends = available_portals[:max(2, len(available_portals)//2)]
        
        # 随机选择策略
        max_attempts = effective_wave_size * 3  # 避免无限循环
        attempts = 0
        
        while len(od_pairs) < effective_wave_size and attempts < max_attempts:
            attempts += 1
            
            # 随机选择起点，但考虑负载权重
            start_weights = []
            valid_starts = [p for p in available_starts if p.id not in used_starts]
            
            if not valid_starts:
                break
                
            for p in valid_starts:
                load = flow_manager.calculate_portal_load(p, {}, [])
                # 负载越低，权重越高
                weight = max(0.1, 1.0 - load)
                start_weights.append(weight)
            
            # 加权随机选择起点
            start = random.choices(valid_starts, weights=start_weights)[0]
            used_starts.add(start.id)
            
            # 为起点选择合适的终点
            valid_ends = [p for p in available_ends 
                         if p.id not in used_ends and p.id != start.id]
            
            if not valid_ends:
                used_starts.remove(start.id)  # 回退
                continue
            
            # 混合策略：70%考虑流向优化，30%完全随机
            if random.random() < 0.7:
                # 优先选择好的流向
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
                    # 如果没有好的流向，随机选择
                    end = random.choice(valid_ends)
            else:
                # 30%概率完全随机选择终点
                end = random.choice(valid_ends)
            
            used_ends.add(end.id)
            od_pairs.append((start, end))
            
            print(f"  波次规划: Portal{start.id} → Portal{end.id} "
                  f"(起点负载:{flow_manager.calculate_portal_load(start, {}, []):.2f}, "
                  f"终点负载:{flow_manager.calculate_portal_load(end, {}, []):.2f})")
        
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
            'od_pairs': [(s.id, e.id) for s, e in od_pairs]  # 记录具体路径
        })
        
        return event

# ================================================================================================
# 基于distri_demo的分布式持续运行主系统
# ================================================================================================

class PureAttentionLifelongIntersectionSystem:
    """基于纯注意力驱动的分布式持续运行路口管理系统"""
    
    def __init__(self, map_path: str):
        print(f"🚦 初始化纯注意力驱动持续运行路口系统...")
        
        if not DISTRI_DEMO_AVAILABLE:
            raise ImportError("必须先确保 distri_demo.py 模块可用")
        
        # 加载地图和portals
        self.map_path = map_path
        self.environment, self.portals = self._load_map_from_json(map_path)
        
        # 使用 distri_demo 的参数设计
        self.params = VehicleParameters()
        
        # 持续运行管理器 - 基于 distri_demo 参数
        self.portal_flow_manager = PortalFlowManager(self.portals, self.params)
        self.wave_controller = WaveController(self.params)
        
        # 纯分布式协调系统 - 直接使用 distri_demo 的组件，带兼容性检查
        try:
            self.coordination_system = PureDistributedCoordinationSystem(self.environment, self.params)
            print(f"✓ 成功创建纯分布式协调系统")
        except Exception as e:
            print(f"⚠️ 创建协调系统时出现问题: {e}")
            print("   尝试使用基础Environment创建...")
            try:
                # 备选方案：使用更基础的初始化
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
        
        # 纯注意力协商相关
        self.pending_negotiations: List[LifelongVehicle] = []  # 待协商车辆
        self.negotiation_batches: Dict[str, List[LifelongVehicle]] = {}  # 协商批次
        
        # 调度参数 - 基于 distri_demo 的设计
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
        
        # 性能统计
        self.stats = {
            'vehicles_spawned': 0,
            'vehicles_completed': 0,
            'waves_generated': 0,
            'negotiation_successes': 0,
            'negotiation_failures': 0,
            'attention_conflicts': 0,  # 替代resource_conflicts
            'average_travel_time': 0.0,
            'system_throughput': 0.0,
            'batch_negotiations': 0,  # 批量协商次数
            'convergence_rounds': [],  # 收敛轮次记录
            'layer_activations': defaultdict(int),  # 分层注意力激活统计
        }
        
        # 轨迹记录器
        self.trajectory_snapshots = []
        
        print(f"   地图大小: {self.environment.size}x{self.environment.size}")
        print(f"   Portals: {len(self.portals)}")
        print(f"   最大并发: {self.max_vehicles}辆车")
        print(f"   车辆尺寸: {self.params.length}x{self.params.width}m")
        print(f"   时间步长: {self.params.dt}s")
        print(f"   纯注意力特性: 分层注意力 + 合作驱动协商")
    
    def _load_map_from_json(self, path: str) -> Tuple[Environment, List[Portal]]:
        """修复版本：正确加载portal地图并处理障碍物"""
        print(f"🗺 加载地图: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # 关键修复：直接使用distri_demo.py的Environment及其加载方法
        environment = Environment(size=100)  # 使用默认尺寸
        
        # 调用distri_demo.py中Environment类的完整加载逻辑
        map_data = environment.load_from_json(path)
        
        if map_data is None:
            print("⚠️ 使用备用加载方法")
            # 如果distri_demo的加载失败，手动处理
            if "grid" in data:
                grid = np.array(data["grid"], dtype=np.int8)
                for y in range(min(grid.shape[0], environment.size)):
                    for x in range(min(grid.shape[1], environment.size)):
                        if grid[y, x] == 1:
                            environment.obstacle_map[y, x] = True
        
        # 处理portals（保持原有逻辑）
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
        
        # 验证结果
        obstacle_count = np.sum(environment.obstacle_map)
        print(f"✓ 地图尺寸: {environment.size}x{environment.size}, portals: {len(portals)}, 障碍物: {obstacle_count}")
        
        return environment, portals
    
    def initialize_system(self):
        """初始化系统 - 纯注意力增强随机性版本"""
        print(f"\n🚀 初始化纯注意力驱动持续系统")
        print("=" * 60)
        
        # 随机选择初始车辆数量 (3-5辆)
        initial_count = random.randint(3, 5)
        
        print(f"📊 随机初始化设置:")
        print(f"   初始车辆数: {initial_count}")
        print(f"   可用Portal: {len(self.portals)}个")
        print(f"   协商策略: 纯注意力驱动批量协商")
        
        # 完全随机的初始OD对生成
        initial_od_pairs = self._generate_random_od_pairs(initial_count)
        
        print(f"🔀 随机OD对生成:")
        for i, (start, end) in enumerate(initial_od_pairs):
            distance = ((start.x - end.x)**2 + (start.y - end.y)**2)**0.5
            print(f"   V{i+1}: Portal{start.id}→Portal{end.id} (距离:{distance:.1f}m)")
        
        # 创建初始车辆并加入批量协商
        initial_vehicles = []
        for i, (start, end) in enumerate(initial_od_pairs):
            vehicle = self._create_vehicle(start, end, "initial_wave", i)
            vehicle.activation_time = self.global_time + i * (self.wave_controller.intra_wave_delay * 0.8)
            vehicle.status = "scheduled"
            self.scheduled_vehicles.append(vehicle)
            initial_vehicles.append(vehicle)
        
        # 应用注意力权重分配（替代优先级）
        print("\n🧠 应用纯注意力权重分配...")
        self._apply_attention_weights(initial_vehicles)
        
        # 调度后续事件
        self.schedule_event("wave_spawn", self.wave_interval * random.uniform(0.8, 1.2))
        self.schedule_event("system_update", 0.1)
        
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
            
            # 随机选择起点
            available_starts = [p for p in self.portals if p.id not in used_starts]
            if not available_starts:
                used_starts.clear()  # 重置，允许重复使用
                available_starts = self.portals
            
            start = random.choice(available_starts)
            
            # 随机选择终点（确保不同于起点）
            available_ends = [p for p in self.portals 
                             if p.id != start.id and p.id not in used_ends]
            if not available_ends:
                used_ends.clear()  # 重置
                available_ends = [p for p in self.portals if p.id != start.id]
            
            if not available_ends:
                continue
                
            # 距离筛选：避免过短或过长的路径
            valid_ends = []
            for end in available_ends:
                distance = ((start.x - end.x)**2 + (start.y - end.y)**2)**0.5
                if 20 <= distance <= 120:  # 合理的距离范围
                    valid_ends.append(end)
            
            if not valid_ends:
                valid_ends = available_ends  # 如果没有合适距离的，使用所有可用的
            
            end = random.choice(valid_ends)
            
            # 检查是否已存在相同或相反的路径
            existing_pairs = [(s.id, e.id) for s, e in od_pairs]
            if (start.id, end.id) not in existing_pairs and (end.id, start.id) not in existing_pairs:
                od_pairs.append((start, end))
                used_starts.add(start.id)
                used_ends.add(end.id)
        
        return od_pairs
    
    def _create_vehicle(self, start_portal: Portal, goal_portal: Portal, 
                       wave_id: str, wave_position: int) -> LifelongVehicle:
        """创建车辆 - 使用 distri_demo 的完整参数体系"""
        # 计算初始朝向
        dx = goal_portal.x - start_portal.x
        dy = goal_portal.y - start_portal.y
        initial_theta = math.atan2(dy, dx)
        
        # 创建初始状态 - 使用 distri_demo 的 VehicleState
        initial_state = VehicleState(
            x=start_portal.x,
            y=start_portal.y, 
            theta=initial_theta,
            v=3.0,  # 使用合理的初始速度
            t=self.global_time
        )
        
        # 创建目标状态
        goal_state = VehicleState(
            x=goal_portal.x,
            y=goal_portal.y,
            theta=goal_portal.theta,
            v=2.0,  # 目标速度
            t=self.global_time + 30.0  # 预估时间
        )
        
        # 创建车辆实体
        vehicle = LifelongVehicle(
            id=self.next_vehicle_id,
            start_portal=start_portal,
            goal_portal=goal_portal,
            spawn_time=self.global_time,
            color=self.colors[self.next_vehicle_id % len(self.colors)],
            wave_id=wave_id,
            wave_position=wave_position
        )
        
        # 修复3: 创建纯分布式代理时使用字符串ID，并确保状态同步
        agent = PureDistributedVehicleAgent(
            str(self.next_vehicle_id), self.environment, self.params
        )
        agent.set_task(initial_state, goal_state)
        vehicle.agent = agent
        
        # 修复4: 确保agent的current_state与vehicle保持同步
        agent.current_state = initial_state
        
        # 注册车辆
        self.vehicles[self.next_vehicle_id] = vehicle
        self.stats['vehicles_spawned'] += 1
        
        self.next_vehicle_id += 1
        return vehicle
    
    def _apply_attention_weights(self, vehicles: List[LifelongVehicle]):
        """应用注意力权重分配（替代优先级系统）"""
        print("  使用纯注意力权重分配算法...")
        
        # 为每个车辆分配基础注意力权重
        for i, vehicle in enumerate(vehicles):
            # 基于物理因素的注意力权重计算
            base_attention = 0.5 + 0.3 * random.random()  # 0.5-0.8范围
            
            # 距离因子：距离越远，注意力权重稍高
            distance = ((vehicle.start_portal.x - vehicle.goal_portal.x)**2 + 
                       (vehicle.start_portal.y - vehicle.goal_portal.y)**2)**0.5
            distance_factor = min(1.2, 1.0 + distance / 100.0)
            
            # 合作倾向随机化
            vehicle.cooperation_tendency = 0.6 + 0.3 * random.random()
            
            # 最终注意力权重
            vehicle.attention_weight = min(1.0, base_attention * distance_factor)
            
            # 同步到代理
            if hasattr(vehicle.agent, 'attention_coordinator'):
                vehicle.agent.attention_coordinator.cooperation_tendency = vehicle.cooperation_tendency
        
        # 按注意力权重排序（但不是严格优先级）
        vehicles.sort(key=lambda v: v.attention_weight, reverse=True)
        print(f"  📝 注意力权重分配: {[f'V{v.id}({v.attention_weight:.2f})' for v in vehicles]}")
    
    def _activate_scheduled_vehicles(self):
        """激活预定车辆 - 纯注意力批量协商版本"""
        batch_to_activate = []
        
        # 收集同一时间窗口内需要激活的车辆
        for vehicle in self.scheduled_vehicles[:]:
            if vehicle.activation_time <= self.global_time:
                if len(self.active_vehicles) + len(batch_to_activate) < self.max_vehicles:
                    batch_to_activate.append(vehicle)
                else:
                    # 推迟激活
                    vehicle.activation_time = self.global_time + 1.0
        
        if batch_to_activate:
            # 移除已调度的车辆
            for vehicle in batch_to_activate:
                self.scheduled_vehicles.remove(vehicle)
            
            # 进行批量纯注意力协商
            self._pure_attention_batch_negotiation(batch_to_activate)
    
    def _pure_attention_batch_negotiation(self, new_vehicles: List[LifelongVehicle]):
        """纯注意力驱动批量协商 - 核心创新"""
        batch_id = f"attention_batch_{int(self.global_time)}_{len(new_vehicles)}"
        self.negotiation_batches[batch_id] = new_vehicles.copy()
        self.stats['batch_negotiations'] += 1
        
        print(f"🔄 开始纯注意力驱动批量协商: {batch_id}")
        print(f"   新车辆: {[f'V{v.id}' for v in new_vehicles]}")
        print(f"   现有活跃车辆: {[f'V{v.id}' for v in self.active_vehicles.values()]}")
        
        # 第一步：批量建立分层注意力邻居关系
        for vehicle in new_vehicles:
            vehicle.status = "negotiating"
            self.active_vehicles[vehicle.id] = vehicle
            
            # 预留portal容量
            self.portal_flow_manager.reserve_portal_capacity(
                vehicle.start_portal.id, vehicle.id
            )
            
            # 修复5: 传递正确的参数给coordination_system.add_vehicle
            try:
                # 尝试带attention_weight参数的调用
                self.coordination_system.add_vehicle(
                    str(vehicle.id), vehicle.agent.current_state, vehicle.agent.goal_state, 
                    vehicle.attention_weight
                )
            except TypeError:
                # 如果参数数量不匹配，使用基础调用
                self.coordination_system.add_vehicle(
                    str(vehicle.id), vehicle.agent.current_state, vehicle.agent.goal_state
                )
                # 手动设置注意力权重到agent
                if hasattr(vehicle.agent, 'attention_weight'):
                    vehicle.agent.attention_weight = vehicle.attention_weight
                elif hasattr(vehicle.agent, 'cooperation_tendency'):
                    vehicle.agent.cooperation_tendency = vehicle.cooperation_tendency
        
        # 第二步：建立完整的分层注意力网络
        self._establish_attention_network(new_vehicles)
        
        # 第三步：多轮纯注意力协商直到收敛
        convergence_result = self._multi_round_attention_negotiation(new_vehicles, batch_id)
        
        # 记录收敛统计
        self.stats['convergence_rounds'].append({
            'batch_id': batch_id,
            'rounds_used': convergence_result['rounds_used'],
            'success_count': convergence_result['success_count'],
            'total_vehicles': len(new_vehicles)
        })
        
        print(f"✅ 纯注意力协商完成: {batch_id}, 成功率: {convergence_result['success_count']}/{len(new_vehicles)}")
    
    def _establish_attention_network(self, new_vehicles: List[LifelongVehicle]):
        """建立分层注意力网络 - 修复版本"""
        print(f"  🔗 建立分层注意力网络...")
        
        all_active_vehicles = list(self.active_vehicles.values())
        
        # 修复6: 将LifelongVehicle对象转换为PureDistributedVehicleAgent对象字典
        agent_dict = {}
        for vehicle in all_active_vehicles:
            if vehicle.agent:
                agent_dict[vehicle.agent.vehicle_id] = vehicle.agent
        
        # 为每个新车辆建立与所有相关车辆的分层注意力关系
        for new_vehicle in new_vehicles:
            attention_connections = 0
            
            if new_vehicle.agent:
                # 使用正确的参数调用update_attention_layers
                new_vehicle.agent.attention_manager.update_attention_layers(
                    new_vehicle.agent, agent_dict, self.global_time
                )
                
                # 如果邻居已有轨迹，立即同步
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
            
        # 使用distri_demo原生的邻居信息更新机制
        neighbor_info = neighbor_vehicle.agent.get_neighbor_info()
        
        # 更新分层注意力权重
        neighbor_agent_dict = {neighbor_vehicle.agent.vehicle_id: neighbor_vehicle.agent}
        target_agent.attention_manager.update_attention_layers(
            target_agent, neighbor_agent_dict, self.global_time
        )
    
    def _multi_round_attention_negotiation(self, vehicles: List[LifelongVehicle], 
                                           batch_id: str) -> Dict[str, Any]:
        """多轮分层注意力协商直到收敛"""
        max_negotiation_rounds = 8  # 增加协商轮次
        success_count = 0
        
        for round_num in range(max_negotiation_rounds):
            print(f"    注意力协商轮次 {round_num + 1}/{max_negotiation_rounds}")
            
            round_success = True
            round_results = {}
            negotiating_vehicles = [v for v in vehicles if v.status == "negotiating"]
            
            if not negotiating_vehicles:
                break
            
            # 修复7: 将LifelongVehicle字典转换为agent字典
            agent_dict = {}
            for vehicle in self.active_vehicles.values():
                if vehicle.agent:
                    agent_dict[vehicle.agent.vehicle_id] = vehicle.agent
            
            # 每个车辆独立进行纯注意力规划（保持分布式本质）
            for vehicle in negotiating_vehicles:
                vehicle.negotiation_round = round_num + 1
                
                # 在规划前，更新所有邻居的最新状态信息
                if vehicle.agent:
                    vehicle.agent.attention_manager.update_attention_layers(
                        vehicle.agent, agent_dict, self.global_time
                    )
                
                # 执行纯注意力驱动分布式规划
                planning_success = self._perform_attention_planning(vehicle, agent_dict)
                round_results[vehicle.id] = planning_success
                
                if not planning_success:
                    round_success = False
                    # 增加失败车辆的协商尝试次数
                    vehicle.negotiation_attempts += 1
                    
                    if vehicle.negotiation_attempts >= vehicle.max_negotiation_attempts:
                        print(f"      V{vehicle.id} 达到最大协商次数，移出协商")
                        vehicle.status = "waiting"
                        self.stats['negotiation_failures'] += 1
            
            # 处理规划成功的车辆
            for vehicle in negotiating_vehicles:
                if round_results.get(vehicle.id, False):
                    vehicle.status = "driving"
                    success_count += 1
                    self.stats['negotiation_successes'] += 1
                    
                    # 广播成功车辆的轨迹给所有邻居
                    self._broadcast_attention_trajectory(vehicle)
                    
                    print(f"      V{vehicle.id} 纯注意力规划成功！")
            
            # 如果本轮所有剩余车辆都成功规划，协商收敛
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
            
        # 通知所有其他活跃车辆
        broadcast_count = 0
        agent_dict = {}
        for other_id, other_vehicle in self.active_vehicles.items():
            if (other_id != successful_vehicle.id and 
                other_vehicle.agent):
                
                agent_dict[other_vehicle.agent.vehicle_id] = other_vehicle.agent
                # 更新分层注意力管理器
                other_vehicle.agent.attention_manager.update_attention_layers(
                    other_vehicle.agent, 
                    {successful_vehicle.agent.vehicle_id: successful_vehicle.agent}, 
                    self.global_time
                )
                broadcast_count += 1
        
        print(f"      V{successful_vehicle.id} 注意力轨迹已广播给 {broadcast_count} 个邻居")
    
    def _perform_attention_planning(self, vehicle: LifelongVehicle, agent_dict: Dict) -> bool:
        """执行纯注意力规划 - 修复版本"""
        if not vehicle.agent:
            return False
        
        # 设置注意力权重和合作参数到agent
        if hasattr(vehicle.agent, 'cooperation_tendency'):
            vehicle.agent.cooperation_tendency = vehicle.cooperation_tendency
        if hasattr(vehicle.agent, 'stress_level'):
            vehicle.agent.stress_level = vehicle.stress_level
        if hasattr(vehicle.agent, 'attention_weight'):
            vehicle.agent.attention_weight = vehicle.attention_weight
        
        # 纯注意力驱动轨迹规划 - 适配不同的方法签名
        start_time = time.time()
        try:
            # 尝试使用带参数的方法调用 - 传递正确的agent_dict
            success = vehicle.agent.plan_trajectory_pure_distributed(
                agent_dict, self.global_time
            )
        except TypeError:
            # 如果参数不匹配，尝试其他可能的调用方式
            try:
                success = vehicle.agent.plan_trajectory_pure_distributed(
                    vehicle.attention_weight
                )
            except (TypeError, AttributeError):
                # 如果方法不存在或参数不匹配，尝试基础方法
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
            print(f"🏁 已达到最大车辆数限制")
            return
        
        # 生成波次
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
        
        print(f"🌊 生成波次 {wave_event.wave_id}: {len(wave_vehicles)}辆车")
        
        # 应用注意力权重
        if wave_vehicles:
            self._apply_attention_weights(wave_vehicles)
        
        self.stats['waves_generated'] += 1
        self.last_wave_time = self.global_time
        
        # 调度下一波次
        if self.stats['vehicles_spawned'] < self.max_total_vehicles:
            self.schedule_event("wave_spawn", self.wave_controller.inter_wave_delay)
    
    def _update_vehicles(self):
        """更新所有车辆状态"""
        completed_ids = []
        
        for vehicle_id, vehicle in self.active_vehicles.items():
            if vehicle.status in ["negotiating", "driving"] and vehicle.agent:
                # 获取当前状态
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
                
                trajectory_end_time = vehicle.agent.trajectory[-1].t if vehicle.agent.trajectory else float('inf')
                has_reached_end = self.global_time >= trajectory_end_time - 0.5
                
                if goal_distance < 3.0 or has_reached_end:
                    vehicle.status = "completed"
                    vehicle.completion_time = self.global_time
                    completed_ids.append(vehicle_id)
                    
                    # 释放资源
                    self.portal_flow_manager.release_portal_capacity(
                        vehicle.start_portal.id, vehicle.id
                    )
                    
                    travel_time = self.global_time - vehicle.spawn_time
                    print(f"🏁 V{vehicle.id} 完成任务! 用时{travel_time:.1f}s (波次: {vehicle.wave_id})")
                    self.stats['vehicles_completed'] += 1
                    
                    # 更新平均行程时间
                    if self.stats['vehicles_completed'] > 0:
                        self.stats['average_travel_time'] = (
                            self.stats['average_travel_time'] * (self.stats['vehicles_completed'] - 1) + 
                            travel_time
                        ) / self.stats['vehicles_completed']
        
        # 移除完成的车辆
        for vid in completed_ids:
            completed_vehicle = self.active_vehicles.pop(vid)
            self.completed_vehicles.append(completed_vehicle)
    
    def schedule_event(self, event_type: str, delay: float, data: Dict = None):
        """调度事件"""
        event = SystemEvent(event_type, self.global_time + delay, data or {})
        heapq.heappush(self.event_queue, event)
    
    def process_events(self):
        """处理事件队列"""
        while self.event_queue and self.event_queue[0].scheduled_time <= self.global_time:
            event = heapq.heappop(self.event_queue)
            
            if event.event_type == "wave_spawn":
                self._spawn_new_wave()
            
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
        """运行纯注意力分布式持续仿真"""
        print(f"\n🚀 开始纯注意力驱动分布式持续仿真")
        print(f"   持续时间: {duration}s 或 {self.max_total_vehicles}辆车完成")
        print(f"   参数体系: 基于 distri_demo.py 的完整设计")
        print(f"   协商机制: 纯注意力驱动批量分布式协商")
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
            
            # 记录快照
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
                                'wave_id': vehicle.wave_id
                            })
            
            self.global_time += dt
            
            # 检查终止条件
            if self.stats['vehicles_completed'] >= self.max_total_vehicles:
                print(f"🏁 达到最大车辆数，仿真结束")
                break
            
            # 如果所有车辆都完成且没有新车辆
            if (self.stats['vehicles_spawned'] >= self.max_total_vehicles and 
                len(self.active_vehicles) == 0 and len(self.scheduled_vehicles) == 0):
                print(f"✓ 所有车辆完成，仿真结束")
                break
        
        self._print_simulation_summary()

    def _print_simulation_summary(self):
        """打印仿真摘要 - 纯注意力版本"""
        print(f"\n📊 纯注意力分布式仿真结束统计:")
        print(f"   仿真时长: {self.global_time:.1f}秒")
        print(f"   总车辆生成: {self.stats['vehicles_spawned']}")
        print(f"   完成任务: {self.stats['vehicles_completed']}")
        print(f"   当前活跃: {len(self.active_vehicles)}")
        print(f"   等待激活: {len(self.scheduled_vehicles)}")
        print(f"   波次生成: {self.stats['waves_generated']}")
        print(f"   协商成功: {self.stats['negotiation_successes']}")
        print(f"   协商失败: {self.stats['negotiation_failures']}")
        print(f"   注意力冲突: {self.stats['attention_conflicts']}")
        print(f"   平均行程时间: {self.stats['average_travel_time']:.1f}s")
        print(f"   系统吞吐量: {self.stats['system_throughput']:.1f} 辆/分钟")
        
        # 纯注意力协商统计
        print(f"\n🔄 纯注意力分布式协商统计:")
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
        print(f"\n🔍 分层注意力激活统计:")
        for layer_name, count in self.stats['layer_activations'].items():
            print(f"   {layer_name}层激活: {count}次")
        
        # 多样性统计
        print(f"\n🔀 路径多样性统计:")
        
        # 统计使用过的portal组合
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
        
        print(f"\n📈 纯注意力特性评估:")
        if self.stats['batch_negotiations'] > 0:
            print(f"   批量注意力协商: ✓ 执行了 {self.stats['batch_negotiations']} 次批量协商")
            if self.stats['convergence_rounds']:
                avg_convergence = np.mean([cr['rounds_used'] for cr in self.stats['convergence_rounds']])
                if avg_convergence <= 2:
                    print(f"   收敛效率: ✓ 优秀 (平均{avg_convergence:.1f}轮)")
                elif avg_convergence <= 3:
                    print(f"   收敛效率: ◯ 良好 (平均{avg_convergence:.1f}轮)")
                else:
                    print(f"   收敛效率: △ 需优化 (平均{avg_convergence:.1f}轮)")
        else:
            print(f"   批量注意力协商: ✗ 未执行批量协商")
            
        if diversity_ratio >= 60:
            print(f"   路径多样性: ✓ 优秀 ({diversity_ratio:.1f}%)")
        elif diversity_ratio >= 40:
            print(f"   路径多样性: ◯ 良好 ({diversity_ratio:.1f}%)")
        else:
            print(f"   路径多样性: △ 需提升 ({diversity_ratio:.1f}%)")
        
        # 分层注意力效果评估
        total_activations = sum(self.stats['layer_activations'].values())
        if total_activations > 0:
            immediate_ratio = self.stats['layer_activations']['immediate'] / total_activations
            if immediate_ratio > 0.4:
                print(f"   分层注意力: ✓ immediate层主导 ({immediate_ratio:.1%})")
            else:
                print(f"   分层注意力: ◯ 层级均衡分布")

    def save_animation(self, anim, filename=None):
        """优化版本的动画保存 - 方案1立即优化"""
        if filename is None:
            filename = f"attention_lifelong_{datetime.now().strftime('%Y%m%d_%H%M%S')}.gif"
        
        try:
            # 优化的PillowWriter参数
            writer = PillowWriter(
                fps=8,  # 降低帧率从10到8
                codec='gif'
            )
            
            print(f"正在保存纯注意力动画: {filename}")
            print("  - 使用优化参数: 降低DPI和帧率")
            
            # 关键优化：降低DPI，添加保存参数
            anim.save(filename, writer=writer, dpi=60,  # 从默认100降到60
                        savefig_kwargs={
                            'facecolor': 'white',
                            'bbox_inches': 'tight',
                            'pad_inches': 0.1,
                            'optimize': True  # PIL优化选项
                        })
            
            file_size = os.path.getsize(filename) / (1024 * 1024)
            print(f"纯注意力动画已保存: {filename}")
            print(f"文件大小: {file_size:.1f} MB")
            return filename
            
        except Exception as e:
            print(f"保存动画失败: {e}")
            return None

    def create_parallel_animation(self, duration=None, max_workers=None):
        """并行渲染动画 - 方案2多进程优化"""
        if duration is None:
            duration = self.global_time
        
        # 减少总帧数以平衡质量和速度
        total_frames = min(int(duration / 0.3), 300)  # 0.3s间隔，最多300帧
        
        if max_workers is None:
            max_workers = min(mp.cpu_count(), 6)  # 限制最大进程数
        
        print(f"创建纯注意力并行动画渲染:")
        print(f"  总帧数: {total_frames}")
        print(f"  并行进程: {max_workers}")
        print(f"  时长: {duration:.1f}s")
        
        if not HAS_IMAGEIO:
            print("  错误: 需要安装imageio库")
            return None
        
        # 创建临时目录
        temp_dir = tempfile.mkdtemp(prefix="attention_frames_")
        
        try:
            # 准备帧数据 - 序列化系统状态
            frame_tasks = []
            for frame_idx in range(total_frames):
                current_time = frame_idx * (duration / total_frames)
                
                # 提取当前时刻的关键数据
                frame_data = self._extract_frame_data(current_time)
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
            
            # 并行渲染帧
            rendered_files = []
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                print("  正在并行渲染帧...")
                
                # 提交任务
                future_to_frame = {
                    executor.submit(self._render_single_frame_static, task): task['frame_idx'] 
                    for task in frame_tasks
                }
                
                # 收集结果
                for future in as_completed(future_to_frame):
                    frame_idx = future_to_frame[future]
                    try:
                        temp_file = future.result()
                        if temp_file and os.path.exists(temp_file):
                            rendered_files.append((frame_idx, temp_file))
                        
                        # 显示进度
                        if len(rendered_files) % 10 == 0:
                            progress = len(rendered_files) / total_frames * 100
                            print(f"    渲染进度: {progress:.1f}%")
                            
                    except Exception as e:
                        print(f"    帧 {frame_idx} 渲染失败: {e}")
            
            # 按帧序号排序
            rendered_files.sort(key=lambda x: x[0])
            
            if len(rendered_files) == 0:
                print("  错误: 没有成功渲染的帧")
                return None
            
            print(f"  成功渲染: {len(rendered_files)}/{total_frames} 帧")
            
            # 合成GIF
            output_filename = f"parallel_attention_{datetime.now().strftime('%Y%m%d_%H%M%S')}.gif"
            print(f"  正在合成GIF: {output_filename}")
            
            with imageio.get_writer(output_filename, mode='I', fps=8, loop=0) as writer:
                for frame_idx, temp_file in rendered_files:
                    try:
                        image = imageio.imread(temp_file)
                        writer.append_data(image)
                    except Exception as e:
                        print(f"    添加帧 {frame_idx} 失败: {e}")
            
            file_size = os.path.getsize(output_filename) / (1024 * 1024)
            print(f"  纯注意力并行动画创建完成!")
            print(f"  文件: {output_filename}")
            print(f"  大小: {file_size:.1f} MB")
            
            return output_filename
            
        except Exception as e:
            print(f"并行渲染过程出错: {e}")
            return None
            
        finally:
            # 清理临时文件
            try:
                shutil.rmtree(temp_dir)
            except:
                pass

    def _extract_frame_data(self, current_time):
        """提取指定时刻的帧数据 - 增强版：包含注意力和轨迹信息"""
        frame_data = {
            'current_time': current_time,
            'portals': [],
            'vehicles': [],
            'stats': dict(self.stats),
            'obstacles': np.where(self.environment.obstacle_map)  # 添加障碍物数据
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
        
        # 提取车辆状态 - 增强版：包含注意力和轨迹信息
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
                'show_attention': True  # 启用注意力圈显示
            }
            
            # 添加车辆详细信息（如果车辆仍在活跃状态）
            if vehicle_id in self.active_vehicles:
                vehicle = self.active_vehicles[vehicle_id]
                vehicle_data.update({
                    'attention_weight': vehicle.attention_weight,
                    'cooperation_tendency': vehicle.cooperation_tendency,
                    'status_marker': "◎" if vehicle.status == "negotiating" else "→" if vehicle.status == "driving" else ""
                })
                
                # 添加预测轨迹信息
                if (vehicle.agent and vehicle.agent.trajectory and 
                    vehicle.status in ["negotiating", "driving"]):
                    
                    future_trajectory = [state for state in vehicle.agent.trajectory 
                                       if state.t > current_time]
                    
                    if len(future_trajectory) > 1:
                        # 简化轨迹数据（每隔几个点取一个）
                        step = max(1, len(future_trajectory) // 10)  # 最多10个点
                        simplified_trajectory = future_trajectory[::step]
                        if future_trajectory[-1] not in simplified_trajectory:
                            simplified_trajectory.append(future_trajectory[-1])  # 确保包含终点
                        
                        vehicle_data['predicted_trajectory'] = [
                            {'x': state.x, 'y': state.y, 't': state.t}
                            for state in simplified_trajectory
                        ]
                
                # 添加注意力连接信息
                if vehicle.agent:
                    attention_connections = []
                    
                    # 遍历所有注意力层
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
        
        return frame_data

    @staticmethod
    def _render_single_frame_static(task):
        """静态方法：渲染单个帧（用于多进程）- 增强可视化版本"""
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
            fig, ax = plt.subplots(figsize=(12, 10))
            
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
                if vehicle_data.get('show_attention', True):  # 默认显示注意力圈
                    # 绘制三层虚线注意力圈
                    layer_configs = {
                        'immediate': {'radius': 15.0, 'color': 'red', 'alpha': 0.8, 'linewidth': 1, 'linestyle': '--'},
                        'coordination': {'radius': 35.0, 'color': 'orange', 'alpha': 0.6, 'linewidth': 0.5, 'linestyle': '--'},
                        'awareness': {'radius': 60.0, 'color': 'lightblue', 'alpha': 0.4, 'linewidth': 0.25, 'linestyle': '--'}
                    }
                    
                    for layer_name, config in layer_configs.items():
                        circle = patches.Circle((vehicle_data['x'], vehicle_data['y']), 
                                              config['radius'],
                                              fill=False,  # 不填充，只显示虚线边框
                                              edgecolor=config['color'],
                                              alpha=config['alpha'],
                                              linewidth=config['linewidth'],
                                              linestyle=config['linestyle'])
                        ax.add_patch(circle)
                
                #绘制预测轨迹（如果有的话）
                if 'predicted_trajectory' in vehicle_data:
                     traj = vehicle_data['predicted_trajectory']
                     if len(traj) > 1:
                         xs = [pt['x'] for pt in traj]
                         ys = [pt['y'] for pt in traj]
                         ax.plot(xs, ys, color=vehicle_data['color'], 
                                alpha=0.6, linewidth=2, linestyle='-')
                        
                         # 轨迹终点
                         ax.scatter(xs[-1], ys[-1], c=vehicle_data['color'], 
                                  s=60, marker='*', alpha=0.8, 
                                  edgecolors='black', linewidth=1)
            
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
                
                # 车辆信息显示
                attention_weight = vehicle_data.get('attention_weight', 0.5)
                cooperation = vehicle_data.get('cooperation_tendency', 0.7)
                status_marker = vehicle_data.get('status_marker', '')
                
                info_text = f"V{vehicle_data['id']}{status_marker}\nA{attention_weight:.1f}\nC{cooperation:.1f}"
                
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
            
            # 设置图形属性
            completed_count = frame_data['stats']['vehicles_completed']
            ax.set_title(f'纯注意力驱动分布式系统 (增强可视化)\n'
                        f'时间: {current_time:.1f}s | 活跃: {active_count} | '
                        f'等待: {waiting_count} | 完成: {completed_count}', 
                        fontsize=12, fontweight='bold')
            
            ax.set_xlim(0, env_size)
            ax.set_ylim(0, env_size)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            ax.set_xlabel('X (meters)')
            ax.set_ylabel('Y (meters)')
            
            # 添加简化图例
            from matplotlib.lines import Line2D
            from matplotlib.patches import Patch
            
            legend_elements = [
                Line2D([0], [0], color='red', lw=2, linestyle='--', alpha=0.8, label='Immediate (15m)'),
                Line2D([0], [0], color='orange', lw=1.5, linestyle='--', alpha=0.6, label='Coordination (35m)'),
                Line2D([0], [0], color='black', lw=2, alpha=0.6, label='预测轨迹'),
                Line2D([0], [0], marker='*', color='black', lw=0, markersize=6, label='轨迹终点'),
            ]
            
            ax.legend(handles=legend_elements, loc='upper right', 
                     fontsize=7, framealpha=0.9)
            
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
        """创建增强型可视化"""
        if duration is None:
            duration = self.global_time
        
        print(f"\n🎬 创建纯注意力分布式系统可视化")
        print(f"   使用已记录的轨迹数据")
        print(f"   时长: {duration:.1f}秒")
        print(f"   特色: 分层注意力状态显示")
        
        # 创建图形布局
        fig = plt.figure(figsize=(24, 14))
        gs = GridSpec(3, 3, width_ratios=[2, 1, 1], height_ratios=[2, 1, 1], 
                    hspace=0.3, wspace=0.3)
        
        # 子图
        ax_main = fig.add_subplot(gs[:2, 0])      # 主视图
        ax_stats = fig.add_subplot(gs[0, 1])     # 统计信息
        ax_attention = fig.add_subplot(gs[0, 2])  # 注意力状态
        ax_portals = fig.add_subplot(gs[1, 1])   # Portal状态
        ax_performance = fig.add_subplot(gs[1, 2])  # 性能曲线
        ax_negotiation = fig.add_subplot(gs[2, :])  # 协商状态
        
        def animate(frame):
            current_time = frame * 0.2
            
            # 清除所有子图
            for ax in [ax_main, ax_stats, ax_attention, ax_portals, ax_performance, ax_negotiation]:
                ax.clear()
            
            # 1. 主视图
            self._draw_main_view(ax_main, current_time)
            
            # 2. 统计信息
            self._draw_attention_statistics(ax_stats, current_time)
            
            # 3. 分层注意力状态
            self._draw_attention_layers_status(ax_attention, current_time)
            
            # 4. Portal状态
            self._draw_portal_status(ax_portals, current_time)
            
            # 5. 性能曲线
            self._draw_performance_trends(ax_performance, current_time)
            
            # 6. 纯注意力协商状态
            self._draw_attention_negotiation_status(ax_negotiation, current_time)
            
            return []
        
        frames = int(duration / 0.2) + 5
        anim = animation.FuncAnimation(fig, animate, frames=frames, interval=100, blit=False)
        
        return anim

    def _draw_main_view(self, ax, current_time):
        """绘制主视图 - 增强版：显示注意力圈和预测轨迹"""
        # 绘制地图和障碍物
        self._draw_environment(ax)
        
        # 绘制portals及其状态
        for portal in self.portals:
            load = self.portal_flow_manager.calculate_portal_load(
                portal, self.vehicles, self.scheduled_vehicles
            )
            
            # 根据负载选择颜色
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
            
            # 绘制portal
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
                status_marker = "◎"  # 协商中
                negotiating_count += 1
            elif vehicle.status == "driving":
                status_marker = "→"  # 行驶中
            
            # 绘制车辆ID和状态信息
            attention_info = f"A{vehicle.attention_weight:.1f}"
            cooperation_info = f"C{vehicle.cooperation_tendency:.1f}"
            display_text = f"V{vehicle_id}{status_marker}\n{attention_info}\n{cooperation_info}"
            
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
        
        # 标题
        completed_count = len([v for v in self.vehicles.values() 
                            if v.completion_time and v.completion_time <= current_time])
        
        ax.set_title(f'纯注意力驱动分布式持续运行路口管理系统 (增强可视化)\n'
                    f'时间: {current_time:.1f}s | 活跃: {active_count} (协商:{negotiating_count}) | '
                    f'等待: {waiting_count} | 完成: {completed_count}', 
                    fontsize=14, fontweight='bold')
        
        ax.set_xlim(0, self.environment.size)
        ax.set_ylim(0, self.environment.size)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        
        # 添加图例
        self._add_visualization_legend(ax)

    def _draw_attention_circles_and_connections(self, ax, active_vehicles_states, current_time):
        """绘制注意力圈和车辆间连接"""
        # 注意力圈的配置 - 修改为虚线圆圈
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
    
    def _add_visualization_legend(self, ax):
        """添加可视化图例"""
        from matplotlib.lines import Line2D
        from matplotlib.patches import Patch
        
        legend_elements = [
            # 注意力圈图例 - 修改为虚线圆圈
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

    def _draw_attention_statistics(self, ax, current_time):
        """绘制纯注意力统计信息"""
        ax.set_title('纯注意力系统统计', fontsize=12, fontweight='bold')
        
        # 计算协商中的车辆数
        negotiating_count = len([v for v in self.active_vehicles.values() if v.status == "negotiating"])
        
        stats_text = f"""
    纯注意力驱动协调系统
    {'='*25}

    车辆统计:
    总生成:     {self.stats['vehicles_spawned']:3d}
    活跃:       {len(self.active_vehicles):3d}
    协商中:     {negotiating_count:3d}
    等待:       {len(self.scheduled_vehicles):3d}
    完成:       {self.stats['vehicles_completed']:3d}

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

    def _draw_portal_status(self, ax, current_time):
        """绘制Portal状态"""
        ax.set_title('Portal负载状态', fontsize=12, fontweight='bold')
        
        portal_loads = []
        portal_labels = []
        
        for portal in self.portals:
            load = self.portal_flow_manager.calculate_portal_load(
                portal, self.vehicles, self.scheduled_vehicles
            )
            portal_loads.append(load)
            portal_labels.append(f'P{portal.id}')
        
        if portal_loads:
            bars = ax.bar(range(len(portal_loads)), portal_loads, 
                        color=['red' if load > 0.7 else 'orange' if load > 0.4 else 'green' 
                            for load in portal_loads])
            
            ax.set_xticks(range(len(portal_labels)))
            ax.set_xticklabels(portal_labels)
            ax.set_ylabel('负载')
            ax.set_ylim(0, 1.0)
            ax.grid(True, alpha=0.3)
            
            # 添加负载数值
            for i, (bar, load) in enumerate(zip(bars, portal_loads)):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{load:.2f}', ha='center', va='bottom', fontsize=8)
        else:
            ax.text(0.5, 0.5, '无Portal数据', ha='center', va='center')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

    def _draw_performance_trends(self, ax, current_time):
        """绘制性能趋势"""
        ax.set_title('纯注意力系统性能趋势', fontsize=12, fontweight='bold')
        
        # 简化的性能数据
        times = np.linspace(0, current_time, min(int(current_time/2), 50))
        throughputs = [self.stats['system_throughput']] * len(times)  # 简化
        
        if len(times) > 1:
            ax.plot(times, throughputs, 'b-', label='吞吐量', linewidth=2)
            ax.axvline(x=current_time, color='red', linestyle='--', alpha=0.7)
            ax.set_xlabel('时间 (s)')
            ax.set_ylabel('吞吐量 (辆/分钟)')
            ax.legend()
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, '等待数据...', ha='center', va='center')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

    def _draw_attention_negotiation_status(self, ax, current_time):
        """绘制纯注意力协商状态时间线"""
        ax.set_title('纯注意力驱动协商状态时间线', fontsize=12, fontweight='bold')
        
        # 显示当前协商的车辆
        negotiating_vehicles = [v for v in self.active_vehicles.values() 
                              if v.status == "negotiating"]
        
        if negotiating_vehicles:
            y_pos = 0
            for vehicle in negotiating_vehicles[:8]:  # 最多显示8个
                # 绘制协商时间线
                bar_width = max(1.0, vehicle.negotiation_attempts * 0.5)
                ax.barh(y_pos, bar_width, 
                    left=current_time - bar_width,
                    color=vehicle.color, alpha=0.6)
                
                # 显示协商轮次信息
                round_info = f"R{vehicle.negotiation_round}" if vehicle.negotiation_round > 0 else ""
                attention_info = f"A{vehicle.attention_weight:.1f}"
                cooperation_info = f"C{vehicle.cooperation_tendency:.1f}"
                
                ax.text(current_time - bar_width/2, y_pos, 
                    f'V{vehicle.id}({attention_info},{cooperation_info}){round_info}', 
                    ha='center', va='center', 
                    fontsize=8, fontweight='bold')
                
                y_pos += 1
            
            ax.set_ylabel('协商车辆')
            ax.set_xlabel('时间 (s)')
            ax.set_xlim(max(0, current_time - 15), current_time + 2)
            ax.set_ylim(-0.5, y_pos - 0.5)
            
        else:
            # 显示历史协商统计
            if self.stats['negotiation_successes'] + self.stats['negotiation_failures'] > 0:
                success_rate = (self.stats['negotiation_successes'] / 
                            (self.stats['negotiation_successes'] + self.stats['negotiation_failures']) * 100)
            else:
                success_rate = 0.0
            
            # 计算平均收敛轮次
            avg_convergence = 0
            if self.stats['convergence_rounds']:
                avg_convergence = np.mean([cr['rounds'] for cr in self.stats['convergence_rounds']])
            
            status_text = f"""当前无活跃协商

    纯注意力协商统计:
    批量协商次数: {self.stats['batch_negotiations']}
    协商成功: {self.stats['negotiation_successes']}
    协商失败: {self.stats['negotiation_failures']}
    成功率: {success_rate:.1f}%
    平均收敛轮次: {avg_convergence:.1f}
    注意力冲突: {self.stats['attention_conflicts']}

    基于 distri_demo 纯注意力算法
    + 批量协商 + 多轮收敛
    + 分层注意力 + 合作驱动决策"""
            
            ax.text(0.5, 0.5, status_text, ha='center', va='center',
                bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8),
                transform=ax.transAxes)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)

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
   """主函数"""
   print("=" * 70)
   print("基于distri_demo的纯注意力持续运行路口管理系统 (Pure Attention Lifelong)")
   print("   基于 distri_demo.py 分层注意力体系的纯注意力驱动协商机制")
   print("=" * 70)
   print("\n纯注意力核心设计:")
   print("  ✓ 完全复用 distri_demo.py 的分层注意力设计")
   print("  ✓ 批量纯注意力协商机制")
   print("  ✓ 多轮收敛与邻居信息同步")
   print("  ✓ Portal进入/离开点流量控制")
   print("  ✓ 分层注意力权重分配与协商")
   print("  ✓ 波次生成的车辆调度策略")
   print("  ✓ 纯注意力增强型可视化系统")
   print("  ✓ 持续运行仿真流程")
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
   print(f"  协商机制: 纯注意力驱动批量分布式协商")
   
   try:
       # 创建系统
       print("\n正在初始化纯注意力驱动持续运行系统...")
       distributed_system = PureAttentionLifelongIntersectionSystem(map_file)
       
       # 更新参数 - 基于 distri_demo 的自适应调整
       distributed_system.max_total_vehicles = max_total
       distributed_system.max_vehicles = min(max_concurrent, distributed_system.max_vehicles)
       
       print(f"✓ 纯注意力系统初始化完成")
       print(f"  实际最大并发: {distributed_system.max_vehicles}辆")
       print(f"  车辆尺寸: {distributed_system.params.length}x{distributed_system.params.width}m")
       print(f"  时间步长: {distributed_system.params.dt}s")
       print(f"  最大速度: {distributed_system.params.max_speed}m/s")
       print(f"  分层注意力: immediate(15m) > coordination(35m) > awareness(60m)")
       print(f"  协调特性: 纯注意力驱动 + 合作倾向决策")
       
       # 显示地图信息
       print(f"\n地图信息:")
       print(f"  地图名称: {distributed_system.environment.map_name}")
       print(f"  地图尺寸: {distributed_system.environment.size}x{distributed_system.environment.size}")
       print(f"  Portal数量: {len(distributed_system.portals)}")
       print(f"  障碍物数量: {np.sum(distributed_system.environment.obstacle_map)}")
       
       # 运行仿真
       print("\n" + "="*50)
       print("开始纯注意力驱动分布式持续运行仿真")
       print("="*50)
       distributed_system.run_simulation(duration=duration)
       
       # 检查是否有成功的轨迹
       if distributed_system.stats['vehicles_completed'] == 0 and distributed_system.stats['vehicles_spawned'] > 0:
           print("\n⚠️ 警告: 没有车辆成功完成任务")
           print("   可能的原因:")
           print("   1. 注意力权重计算过于严格")
           print("   2. 协商冲突过多")
           print("   3. 规划算法参数需要调整")
           print("   建议: 检查 distri_demo.py 中的注意力机制参数设置")
       
       # 创建可视化
       print("\n创建纯注意力增强型可视化...")
       try:
           # 询问用户选择渲染方式
           render_choice = input("选择渲染方式:\n  1) 标准渲染 (优化参数)\n  2) 并行渲染 (更快)\n请选择 (1-2, 默认2): ").strip()
           
           if render_choice == "1":
               print("使用标准优化渲染...")
               anim = distributed_system.create_enhanced_visualization()
               
               if anim is not None:
                   print("纯注意力可视化创建成功")
                   
                   save_gif = input("是否保存GIF动画? (y/n, 默认y): ").strip().lower()
                   if save_gif != 'n':
                       print("正在保存纯注意力优化动画...")
                       filename = distributed_system.save_animation(anim)
                       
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
               output_file = distributed_system.create_parallel_animation(max_workers=max_workers)
               
               if output_file and os.path.exists(output_file):
                   file_size = os.path.getsize(output_file) / (1024 * 1024)
                   print(f"纯注意力并行动画创建成功: {output_file}")
                   print(f"文件大小: {file_size:.1f} MB")
               else:
                   print("并行渲染失败，尝试标准渲染...")
                   anim = distributed_system.create_enhanced_visualization()
                   if anim:
                       filename = distributed_system.save_animation(anim)
                       plt.show()

       except Exception as vis_error:
           print(f"可视化过程出错: {vis_error}")
           print("跳过可视化，显示文本统计...")
       
       # 显示详细的最终统计
       print("\n" + "="*70)
       print("纯注意力驱动分布式持续运行仿真完成!")
       print("="*70)
       
       print("\n纯注意力核心系统特点:")
       print("  ✓ 完全基于 distri_demo.py 的分层注意力体系")
       print("  ✓ 保持纯分布式协商的完整性") 
       print("  ✓ 实现持续时间的Portal流量管理")
       print("  ✓ 智能波次生成和车辆调度")
       print("  ✓ 实时可视化和性能监控")
       print("  ✓ 参数可调试性和扩展性")
       print("  ✓ 增强随机性和路径多样性")
       print("  ✓ 并行渲染加速优化")
       print("  ✓ 批量纯注意力协商机制")
       print("  ✓ 多轮收敛与邻居信息同步")
       print("  ✓ 移除所有优先级概念")
       print("  ✓ 合作倾向和注意力权重驱动")
       
       # 显示性能统计
       if distributed_system.stats['vehicles_spawned'] > 0:
           total_negotiations = (distributed_system.stats['negotiation_successes'] + 
                               distributed_system.stats['negotiation_failures'])
           success_rate = (distributed_system.stats['negotiation_successes'] / 
                         max(1, total_negotiations) * 100)
           completion_rate = (distributed_system.stats['vehicles_completed'] / 
                            distributed_system.stats['vehicles_spawned'] * 100)
           
           print(f"\n📊 最终性能指标:")
           print(f"  仿真时长: {distributed_system.global_time:.1f}s")
           print(f"  总车辆数: {distributed_system.stats['vehicles_spawned']}")
           print(f"  完成车辆: {distributed_system.stats['vehicles_completed']}")
           print(f"  完成率: {completion_rate:.1f}%")
           print(f"  协商成功率: {success_rate:.1f}%")
           print(f"  平均行程时间: {distributed_system.stats['average_travel_time']:.1f}s")
           print(f"  系统吞吐量: {distributed_system.stats['system_throughput']:.1f} 辆/分钟")
           print(f"  波次生成: {distributed_system.stats['waves_generated']}")
           print(f"  注意力冲突: {distributed_system.stats['attention_conflicts']}")
           print(f"  批量协商次数: {distributed_system.stats['batch_negotiations']}")
           
           # 收敛性能分析
           if distributed_system.stats['convergence_rounds']:
               avg_convergence = np.mean([cr['rounds_used'] for cr in distributed_system.stats['convergence_rounds']])
               max_convergence = max([cr['rounds_used'] for cr in distributed_system.stats['convergence_rounds']])
               print(f"  平均收敛轮次: {avg_convergence:.1f}")
               print(f"  最大收敛轮次: {max_convergence}")
           
           # 分层注意力统计
           total_activations = sum(distributed_system.stats['layer_activations'].values())
           if total_activations > 0:
               print(f"  分层注意力激活:")
               for layer_name, count in distributed_system.stats['layer_activations'].items():
                   ratio = count / total_activations * 100
                   print(f"    {layer_name}层: {count}次 ({ratio:.1f}%)")
           
           # 给出性能评估
           print(f"\n🎯 性能评估:")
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
           
           # 纯注意力特性评估
           if distributed_system.stats['batch_negotiations'] > 0:
               print("  ✓ 批量注意力协商机制运行正常")
               if distributed_system.stats['convergence_rounds']:
                   avg_conv = np.mean([cr['rounds_used'] for cr in distributed_system.stats['convergence_rounds']])
                   if avg_conv <= 2:
                       print("  ✓ 收敛性能优秀")
                   elif avg_conv <= 3:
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

if __name__ == "__main__":
    main()