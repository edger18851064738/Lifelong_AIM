#!/usr/bin/env python3
"""
分布式多车协调轨迹规划系统 - Distributed Multi-Vehicle Coordination
基于IEEE TITs论文的V-Hybrid A*算法，引入分布式资源协商机制

核心改进:
1. 分布式资源协商 (Distributed Resource Block Negotiation)
2. 车辆端独立规划能力 (Vehicle-side Independent Planning)
3. Portal区域管理器 (Portal-based Regional Management)
4. 混合式架构 (Hybrid Centralized-Distributed Architecture)
5. ✅ 修复：增强时空冲突检测，解决交换冲突未检测问题
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.animation as animation
from matplotlib.animation import PillowWriter
import heapq
import math
import time
import json
import os
import threading
import queue
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Set, Dict, Any, Union
from enum import Enum
from collections import defaultdict, deque
from functools import lru_cache
import copy

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 导入优先级分配模块（可选依赖）
try:
    import sys
    import os
    
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir not in sys.path:
        sys.path.insert(0, current_dir)
    
    from priority2 import IntelligentPriorityAssigner, PriorityFactor
    HAS_PRIORITY_SYSTEM = True
    print("✅ 成功导入智能优先级分配模块")
except ImportError as e:
    HAS_PRIORITY_SYSTEM = False
    print(f"⚠️ 智能优先级分配模块不可用: {e}")
    print("  将使用简单的随机优先级分配")
except Exception as e:
    HAS_PRIORITY_SYSTEM = False
    print(f"⚠️ 优先级系统加载异常: {e}")

# 可选依赖
try:
    import cvxpy as cp
    HAS_CVXPY = True
except ImportError:
    HAS_CVXPY = False

# ================================================================================================
# 分布式协商核心数据结构
# ================================================================================================

class ResourceBlockStatus(Enum):
    AVAILABLE = "available"
    RESERVED = "reserved"
    OCCUPIED = "occupied"
    CONTESTED = "contested"

class NegotiationStrategy(Enum):
    AUCTION = "auction"
    PRIORITY_BASED = "priority_based"
    CONSENSUS = "consensus"
    HYBRID = "hybrid"

@dataclass
class ResourceBlock:
    """3D时空资源块 - 论文公式(1)的实现"""
    ix: int
    iy: int  
    it: int
    x_range: Tuple[float, float]
    y_range: Tuple[float, float]
    t_range: Tuple[float, float]
    status: ResourceBlockStatus = ResourceBlockStatus.AVAILABLE
    owner_id: Optional[str] = None
    reservation_time: float = 0.0
    priority_score: float = 0.0
    
    def __hash__(self):
        return hash((self.ix, self.iy, self.it))
    
    def __eq__(self, other):
        return (self.ix, self.iy, self.it) == (other.ix, other.iy, other.it)
    
    def intersects(self, other: 'ResourceBlock') -> bool:
        """检查两个资源块是否相交"""
        return not (self.x_range[1] <= other.x_range[0] or 
                   other.x_range[1] <= self.x_range[0] or
                   self.y_range[1] <= other.y_range[0] or
                   other.y_range[1] <= self.y_range[0] or
                   self.t_range[1] <= other.t_range[0] or
                   other.t_range[1] <= self.t_range[0])

@dataclass
class NegotiationMessage:
    """协商消息"""
    message_type: str  # REQUEST, RESPONSE, CONFLICT, CONSENSUS
    sender_id: str
    receiver_id: str
    resource_blocks: List[ResourceBlock]
    priority_score: float
    timestamp: float
    negotiation_round: int = 0
    trajectory_info: Dict[str, Any] = field(default_factory=dict)  # ✅ 新增：轨迹信息
    additional_data: Dict[str, Any] = field(default_factory=dict)

@dataclass
class VehicleState:
    """车辆状态 - 对应论文4D状态空间"""
    x: float
    y: float
    theta: float
    v: float
    t: float
    steer: float = 0.0
    acceleration: float = 0.0
    
    def copy(self):
        return VehicleState(self.x, self.y, self.theta, self.v, self.t, self.steer, self.acceleration)

@dataclass
class HybridNode:
    """Hybrid A*搜索节点"""
    state: VehicleState
    g_cost: float
    h_cost: float
    parent: Optional['HybridNode'] = None
    acceleration: float = 0.0
    
    @property
    def f_cost(self):
        return self.g_cost + self.h_cost
    
    def __lt__(self, other):
        return self.f_cost < other.f_cost
    
    def grid_key(self, resolution=1.0, angle_resolution=math.pi/4):
        return (
            int(self.state.x / resolution),
            int(self.state.y / resolution),
            int(self.state.theta / angle_resolution) % int(2*math.pi/angle_resolution)
        )

# ================================================================================================
# 车辆参数配置
# ================================================================================================

class VehicleParameters:
    """车辆参数配置"""
    def __init__(self):
        # 车辆物理参数
        self.wheelbase = 2.1
        self.length = 2.8
        self.width = 1.6
        
        # 安全距离策略
        self.green_safety = 4    # 搜索阶段
        self.yellow_safety = 2   # 优化阶段
        
        # 运动约束
        self.max_steer = 0.6
        self.max_speed = 6.0
        self.min_speed = 0.3
        self.max_accel = 2.0
        self.max_decel = -3.0
        self.max_lateral_accel = 4.0
        
        # 时间参数
        self.dt = 0.4
        
        # 成本函数权重
        self.wv = 1.2
        self.wref = 0.6
        self.wδ = 0.3
        
        # QP优化权重
        self.ωs = 1.2      # 平滑项
        self.ωr = 2.5      # 参考跟踪
        self.ωl = 0.08     # 长度均匀化
        self.ωv_opt = 1.2  # 速度跟踪
        self.ωa = 0.12     # 加速度平滑
        self.ωj = 0.015    # 加加速度
        
        self.current_stage = "search"
    
    def get_safety_distance(self):
        """根据当前阶段返回安全距离"""
        vehicle_diagonal = math.sqrt(self.length**2 + self.width**2)
        if self.current_stage == "search":
            return vehicle_diagonal / 2 + self.green_safety
        else:
            return self.yellow_safety

# ================================================================================================
# 环境管理 - 复用原有order.py的Environment类
# ================================================================================================

class Environment:
    """环境管理类 - 兼容原有order.py的地图加载功能"""
    def __init__(self, size=100):
        self.size = size
        self.obstacle_map = np.zeros((size, size), dtype=bool)
        self.map_name = "default"
        self._boundary_cache = {}
    
    def load_from_json(self, json_file_path):
        """从JSON文件加载地图 - 兼容原有格式"""
        try:
            with open(json_file_path, 'r', encoding='utf-8') as f:
                map_data = json.load(f)
            
            map_info = map_data.get("map_info", {})
            self.map_name = map_info.get("name", "loaded_map")
            
            # 处理网格数据 - 支持多种格式
            if "grid" in map_data:
                grid = np.array(map_data["grid"], dtype=np.int8)
                for row in range(min(grid.shape[0], self.size)):
                    for col in range(min(grid.shape[1], self.size)):
                        if grid[row, col] == 1:
                            self.obstacle_map[row, col] = True
            
            # 处理obstacles格式（兼容原有数据）
            if "obstacles" in map_data:
                for obs in map_data["obstacles"]:
                    x, y = int(obs["x"]), int(obs["y"])
                    if 0 <= x < self.size and 0 <= y < self.size:
                        self.obstacle_map[y, x] = True
            
            # 处理width/height信息
            if "width" in map_data and "height" in map_data:
                W, H = int(map_data["width"]), int(map_data["height"])
                if W != self.size or H != self.size:
                    print(f"地图尺寸调整: {W}x{H} -> {self.size}x{self.size}")
            
            print(f"地图加载成功: {self.map_name}")
            return map_data
            
        except Exception as e:
            print(f"加载地图失败: {str(e)}")
            return None
    
    def is_valid_position(self, x, y):
        """检查位置是否可通行"""
        boundary_key = (int(x), int(y))
        if boundary_key in self._boundary_cache:
            return self._boundary_cache[boundary_key]
        
        ix, iy = int(round(x)), int(round(y))
        is_valid = False
        if 0 <= ix < self.size and 0 <= iy < self.size:
            is_valid = not self.obstacle_map[iy, ix]
        
        self._boundary_cache[boundary_key] = is_valid
        return is_valid
    
    def is_collision_free(self, state: VehicleState, params: VehicleParameters):
        """2D碰撞检测"""
        margin = max(params.length, params.width) / 2
        if not (margin <= state.x <= self.size - margin and 
               margin <= state.y <= self.size - margin):
            return False
        
        cos_theta, sin_theta = math.cos(state.theta), math.sin(state.theta)
        
        half_length, half_width = params.length/2, params.width/2
        corners = [
            (-half_length, -half_width), (half_length, -half_width),
            (half_length, half_width), (-half_length, half_width)
        ]
        
        for lx, ly in corners:
            gx = state.x + lx * cos_theta - ly * sin_theta
            gy = state.y + lx * sin_theta + ly * cos_theta
            if not self.is_valid_position(gx, gy):
                return False
        
        return True

# ================================================================================================
# ✅ 增强的分布式资源管理器 - 修复交换冲突检测问题
# ================================================================================================

class DistributedResourceManager:
    """增强分布式资源块管理器 - 修复交换冲突检测"""
    
    def __init__(self, vehicle_id: str, x_size: float, y_size: float, t_size: float = 100,
                 dx: float = 0.5, dy: float = 0.5, dt: float = 0.4):
        self.vehicle_id = vehicle_id
        self.x_size = x_size
        self.y_size = y_size
        self.t_size = t_size
        self.dx = dx
        self.dy = dy
        self.dt = dt
        
        # 本地资源视图
        self.local_resource_blocks: Dict[Tuple[int, int, int], ResourceBlock] = {}
        self.reserved_blocks: Set[Tuple[int, int, int]] = set()
        self.contested_blocks: Dict[Tuple[int, int, int], List[str]] = defaultdict(list)
        
        # 协商相关
        self.negotiation_queue = queue.Queue()
        self.negotiation_history: List[NegotiationMessage] = []
        self.current_round = 0
        
        # ✅ 增强的邻居车辆信息
        self.neighbor_vehicles: Dict[str, Dict] = {}
        self.neighbor_trajectories: Dict[str, List[VehicleState]] = {}  # 新增：完整轨迹信息
        
        # ✅ 新增：时间插值精度控制
        self.time_resolution = 0.2  # 时间插值分辨率
        
    def create_resource_block(self, ix: int, iy: int, it: int) -> ResourceBlock:
        """创建资源块"""
        x_range = (ix * self.dx, (ix + 1) * self.dx)
        y_range = (iy * self.dy, (iy + 1) * self.dy)
        t_range = (it * self.dt, (it + 1) * self.dt)
        
        return ResourceBlock(ix, iy, it, x_range, y_range, t_range)
 
    def request_resources(self, trajectory: List[VehicleState], priority_score: float) -> List[ResourceBlock]:
        """请求轨迹所需的资源块 - 6x6占用模式"""
        required_blocks = []
        
        # 基于2.8m包围圆的6x6占用模式
        radius = 3  # 占用半径：3个资源块
        
        for state in trajectory:
            # 计算车辆中心对应的资源块索引
            center_ix = int(state.x / self.dx)
            center_iy = int(state.y / self.dy)
            it = int(state.t / self.dt)
            
            # 为每个占用的资源块创建请求
            for di in range(-radius, radius + 1):
                for dj in range(-radius, radius + 1):
                    ix = center_ix + di
                    iy = center_iy + dj
                    
                    if (0 <= ix < int(self.x_size/self.dx) and 
                        0 <= iy < int(self.y_size/self.dy) and 
                        0 <= it < int(self.t_size/self.dt)):
                        
                        block_key = (ix, iy, it)
                        if block_key not in self.local_resource_blocks:
                            self.local_resource_blocks[block_key] = self.create_resource_block(
                                ix, iy, it)
                        
                        block = self.local_resource_blocks[block_key]
                        block.priority_score = priority_score
                        required_blocks.append(block)
        
        return required_blocks
    
    def negotiate_resources(self, required_blocks: List[ResourceBlock], trajectory: List[VehicleState]) -> bool:
        """✅ 增强的分布式资源协商 - 包含交换冲突检测"""
        # 检查静态资源冲突
        static_conflicts = []
        for block in required_blocks:
            block_key = (block.ix, block.iy, block.it)
            if block_key in self.contested_blocks:
                static_conflicts.append(block)
        
        # ✅ 检查动态轨迹交换冲突
        dynamic_conflicts = self._detect_trajectory_swap_conflicts(trajectory)
        
        if not static_conflicts and not dynamic_conflicts:
            # 无冲突，直接预留
            for block in required_blocks:
                self._reserve_block(block)
            return True
        
        # ✅ 发起增强协商（包含交换冲突处理）
        return self._initiate_enhanced_negotiation(static_conflicts, dynamic_conflicts, trajectory)
    
    def _detect_trajectory_swap_conflicts(self, ego_trajectory: List[VehicleState]) -> List[Dict]:
        """✅ 新增：检测轨迹交换冲突"""
        swap_conflicts = []
        
        for neighbor_id, neighbor_trajectory in self.neighbor_trajectories.items():
            if not neighbor_trajectory or neighbor_id == self.vehicle_id:
                continue
            
            # 精确时间同步冲突检测
            conflict_points = self._find_precise_trajectory_conflicts(
                ego_trajectory, neighbor_trajectory)
            
            for conflict in conflict_points:
                if self._is_swap_conflict(conflict, ego_trajectory, neighbor_trajectory):
                    swap_conflicts.append({
                        'neighbor_id': neighbor_id,
                        'conflict_time': conflict['time'],
                        'ego_position': conflict['ego_pos'],
                        'neighbor_position': conflict['neighbor_pos'],
                        'swap_detected': True,
                        'severity': conflict['severity']
                    })
        
        return swap_conflicts
    
    def _find_precise_trajectory_conflicts(self, traj1: List[VehicleState], 
                                         traj2: List[VehicleState]) -> List[Dict]:
        """✅ 新增：精确轨迹冲突检测 - 复制trying.py的逻辑"""
        conflicts = []
        
        if not traj1 or not traj2:
            return conflicts
        
        # 时间范围重叠检测
        t1_start, t1_end = traj1[0].t, traj1[-1].t
        t2_start, t2_end = traj2[0].t, traj2[-1].t
        
        overlap_start = max(t1_start, t2_start)
        overlap_end = min(t1_end, t2_end)
        
        if overlap_start >= overlap_end:
            return conflicts
        
        # 高精度时间采样检测
        current_time = overlap_start
        while current_time <= overlap_end:
            state1 = self._get_interpolated_state(traj1, current_time)
            state2 = self._get_interpolated_state(traj2, current_time)
            
            if state1 and state2:
                distance = math.sqrt((state1.x - state2.x)**2 + (state1.y - state2.y)**2)
                safety_threshold = 4.0  # 安全距离阈值
                
                if distance < safety_threshold:
                    # 计算相对速度和方向
                    relative_velocity = self._compute_relative_velocity(state1, state2)
                    severity = self._assess_conflict_severity(distance, relative_velocity)
                    
                    conflicts.append({
                        'time': current_time,
                        'ego_pos': (state1.x, state1.y),
                        'neighbor_pos': (state2.x, state2.y),
                        'distance': distance,
                        'relative_velocity': relative_velocity,
                        'severity': severity
                    })
            
            current_time += self.time_resolution
        
        return conflicts
    
    def _get_interpolated_state(self, trajectory: List[VehicleState], 
                              target_time: float) -> Optional[VehicleState]:
        """✅ 新增：精确状态插值 - 复制trying.py的逻辑"""
        if not trajectory:
            return None
        
        if target_time <= trajectory[0].t:
            return trajectory[0]
        elif target_time >= trajectory[-1].t:
            return trajectory[-1]
        
        # 找到时间区间
        for i in range(len(trajectory) - 1):
            if trajectory[i].t <= target_time <= trajectory[i+1].t:
                t1, t2 = trajectory[i].t, trajectory[i+1].t
                
                if abs(t2 - t1) < 1e-6:
                    return trajectory[i]
                
                # 线性插值
                alpha = (target_time - t1) / (t2 - t1)
                
                # 角度插值处理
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
    
    def _compute_relative_velocity(self, state1: VehicleState, state2: VehicleState) -> Tuple[float, float]:
        """✅ 计算相对速度"""
        v1x = state1.v * math.cos(state1.theta)
        v1y = state1.v * math.sin(state1.theta)
        v2x = state2.v * math.cos(state2.theta)
        v2y = state2.v * math.sin(state2.theta)
        
        relative_vx = v1x - v2x
        relative_vy = v1y - v2y
        
        return (relative_vx, relative_vy)
    
    def _assess_conflict_severity(self, distance: float, relative_velocity: Tuple[float, float]) -> float:
        """✅ 评估冲突严重程度"""
        rel_speed = math.sqrt(relative_velocity[0]**2 + relative_velocity[1]**2)
        
        # 基于距离和相对速度的严重程度
        distance_factor = max(0, (4.0 - distance) / 4.0)  # 距离越近越严重
        speed_factor = min(1.0, rel_speed / 10.0)         # 相对速度越大越严重
        
        return distance_factor * (1 + speed_factor)
    
    def _is_swap_conflict(self, conflict: Dict, traj1: List[VehicleState], 
                         traj2: List[VehicleState]) -> bool:
        """✅ 新增：判断是否为交换冲突"""
        conflict_time = conflict['time']
        
        # 获取冲突前后的状态
        ego_before = self._get_interpolated_state(traj1, conflict_time - 1.0)
        ego_after = self._get_interpolated_state(traj1, conflict_time + 1.0)
        neighbor_before = self._get_interpolated_state(traj2, conflict_time - 1.0)
        neighbor_after = self._get_interpolated_state(traj2, conflict_time + 1.0)
        
        if not all([ego_before, ego_after, neighbor_before, neighbor_after]):
            return False
        
        # 计算相对位置变化
        ego_delta_x = ego_after.x - ego_before.x
        ego_delta_y = ego_after.y - ego_before.y
        neighbor_delta_x = neighbor_after.x - neighbor_before.x
        neighbor_delta_y = neighbor_after.y - neighbor_before.y
        
        # 检测是否存在位置交换（方向大致相反）
        dot_product = ego_delta_x * neighbor_delta_x + ego_delta_y * neighbor_delta_y
        ego_magnitude = math.sqrt(ego_delta_x**2 + ego_delta_y**2)
        neighbor_magnitude = math.sqrt(neighbor_delta_x**2 + neighbor_delta_y**2)
        
        if ego_magnitude * neighbor_magnitude < 1e-6:
            return False
        
        # 如果方向夹角大于90度，可能是交换冲突
        cos_angle = dot_product / (ego_magnitude * neighbor_magnitude)
        return cos_angle < -0.3  # 大约108度以上的反向运动
    
    def _initiate_enhanced_negotiation(self, static_conflicts: List[ResourceBlock], 
                                     dynamic_conflicts: List[Dict], 
                                     trajectory: List[VehicleState]) -> bool:
        """✅ 发起增强协商 - 处理静态和动态冲突"""
        self.current_round += 1
        
        # 处理静态资源冲突
        for block in static_conflicts:
            block_key = (block.ix, block.iy, block.it)
            competitors = self.contested_blocks[block_key]
            
            if not self._resolve_static_conflict(block, competitors):
                return False
        
        # 处理动态交换冲突
        if dynamic_conflicts:
            if not self._resolve_dynamic_conflicts(dynamic_conflicts, trajectory):
                return False
        
        # 如果所有冲突都解决，预留资源
        for block in static_conflicts:
            self._reserve_block(block)
        
        return True
    
    def _resolve_static_conflict(self, block: ResourceBlock, competitors: List[str]) -> bool:
        """解决静态资源冲突"""
        my_score = block.priority_score
        
        for competitor_id in competitors:
            if competitor_id in self.neighbor_vehicles:
                competitor_score = self.neighbor_vehicles[competitor_id].get('priority_score', 0)
                if competitor_score > my_score:
                    return False
                elif competitor_score == my_score:
                    # 平分时按ID排序
                    if competitor_id < self.vehicle_id:
                        return False
        
        return True
    
    def _resolve_dynamic_conflicts(self, conflicts: List[Dict], 
                                 ego_trajectory: List[VehicleState]) -> bool:
        """✅ 解决动态交换冲突"""
        for conflict in conflicts:
            neighbor_id = conflict['neighbor_id']
            conflict_severity = conflict['severity']
            
            # 获取邻居优先级
            neighbor_priority = self.neighbor_vehicles.get(neighbor_id, {}).get('priority_score', 0)
            my_priority = getattr(self, 'priority_score', 1.0)
            
            # 如果邻居优先级更高且冲突严重，需要重新规划
            if neighbor_priority > my_priority and conflict_severity > 0.5:
                return False
            
            # 如果是严重的交换冲突，需要协调
            if conflict.get('swap_detected') and conflict_severity > 0.7:
                # 可以在这里实现更复杂的协调策略，比如延迟出发
                if not self._coordinate_swap_conflict(conflict, neighbor_id):
                    return False
        
        return True
    
    def _coordinate_swap_conflict(self, conflict: Dict, neighbor_id: str) -> bool:
        """✅ 协调交换冲突"""
        # 简化版本：根据车辆ID和优先级决定谁让步
        neighbor_priority = self.neighbor_vehicles.get(neighbor_id, {}).get('priority_score', 0)
        my_priority = getattr(self, 'priority_score', 1.0)
        
        if my_priority < neighbor_priority:
            # 优先级更低，选择让步
            return False
        elif my_priority == neighbor_priority:
            # 优先级相同，按ID决定
            return self.vehicle_id < neighbor_id
        
        return True
    
    def _reserve_block(self, block: ResourceBlock):
        """预留资源块"""
        block.status = ResourceBlockStatus.RESERVED
        block.owner_id = self.vehicle_id
        block.reservation_time = time.time()
        self.reserved_blocks.add((block.ix, block.iy, block.it))
    
    def update_neighbor_info(self, neighbor_id: str, info: Dict):
        """✅ 更新邻居车辆信息 - 包含轨迹"""
        self.neighbor_vehicles[neighbor_id] = info
        
        # 更新轨迹信息
        if 'trajectory' in info:
            self.neighbor_trajectories[neighbor_id] = info['trajectory']
    
    def add_conflict(self, block_key: Tuple[int, int, int], vehicle_id: str):
        """添加资源冲突"""
        self.contested_blocks[block_key].append(vehicle_id)
    
    def is_block_available(self, block: ResourceBlock) -> bool:
        """检查资源块是否可用"""
        block_key = (block.ix, block.iy, block.it)
        if block_key in self.reserved_blocks:
            stored_block = self.local_resource_blocks.get(block_key)
            return stored_block and stored_block.owner_id == self.vehicle_id
        return True

# ================================================================================================
# 数学模型层
# ================================================================================================

class KinematicModel:
    """精确运动学模型 - 论文公式(3-10)"""
    
    def __init__(self, wheelbase: float = 2.1):
        self.wheelbase = wheelbase
    
    @lru_cache(maxsize=2000)
    def _cached_compute(self, x: float, y: float, theta: float, v: float, 
                       acceleration: float, steering: float, dt: float) -> Tuple:
        """缓存版本的精确计算 - 论文公式(3-10)"""
        
        # 公式(3): 速度更新
        v_new = max(0.1, min(v + acceleration * dt, 15.0))
        
        # 公式(4): 转弯半径
        if abs(steering) < 1e-6:
            Rr = float('inf')
        else:
            Rr = self.wheelbase / math.tan(steering)
        
        # 公式(5): 行驶距离
        d = v_new * dt
        
        # 公式(6): 角度变化
        if abs(Rr) > 1e6:
            dtheta = 0
        else:
            dtheta = d / Rr
        
        # 公式(7): 新朝向角
        theta_new = theta + dtheta
        theta_new = math.atan2(math.sin(theta_new), math.cos(theta_new))
        
        # 公式(8-9): 位置更新
        if abs(dtheta) < 1e-6:
            x_new = x + d * math.cos(theta)
            y_new = y + d * math.sin(theta)
        else:
            x_new = x + Rr * (math.sin(theta_new) - math.sin(theta))
            y_new = y + Rr * (math.cos(theta) - math.cos(theta_new))
        
        return (x_new, y_new, theta_new, v_new, dt)
    
    def update_state(self, state: VehicleState, acceleration: float, steering: float, dt: float) -> VehicleState:
        """状态更新接口"""
        x_new, y_new, theta_new, v_new, t_increment = self._cached_compute(
            round(state.x, 2), round(state.y, 2), round(state.theta, 3), 
            round(state.v, 2), round(acceleration, 2), round(steering, 3), dt)
        
        return VehicleState(x_new, y_new, theta_new, v_new, 
                           state.t + t_increment, steering, acceleration)

# ================================================================================================
# ✅ 增强分布式车辆代理 - 修复交换冲突检测
# ================================================================================================

class DistributedVehicleAgent:
    """✅ 增强分布式车辆代理 - 独立规划和协商能力，修复交换冲突检测"""
    
    def __init__(self, vehicle_id: str, environment: Environment, params: VehicleParameters):
        self.vehicle_id = vehicle_id
        self.environment = environment
        self.params = params
        
        # 运动学模型
        self.kinematic_model = KinematicModel(params.wheelbase)
        
        # 分布式资源管理器
        self.resource_manager = DistributedResourceManager(
            vehicle_id, environment.size, environment.size
        )
        
        # 本地规划器
        self.local_planner = None  # 将在需要时初始化
        
        # 状态信息
        self.current_state: Optional[VehicleState] = None
        self.goal_state: Optional[VehicleState] = None
        self.trajectory: List[VehicleState] = []
        self.planning_status = "idle"  # idle, planning, negotiating, executing
        
        # 邻居通信
        self.communication_range = 50.0
        self.neighbor_agents: Dict[str, 'DistributedVehicleAgent'] = {}
        
        # 运动基元
        self.motion_primitives = self._generate_motion_primitives()
        
        # 性能统计
        self.stats = {
            'planning_time': 0.0,
            'negotiation_time': 0.0,
            'success_rate': 0.0,
            'conflicts_resolved': 0
        }
    
    def _generate_motion_primitives(self):
        """生成运动基元"""
        steer_angles = [-self.params.max_steer, -self.params.max_steer/2, 0, 
                       self.params.max_steer/2, self.params.max_steer]
        accelerations = [self.params.max_decel, 0, self.params.max_accel]
        
        return [(accel, steer) for steer in steer_angles for accel in accelerations]
    
    def set_task(self, start_state: VehicleState, goal_state: VehicleState):
        """设置规划任务"""
        self.current_state = start_state
        self.goal_state = goal_state
        self.planning_status = "idle"
    
    def add_neighbor(self, neighbor_agent: 'DistributedVehicleAgent'):
        """✅ 增强邻居添加 - 包含轨迹信息交换"""
        distance = math.sqrt(
            (self.current_state.x - neighbor_agent.current_state.x)**2 +
            (self.current_state.y - neighbor_agent.current_state.y)**2
        ) if self.current_state and neighbor_agent.current_state else float('inf')
        
        if distance <= self.communication_range:
            self.neighbor_agents[neighbor_agent.vehicle_id] = neighbor_agent
            # 同时更新资源管理器中的邻居信息
            neighbor_info = {
                'priority_score': getattr(neighbor_agent, 'priority_score', 0.0),
                'current_state': neighbor_agent.current_state,
                'planning_status': neighbor_agent.planning_status,
                'trajectory': neighbor_agent.trajectory  # ✅ 新增：轨迹信息
            }
            self.resource_manager.update_neighbor_info(neighbor_agent.vehicle_id, neighbor_info)
    
    def plan_trajectory_distributed(self, priority_score: float = 1.0) -> bool:
        """✅ 增强分布式轨迹规划主函数 - 包含交换冲突检测"""
        if not self.current_state or not self.goal_state:
            return False
        
        self.planning_status = "planning"
        planning_start_time = time.time()
        
        try:
            # 1. 初始轨迹搜索 (V-Hybrid A*)
            initial_trajectory = self._v_hybrid_a_star_search()
            if not initial_trajectory:
                self.planning_status = "failed"
                return False
            
            # 2. 资源需求分析
            required_blocks = self.resource_manager.request_resources(initial_trajectory, priority_score)
            
            # 3. ✅ 增强分布式资源协商 - 包含交换冲突检测
            self.planning_status = "negotiating"
            negotiation_start_time = time.time()
            
            negotiation_success = self.resource_manager.negotiate_resources(
                required_blocks, initial_trajectory)  # ✅ 传入轨迹信息
            
            self.stats['negotiation_time'] += time.time() - negotiation_start_time
            
            if not negotiation_success:
                # 协商失败，尝试重规划
                return self._replan_with_constraints()
            
            # 4. 轨迹优化（可选）
            self.trajectory = self._optimize_trajectory(initial_trajectory)
            self.planning_status = "executing"
            
            self.stats['planning_time'] += time.time() - planning_start_time
            return True
            
        except Exception as e:
            print(f"Vehicle {self.vehicle_id} planning failed: {e}")
            self.planning_status = "failed"
            return False
    
    def _is_block_available_for_vehicle(self, block_key: Tuple[int, int, int], vehicle_id: str) -> bool:
        """✅ 检查资源块是否对指定车辆可用（排除自身占用）"""
        
        if block_key in self.resource_manager.local_resource_blocks:
            block = self.resource_manager.local_resource_blocks[block_key]
            
            # 如果资源块被占用
            if block.status == ResourceBlockStatus.RESERVED or block.status == ResourceBlockStatus.OCCUPIED:
                # 如果是自己占用的，则认为可用
                if block.owner_id == vehicle_id:
                    return True
                # 如果是其他车辆占用的，则不可用
                else:
                    return False
            
            # 如果资源块可用
            return True
        
        # 如果资源块不存在，检查是否与邻居车辆冲突
        return self._check_neighbor_collision(block_key, vehicle_id)

    def _check_neighbor_collision(self, block_key: Tuple[int, int, int], vehicle_id: str) -> bool:
        """✅ 增强邻居冲突检查 - 使用精确轨迹插值"""
        ix, iy, it = block_key
        
        # 转换回世界坐标
        x = ix * self.resource_manager.dx + self.resource_manager.dx / 2
        y = iy * self.resource_manager.dy + self.resource_manager.dy / 2
        t = it * self.resource_manager.dt + self.resource_manager.dt / 2
        
        # ✅ 检查所有邻居车辆的精确轨迹
        for neighbor_id, neighbor_trajectory in self.resource_manager.neighbor_trajectories.items():
            if neighbor_id == vehicle_id:
                continue  # 跳过自己
            
            # 使用精确时间插值检查冲突
            neighbor_state = self.resource_manager._get_interpolated_state(neighbor_trajectory, t)
            if neighbor_state:
                # 空间距离检查
                distance = ((neighbor_state.x - x)**2 + (neighbor_state.y - y)**2)**0.5
                safety_distance = 3.0  # 可配置的安全距离
                
                if distance < safety_distance:
                    return False  # 冲突
        
        return True  # 无冲突    
    
    def _v_hybrid_a_star_search(self) -> Optional[List[VehicleState]]:
        """V-Hybrid A*搜索算法 - 论文核心算法"""
        if not self.current_state or not self.goal_state:
            return None
        
        # 初始化搜索
        start_node = HybridNode(self.current_state, 0.0, self._heuristic(self.current_state, self.goal_state))
        
        open_set = [start_node]
        closed_set = set()
        g_score = {start_node.grid_key(): 0.0}
        
        max_iterations = 100000
        iteration = 0
        
        while open_set and iteration < max_iterations:
            iteration += 1
            
            current = heapq.heappop(open_set)
            current_key = current.grid_key()
            
            if current_key in closed_set:
                continue
            
            closed_set.add(current_key)
            
            # 目标检查
            if self._is_goal_reached(current, self.goal_state):
                return self._reconstruct_path(current)
            
            # 节点扩展
            for accel, steer in self.motion_primitives:
                new_state = self.kinematic_model.update_state(
                    current.state, accel, steer, self.params.dt)
                
                # ✅ 增强有效性检查 - 包含交换冲突检测
                if not self._is_valid_state_enhanced(new_state):
                    continue
                
                new_node = HybridNode(
                    new_state, 0, self._heuristic(new_state, self.goal_state))
                new_node.acceleration = accel
                new_key = new_node.grid_key()
                
                if new_key in closed_set:
                    continue
                
                g_new = current.g_cost + self._compute_cost(current.state, new_state)
                new_node.g_cost = g_new
                new_node.parent = current
                
                if new_key not in g_score or g_new < g_score[new_key]:
                    g_score[new_key] = g_new
                    heapq.heappush(open_set, new_node)
        
        return None
    
    def _is_valid_state_enhanced(self, state: VehicleState) -> bool:
        """✅ 增强状态有效性检查 - 包含交换冲突检测"""
        # 边界检查
        margin = max(self.params.length, self.params.width) / 2
        if not (margin <= state.x <= self.environment.size - margin and 
               margin <= state.y <= self.environment.size - margin):
            return False
        
        # 环境碰撞检查
        if not self.environment.is_collision_free(state, self.params):
            return False
        
        # ✅ 增强动态障碍物检查（包含交换冲突检测）
        return self._check_enhanced_dynamic_collision_free(state)
    
    def _check_enhanced_dynamic_collision_free(self, state: VehicleState) -> bool:
        """✅ 增强动态冲突检查 - 包含交换冲突预测"""
        
        # 计算车辆中心对应的资源块索引
        center_ix = int(state.x / self.resource_manager.dx)
        center_iy = int(state.y / self.resource_manager.dy)
        it = int(state.t / self.resource_manager.dt)
        
        # 基于车辆最大尺寸2.8m的包围圆，使用6x6资源块占用模式
        radius = 3  # 占用半径：3个资源块 (对应1.5m，覆盖2.8m直径的圆)
        
        # 检查所有占用的资源块
        for di in range(-radius, radius + 1):
            for dj in range(-radius, radius + 1):
                ix = center_ix + di
                iy = center_iy + dj
                
                # 边界检查
                if (ix < 0 or ix >= int(self.resource_manager.x_size / self.resource_manager.dx) or
                    iy < 0 or iy >= int(self.resource_manager.y_size / self.resource_manager.dy) or
                    it < 0 or it >= int(self.resource_manager.t_size / self.resource_manager.dt)):
                    return False
                    
                block_key = (ix, iy, it)
                
                # ✅ 检查该资源块是否被其他车辆占用（使用增强检测）
                if not self._is_block_available_for_vehicle(block_key, self.vehicle_id):
                    return False
        
        # ✅ 额外的交换冲突预测检查
        return self._check_future_swap_conflicts(state)
    
    def _check_future_swap_conflicts(self, state: VehicleState) -> bool:
        """✅ 新增：未来交换冲突预测检查"""
        current_time = state.t
        
        for neighbor_id, neighbor_trajectory in self.resource_manager.neighbor_trajectories.items():
            if neighbor_id == self.vehicle_id or not neighbor_trajectory:
                continue
            
            # 获取邻居在相近时间的状态
            neighbor_state = self.resource_manager._get_interpolated_state(neighbor_trajectory, current_time)
            if not neighbor_state:
                continue
            
            # 检查是否可能发生交换冲突
            distance = math.sqrt((state.x - neighbor_state.x)**2 + (state.y - neighbor_state.y)**2)
            
            if distance < 5.0:  # 在5米范围内进行更精确的检查
                # 预测未来1秒内的可能冲突
                future_conflicts = self._predict_swap_conflict(
                    state, neighbor_state, neighbor_trajectory, prediction_time=1.0)
                
                if future_conflicts:
                    return False
        
        return True
    
    def _predict_swap_conflict(self, ego_state: VehicleState, neighbor_current: VehicleState, 
                             neighbor_trajectory: List[VehicleState], prediction_time: float = 1.0) -> bool:
        """✅ 预测交换冲突"""
        # 获取邻居的未来状态
        future_time = ego_state.t + prediction_time
        neighbor_future = self.resource_manager._get_interpolated_state(neighbor_trajectory, future_time)
        
        if not neighbor_future:
            return False
        
        # 检查是否存在位置交换趋势
        # ego车辆当前位置 -> neighbor未来位置
        ego_to_neighbor_future = math.sqrt(
            (ego_state.x - neighbor_future.x)**2 + (ego_state.y - neighbor_future.y)**2)
        
        # neighbor当前位置 -> ego当前位置
        neighbor_to_ego = math.sqrt(
            (neighbor_current.x - ego_state.x)**2 + (neighbor_current.y - ego_state.y)**2)
        
        # 如果两个距离都很小，可能存在交换冲突
        threshold = 3.0
        return ego_to_neighbor_future < threshold and neighbor_to_ego < threshold
    
    def _heuristic(self, state: VehicleState, goal: VehicleState) -> float:
        """启发函数"""
        dx = goal.x - state.x
        dy = goal.y - state.y
        distance = math.sqrt(dx*dx + dy*dy)
        
        goal_heading = math.atan2(dy, dx)
        heading_diff = abs(math.atan2(
            math.sin(state.theta - goal_heading), 
            math.cos(state.theta - goal_heading)
        ))
        
        return distance + 1.5 * heading_diff
    
    def _compute_cost(self, state1: VehicleState, state2: VehicleState) -> float:
        """计算运动成本"""
        motion_cost = math.sqrt((state2.x - state1.x)**2 + (state2.y - state1.y)**2)
        speed_change_cost = self.params.wv * abs(state2.v - state1.v)
        direction_cost = self.params.wδ * abs(state2.theta - state1.theta)
        
        return motion_cost + speed_change_cost + direction_cost
    
    def _is_goal_reached(self, node: HybridNode, goal: VehicleState) -> bool:
        """目标达到检查"""
        distance = math.sqrt(
            (node.state.x - goal.x)**2 + (node.state.y - goal.y)**2)
        return distance < 3.0
    
    def _reconstruct_path(self, node: HybridNode) -> List[VehicleState]:
        """重构路径"""
        path = []
        current = node
        while current:
            path.append(current.state)
            current = current.parent
        return path[::-1]
    
    def _optimize_trajectory(self, trajectory: List[VehicleState]) -> List[VehicleState]:
        """轨迹优化（简化版本）"""
        # 这里可以集成QP优化，暂时返回原轨迹
        return trajectory
    
    def _replan_with_constraints(self) -> bool:
        """带约束的重规划"""
        # 降低优先级或调整策略后重新规划
        # 简化实现：等待一段时间后重试
        time.sleep(0.1)  # 在实际系统中应该是异步的
        return self.plan_trajectory_distributed(priority_score=0.5)
    
    def get_current_state(self, current_time: float) -> Optional[VehicleState]:
        """获取当前时刻的状态"""
        if not self.trajectory:
            return self.current_state
        
        # ✅ 使用增强的插值方法
        return self.resource_manager._get_interpolated_state(self.trajectory, current_time)

# ================================================================================================
# 分布式协调系统
# ================================================================================================

class DistributedCoordinationSystem:
    """分布式协调系统主控制器"""
    
    def __init__(self, environment: Environment, params: VehicleParameters):
        self.environment = environment
        self.params = params
        
        # 车辆代理管理
        self.vehicle_agents: Dict[str, DistributedVehicleAgent] = {}
        self.active_agents: List[str] = []
        
        # 全局统计
        self.global_stats = {
            'total_vehicles': 0,
            'successful_plans': 0,
            'failed_plans': 0,
            'average_planning_time': 0.0,
            'conflicts_resolved': 0
        }
        
        # 协调策略
        self.coordination_strategy = NegotiationStrategy.HYBRID
        
    def add_vehicle(self, vehicle_id: str, start_state: VehicleState, 
                   goal_state: VehicleState, priority_score: float = 1.0) -> bool:
        """添加车辆到系统"""
        if vehicle_id in self.vehicle_agents:
            return False
        
        agent = DistributedVehicleAgent(vehicle_id, self.environment, self.params)
        agent.set_task(start_state, goal_state)
        agent.priority_score = priority_score
        
        self.vehicle_agents[vehicle_id] = agent
        self.global_stats['total_vehicles'] += 1
        
        # 建立与现有车辆的通信连接
        for existing_id, existing_agent in self.vehicle_agents.items():
            if existing_id != vehicle_id:
                agent.add_neighbor(existing_agent)
                existing_agent.add_neighbor(agent)
        
        return True
    
    def plan_all_vehicles(self) -> Dict[str, bool]:
        """✅ 为所有车辆进行分布式规划 - 增强邻居信息更新"""
        results = {}
        
        # 使用优先级排序
        sorted_agents = sorted(
            self.vehicle_agents.items(),
            key=lambda x: getattr(x[1], 'priority_score', 0.0),
            reverse=True
        )
        
        for vehicle_id, agent in sorted_agents:
            start_time = time.time()
            
            # ✅ 在规划前更新所有邻居的最新轨迹信息
            self._update_neighbor_trajectories(agent)
            
            success = agent.plan_trajectory_distributed(
                getattr(agent, 'priority_score', 1.0)
            )
            
            planning_time = time.time() - start_time
            
            results[vehicle_id] = success
            
            if success:
                self.global_stats['successful_plans'] += 1
                self.active_agents.append(vehicle_id)
            else:
                self.global_stats['failed_plans'] += 1
            
            # 更新平均规划时间
            total_time = (self.global_stats['average_planning_time'] * 
                         (self.global_stats['successful_plans'] + self.global_stats['failed_plans'] - 1) + 
                         planning_time)
            self.global_stats['average_planning_time'] = total_time / (
                self.global_stats['successful_plans'] + self.global_stats['failed_plans']
            )
        
        return results
    
    def _update_neighbor_trajectories(self, agent: DistributedVehicleAgent):
        """✅ 更新代理的邻居轨迹信息"""
        for neighbor_id, neighbor_agent in agent.neighbor_agents.items():
            if neighbor_agent.trajectory:
                neighbor_info = {
                    'priority_score': getattr(neighbor_agent, 'priority_score', 0.0),
                    'current_state': neighbor_agent.current_state,
                    'planning_status': neighbor_agent.planning_status,
                    'trajectory': neighbor_agent.trajectory  # ✅ 关键：传递完整轨迹
                }
                agent.resource_manager.update_neighbor_info(neighbor_id, neighbor_info)
    
    def simulate_step(self, current_time: float, dt: float):
        """仿真步进"""
        for agent_id in self.active_agents[:]:
            agent = self.vehicle_agents[agent_id]
            current_state = agent.get_current_state(current_time)
            
            if current_state:
                agent.current_state = current_state
                
                # 检查是否到达目标
                if agent.goal_state:
                    distance = math.sqrt(
                        (current_state.x - agent.goal_state.x)**2 +
                        (current_state.y - agent.goal_state.y)**2
                    )
                    if distance < 2.0:
                        agent.planning_status = "completed"
                        self.active_agents.remove(agent_id)
            else:
                # 轨迹执行完成
                agent.planning_status = "completed"
                if agent_id in self.active_agents:
                    self.active_agents.remove(agent_id)
    
    def get_all_trajectories(self) -> Dict[str, List[VehicleState]]:
        """获取所有车辆轨迹"""
        trajectories = {}
        for vehicle_id, agent in self.vehicle_agents.items():
            if agent.trajectory:
                trajectories[vehicle_id] = agent.trajectory
        return trajectories
    
    def print_statistics(self):
        """打印系统统计信息"""
        print("\n=== 分布式协调系统统计 ===")
        print(f"总车辆数: {self.global_stats['total_vehicles']}")
        print(f"规划成功: {self.global_stats['successful_plans']}")
        print(f"规划失败: {self.global_stats['failed_plans']}")
        
        if self.global_stats['total_vehicles'] > 0:
            success_rate = (self.global_stats['successful_plans'] / 
                          self.global_stats['total_vehicles'] * 100)
            print(f"成功率: {success_rate:.1f}%")
        
        print(f"平均规划时间: {self.global_stats['average_planning_time']:.3f}s")

# ================================================================================================
# 可视化和动画模块
# ================================================================================================

class DistributedVisualization:
    """分布式系统可视化器"""
    
    def __init__(self, coord_system: DistributedCoordinationSystem, trajectories: Dict[str, List[VehicleState]]):
        self.coord_system = coord_system
        self.trajectories = trajectories
        self.environment = coord_system.environment
        self.params = coord_system.params
        
        # 计算时间范围
        self.max_time = 0.0
        if trajectories:
            self.max_time = max(
                max(state.t for state in traj) if traj else 0.0
                for traj in trajectories.values()
            )
        
        # 颜色管理
        self.vehicle_colors = {}
        colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'cyan', 'magenta', 'yellow']
        for i, vehicle_id in enumerate(trajectories.keys()):
            self.vehicle_colors[vehicle_id] = colors[i % len(colors)]
    
    def create_animation(self, filename=None, fps=10, duration_limit=None) -> animation.FuncAnimation:
        """创建分布式系统动画"""
        if not self.trajectories:
            print("没有轨迹数据可用于动画")
            return None
        
        # 限制动画时长
        if duration_limit:
            self.max_time = min(self.max_time, duration_limit)
        
        print(f"创建分布式协调系统动画 (时长: {self.max_time:.1f}s)")
        
        # 创建图形布局
        fig = plt.figure(figsize=(20, 12))
        gs = plt.GridSpec(2, 3, width_ratios=[2, 1, 1], height_ratios=[2, 1], 
                         hspace=0.3, wspace=0.3)
        
        # 子图
        ax_main = fig.add_subplot(gs[:, 0])      # 主视图
        ax_stats = fig.add_subplot(gs[0, 1])     # 统计信息
        ax_negotiation = fig.add_subplot(gs[0, 2])  # 协商状态
        ax_performance = fig.add_subplot(gs[1, 1:]) # 性能曲线
        
        def animate(frame):
            current_time = frame * 0.2
            
            # 清除所有子图
            for ax in [ax_main, ax_stats, ax_negotiation, ax_performance]:
                ax.clear()
            
            # 1. 主视图 - 车辆和轨迹
            self._draw_main_view(ax_main, current_time)
            
            # 2. 统计面板
            self._draw_statistics_panel(ax_stats, current_time)
            
            # 3. 协商状态
            self._draw_negotiation_status(ax_negotiation, current_time)
            
            # 4. 性能曲线
            self._draw_performance_curves(ax_performance, current_time)
            
            return []
        
        frames = int(self.max_time / 0.2) + 5
        anim = animation.FuncAnimation(fig, animate, frames=frames, interval=100, blit=False)
        
        # 保存GIF
        if filename:
            self.save_animation(anim, filename, fps)
        
        return anim
    
    def _draw_main_view(self, ax, current_time):
        """绘制主视图"""
        # 绘制环境
        self._draw_environment(ax)
        
        # 绘制历史轨迹
        self._draw_trajectory_traces(ax, current_time)
        
        # 绘制当前车辆
        active_vehicles = self._draw_current_vehicles(ax, current_time)
        
        # 绘制资源块冲突（可选）
        self._draw_resource_conflicts(ax, current_time)
        
        # 设置标题和范围
        ax.set_title(f'分布式多车协调系统\n时间: {current_time:.1f}s | 活跃车辆: {active_vehicles}', 
                    fontsize=14, fontweight='bold')
        ax.set_xlim(0, self.environment.size)
        ax.set_ylim(0, self.environment.size)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
    
    def _draw_environment(self, ax):
        """绘制环境和障碍物"""
        # 绘制障碍物
        obs_y, obs_x = np.where(self.environment.obstacle_map)
        if len(obs_x) > 0:
            ax.scatter(obs_x, obs_y, c='darkred', s=4, alpha=0.8, label='障碍物')
        
        # 绘制边界
        ax.plot([0, self.environment.size, self.environment.size, 0, 0],
                [0, 0, self.environment.size, self.environment.size, 0],
                'k-', linewidth=2, alpha=0.5)
    
    def _draw_trajectory_traces(self, ax, current_time):
        """绘制轨迹痕迹"""
        for vehicle_id, trajectory in self.trajectories.items():
            if not trajectory:
                continue
                
            # 获取当前时间之前的轨迹点
            past_states = [s for s in trajectory if s.t <= current_time]
            
            if len(past_states) > 1:
                xs = [s.x for s in past_states]
                ys = [s.y for s in past_states]
                color = self.vehicle_colors.get(vehicle_id, 'gray')
                ax.plot(xs, ys, color=color, alpha=0.6, linewidth=2, 
                       label=f'V{vehicle_id} 轨迹')
    
    def _draw_current_vehicles(self, ax, current_time):
        """绘制当前车辆位置"""
        active_count = 0
        
        for vehicle_id, trajectory in self.trajectories.items():
            current_state = self._get_interpolated_state(trajectory, current_time)
            
            if current_state:
                active_count += 1
                color = self.vehicle_colors.get(vehicle_id, 'gray')
                
                # 绘制车辆
                self._draw_vehicle(ax, current_state, color)
                
                # 绘制车辆ID
                ax.text(current_state.x + 2, current_state.y + 2, f'V{vehicle_id}',
                       fontsize=8, fontweight='bold', color=color,
                       bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.7))
                
                # 绘制速度向量
                arrow_length = current_state.v * 2
                dx = arrow_length * math.cos(current_state.theta)
                dy = arrow_length * math.sin(current_state.theta)
                ax.arrow(current_state.x, current_state.y, dx, dy,
                        head_width=1.0, head_length=1.0, fc=color, ec=color, alpha=0.7)
        
        return active_count
    
    def _draw_resource_conflicts(self, ax, current_time):
        """绘制资源冲突区域"""
        # 简化版本：标记潜在冲突点
        conflict_points = []
        vehicle_positions = {}
        
        for vehicle_id, trajectory in self.trajectories.items():
            state = self._get_interpolated_state(trajectory, current_time)
            if state:
                vehicle_positions[vehicle_id] = state
        
        # 检查车辆间距离
        vehicle_ids = list(vehicle_positions.keys())
        for i in range(len(vehicle_ids)):
            for j in range(i+1, len(vehicle_ids)):
                v1_state = vehicle_positions[vehicle_ids[i]]
                v2_state = vehicle_positions[vehicle_ids[j]]
                
                distance = math.sqrt((v1_state.x - v2_state.x)**2 + 
                                   (v1_state.y - v2_state.y)**2)
                
                if distance < 10:  # 冲突距离阈值
                    # 绘制冲突警告圆圈
                    center_x = (v1_state.x + v2_state.x) / 2
                    center_y = (v1_state.y + v2_state.y) / 2
                    circle = patches.Circle((center_x, center_y), radius=distance/2,
                                          color='red', alpha=0.2, linestyle='--')
                    ax.add_patch(circle)
    
    def _draw_vehicle(self, ax, state, color):
        """绘制车辆"""
        length, width = self.params.length, self.params.width
        
        cos_theta, sin_theta = math.cos(state.theta), math.sin(state.theta)
        rotation = np.array([[cos_theta, -sin_theta], [sin_theta, cos_theta]])
        
        # 车辆矩形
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
    
    def _draw_statistics_panel(self, ax, current_time):
        """绘制统计信息面板"""
        ax.set_title('系统统计', fontsize=12, fontweight='bold')
        
        # 计算实时统计
        active_vehicles = sum(1 for traj in self.trajectories.values() 
                            if self._get_interpolated_state(traj, current_time) is not None)
        
        completed_vehicles = sum(1 for traj in self.trajectories.values()
                               if traj and traj[-1].t <= current_time)
        
        total_vehicles = len(self.trajectories)
        
        # 计算平均速度
        avg_speed = 0.0
        speed_count = 0
        for traj in self.trajectories.values():
            state = self._get_interpolated_state(traj, current_time)
            if state:
                avg_speed += state.v
                speed_count += 1
        avg_speed = avg_speed / max(1, speed_count)
        
        stats_text = f"""
分布式协调系统状态
{'='*25}

总车辆数:     {total_vehicles:3d}
活跃车辆:     {active_vehicles:3d}
已完成:       {completed_vehicles:3d}

平均速度:     {avg_speed:5.1f} m/s
系统时间:     {current_time:5.1f} s

规划成功率:   {self.coord_system.global_stats['successful_plans']}/{total_vehicles}
平均规划时间: {self.coord_system.global_stats['average_planning_time']:.3f}s
        """
        
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    def _draw_negotiation_status(self, ax, current_time):
        """绘制协商状态"""
        ax.set_title('分布式协商状态', fontsize=12, fontweight='bold')
        
        # 模拟协商活动（基于车辆接近程度）
        negotiation_pairs = []
        active_vehicles = {}
        
        for vehicle_id, traj in self.trajectories.items():
            state = self._get_interpolated_state(traj, current_time)
            if state:
                active_vehicles[vehicle_id] = state
        
        # 检查需要协商的车辆对
        vehicle_ids = list(active_vehicles.keys())
        for i in range(len(vehicle_ids)):
            for j in range(i+1, len(vehicle_ids)):
                v1_id, v2_id = vehicle_ids[i], vehicle_ids[j]
                v1_state, v2_state = active_vehicles[v1_id], active_vehicles[v2_id]
                
                distance = math.sqrt((v1_state.x - v2_state.x)**2 + 
                                   (v1_state.y - v2_state.y)**2)
                
                if distance < 15:  # 协商距离阈值
                    negotiation_pairs.append((v1_id, v2_id, distance))
        
        # 显示协商状态
        if negotiation_pairs:
            negotiation_text = "活跃协商:\n" + "="*15 + "\n"
            for i, (v1, v2, dist) in enumerate(negotiation_pairs[:5]):  # 最多显示5个
                status = "协商中" if dist < 10 else "监控中"
                negotiation_text += f"V{v1} ↔ V{v2}\n距离: {dist:.1f}m\n状态: {status}\n\n"
        else:
            negotiation_text = "系统运行正常\n无需协商"
        
        ax.text(0.05, 0.95, negotiation_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top',
               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    def _draw_performance_curves(self, ax, current_time):
        """绘制性能曲线"""
        ax.set_title('系统性能趋势', fontsize=12, fontweight='bold')
        
        # 生成时间序列数据
        time_points = np.arange(0, current_time + 0.1, 0.5)
        active_counts = []
        avg_speeds = []
        
        for t in time_points:
            # 计算该时刻的活跃车辆数
            active_count = sum(1 for traj in self.trajectories.values() 
                             if self._get_interpolated_state(traj, t) is not None)
            active_counts.append(active_count)
            
            # 计算平均速度
            speeds = []
            for traj in self.trajectories.values():
                state = self._get_interpolated_state(traj, t)
                if state:
                    speeds.append(state.v)
            avg_speeds.append(np.mean(speeds) if speeds else 0)
        
        # 绘制曲线
        if len(time_points) > 1:
            ax.plot(time_points, active_counts, 'b-', label='活跃车辆数', linewidth=2)
            
            # 双Y轴显示平均速度
            ax2 = ax.twinx()
            ax2.plot(time_points, avg_speeds, 'r--', label='平均速度 (m/s)', linewidth=2)
            
            # 当前时间线
            ax.axvline(x=current_time, color='black', linestyle=':', alpha=0.7)
            
            ax.set_xlabel('时间 (s)')
            ax.set_ylabel('活跃车辆数', color='b')
            ax2.set_ylabel('平均速度 (m/s)', color='r')
            ax.legend(loc='upper left')
            ax2.legend(loc='upper right')
            ax.grid(True, alpha=0.3)
        else:
            ax.text(0.5, 0.5, '等待数据...', ha='center', va='center', transform=ax.transAxes)
    
    def _get_interpolated_state(self, trajectory: List[VehicleState], target_time: float) -> Optional[VehicleState]:
        """获取插值状态"""
        if not trajectory:
            return None
        
        if target_time <= trajectory[0].t:
            return trajectory[0]
        elif target_time >= trajectory[-1].t:
            return None  # 轨迹已完成
        
        for i in range(len(trajectory) - 1):
            if trajectory[i].t <= target_time <= trajectory[i+1].t:
                t1, t2 = trajectory[i].t, trajectory[i+1].t
                
                if abs(t2 - t1) < 1e-6:
                    return trajectory[i]
                
                alpha = (target_time - t1) / (t2 - t1)
                
                # 角度插值处理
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
    
    def save_animation(self, anim, filename, fps=10):
        """保存动画为GIF"""
        if not filename.endswith('.gif'):
            filename += '.gif'
        
        try:
            writer = PillowWriter(fps=fps)
            anim.save(filename, writer=writer)
            print(f"动画已保存: {filename}")
            return filename
        except Exception as e:
            print(f"保存动画失败: {e}")
            return None

def create_scenarios_from_map_data(map_data):
    """从地图数据创建车辆场景 - 兼容原有order.py格式，集成智能优先级"""
    scenarios = []
    
    if not map_data:
        return create_test_scenarios()
    
    start_points = map_data.get("start_points", [])
    end_points = map_data.get("end_points", [])
    point_pairs = map_data.get("point_pairs", [])
    
    # 兼容teleport_points格式（来自lifelong_order.py）
    teleport_points = map_data.get("teleport_points", [])
    if teleport_points and not start_points:
        start_points = teleport_points
        end_points = teleport_points
        
        # 自动生成配对
        point_pairs = []
        for i in range(min(3, len(teleport_points))):
            for j in range(i+1, min(i+2, len(teleport_points))):
                point_pairs.append({"start_id": teleport_points[i]["id"], 
                                  "end_id": teleport_points[j]["id"]})
    
    # 兼容portals格式
    portals = map_data.get("portals", [])
    if portals and not start_points:
        start_points = portals
        end_points = portals
        
        # 为portals生成交叉配对
        point_pairs = []
        for i in range(min(4, len(portals))):
            start_portal = portals[i]
            # 选择距离适中的目标portal
            for j in range(len(portals)):
                if i != j:
                    end_portal = portals[j]
                    distance = math.sqrt((start_portal["x"] - end_portal["x"])**2 + 
                                       (start_portal["y"] - end_portal["y"])**2)
                    if 20 < distance < 80:  # 合适的距离范围
                        point_pairs.append({"start_id": start_portal["id"], 
                                          "end_id": end_portal["id"]})
                        break
    
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
    
    # 创建初始场景
    initial_scenarios = []
    for i, pair in enumerate(point_pairs):
        start_point = next((p for p in start_points if p["id"] == pair["start_id"]), None)
        end_point = next((p for p in end_points if p["id"] == pair["end_id"]), None)
        
        if start_point and end_point:
            # 计算朝向
            dx = end_point["x"] - start_point["x"]
            dy = end_point["y"] - start_point["y"]
            theta = math.atan2(dy, dx)
            
            start_state = VehicleState(
                start_point["x"], start_point["y"], 
                start_point.get("theta", theta), 3.0, 0.0
            )
            goal_state = VehicleState(
                end_point["x"], end_point["y"], 
                end_point.get("theta", theta), 2.0, 0.0
            )
            
            # 准备智能优先级分配的场景格式
            scenario = {
                'id': i + 1,
                'start': start_state,
                'goal': goal_state,
                'priority': 1.0,  # 将被智能系统重新分配
                'color': colors[i % len(colors)],
                'description': f'Vehicle {i+1} (P{pair["start_id"]}->P{pair["end_id"]})'
            }
            initial_scenarios.append(scenario)
    
    if not initial_scenarios:
        return create_test_scenarios()
    
    # 应用智能优先级分配（如果可用）
    if HAS_PRIORITY_SYSTEM:
        print("  应用智能优先级分配算法...")
        
        try:
            # 创建智能优先级分配器（无需环境对象）
            assigner = IntelligentPriorityAssigner(environment=None)
            
            # 使用智能优先级系统
            sorted_scenarios = assigner.assign_intelligent_priorities(
                initial_scenarios, prefer_mis_batch=True
            )
            
            # 将优先级映射到0-1范围
            for scenario in sorted_scenarios:
                # priority字段已经是1-10的整数，映射到0.1-1.0
                scenario['priority'] = scenario['priority'] / 10.0
                scenario['id'] = str(scenario['id'])  # 确保ID是字符串
            
            print(f"  智能优先级分配完成: MIS首批{sum(1 for s in sorted_scenarios if s['mis_first_batch'])}辆车辆")
            return sorted_scenarios
            
        except Exception as e:
            print(f"  智能优先级分配失败: {e}")
            print("  使用默认优先级分配")
    
    # 默认优先级分配
    for i, scenario in enumerate(initial_scenarios):
        scenario['priority'] = 0.5 + 0.3 * np.random.random()  # 随机优先级
        scenario['id'] = str(scenario['id'])
    
    return initial_scenarios

def create_test_scenarios():
    """创建默认测试场景"""
    scenarios = [
        {
            'id': '1',
            'start': VehicleState(10, 10, 0, 3.0, 0.0),
            'goal': VehicleState(80, 80, 0, 2.0, 0.0),
            'priority': 0.8,
            'color': 'red',
            'description': 'Test Vehicle 1'
        },
        {
            'id': '2', 
            'start': VehicleState(80, 10, math.pi/2, 3.0, 0.0),
            'goal': VehicleState(10, 80, math.pi/2, 2.0, 0.0),
            'priority': 0.9,
            'color': 'blue', 
            'description': 'Test Vehicle 2'
        },
        {
            'id': '3',
            'start': VehicleState(10, 80, -math.pi/2, 3.0, 0.0),
            'goal': VehicleState(80, 10, -math.pi/2, 2.0, 0.0),
            'priority': 0.7,
            'color': 'green',
            'description': 'Test Vehicle 3'
        }
    ]
    return scenarios

def interactive_map_selection():
    """交互式地图选择 - 复用原有order.py功能"""
    json_files = [f for f in os.listdir('.') if f.endswith('.json')]
    
    if not json_files:
        print("当前目录没有找到JSON地图文件，正在创建测试地图...")
        create_test_map()
        json_files = [f for f in os.listdir('.') if f.endswith('.json')]
    
    if not json_files:
        return None
    
    print(f"\n发现 {len(json_files)} 个JSON地图文件:")
    for i, file in enumerate(json_files):
        print(f"  {i+1}. {file}")
    
    while True:
        try:
            choice = input(f"\n请选择地图文件 (1-{len(json_files)}) 或按Enter使用第1个: ").strip()
            if choice == "":
                return json_files[0]
            
            choice_idx = int(choice) - 1
            if 0 <= choice_idx < len(json_files):
                return json_files[choice_idx]
            else:
                print(f"请输入 1-{len(json_files)} 之间的数字")
        except ValueError:
            print("请输入有效的数字")

def create_test_map():
    """创建测试地图 - 兼容多种格式"""
    W, H = 100, 100
    grid = [[0 for _ in range(W)] for _ in range(H)]
    
    # 添加一些障碍物（模拟建筑物）
    # 中央圆环
    center_x, center_y = W//2, H//2
    for i in range(W):
        for j in range(H):
            dist_to_center = math.sqrt((i - center_x)**2 + (j - center_y)**2)
            if 15 < dist_to_center < 20:  # 环形障碍
                grid[j][i] = 1
    
    # 四个角落的障碍物
    for i in range(20, 30):
        for j in range(20, 30):
            grid[j][i] = 1
            grid[j][W-i-1] = 1
            grid[H-j-1][i] = 1
            grid[H-j-1][W-i-1] = 1
    
    test_map = {
        "map_info": {
            "name": "Distributed_Test_Map",
            "width": W,
            "height": H,
            "description": "分布式系统测试地图"
        },
        "resolution": 1.0,
        "grid": grid,
        
        # 兼容多种portal格式
        "portals": [
            {"id": 1, "x": 10, "y": 50, "theta": 0},      # 西
            {"id": 2, "x": 90, "y": 50, "theta": 3.14},   # 东
            {"id": 3, "x": 50, "y": 10, "theta": 1.57},   # 南
            {"id": 4, "x": 50, "y": 90, "theta": -1.57},  # 北
            {"id": 5, "x": 20, "y": 80, "theta": -0.785}, # 西北
            {"id": 6, "x": 80, "y": 20, "theta": 2.356}   # 东南
        ],
        
        # 兼容原有start_points/end_points格式
        "start_points": [
            {"id": 1, "x": 10, "y": 50},
            {"id": 2, "x": 90, "y": 50},
            {"id": 3, "x": 50, "y": 10},
            {"id": 4, "x": 50, "y": 90}
        ],
        "end_points": [
            {"id": 1, "x": 90, "y": 50},
            {"id": 2, "x": 10, "y": 50},
            {"id": 3, "x": 50, "y": 90},
            {"id": 4, "x": 50, "y": 10}
        ],
        "point_pairs": [
            {"start_id": 1, "end_id": 1},
            {"start_id": 2, "end_id": 2},
            {"start_id": 3, "end_id": 3},
            {"start_id": 4, "end_id": 4}
        ]
    }
    
    filename = "distributed_test_map.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(test_map, f, indent=2, ensure_ascii=False)
    
    print(f"✅ 创建测试地图: {filename}")
    return filename

# ================================================================================================
# 辅助函数
# ================================================================================================

def main():
    """主函数 - 分布式系统演示，使用原有地图格式，包含轨迹预览"""
    print("分布式多车协调轨迹规划系统演示")
    print("基于IEEE TITs论文 + 分布式资源协商 + 可视化")
    print("✅ 修复版本：解决交换冲突未检测问题")
    print("=" * 60)
    
    # 交互式选择地图
    map_file = interactive_map_selection()
    if not map_file:
        print("未找到合适的地图文件")
        return
    
    print(f"\n使用地图文件: {map_file}")
    
    # 创建环境和参数
    environment = Environment(size=100)
    map_data = environment.load_from_json(map_file)
    
    if not map_data:
        print("地图加载失败")
        return
    
    params = VehicleParameters()
    
    # 创建分布式协调系统
    coord_system = DistributedCoordinationSystem(environment, params)
    
    # 从地图数据创建车辆场景
    scenarios = create_scenarios_from_map_data(map_data)
    
    print(f"\n从地图生成 {len(scenarios)} 个车辆场景:")
    for scenario in scenarios:
        start = scenario['start']
        goal = scenario['goal']
        priority_info = f" (优先级: {scenario['priority']:.2f}"
        if 'mis_first_batch' in scenario:
            priority_info += f", MIS首批: {scenario['mis_first_batch']}"
        priority_info += ")"
        print(f"  {scenario['description']}: ({start.x:.0f},{start.y:.0f}) -> ({goal.x:.0f},{goal.y:.0f}){priority_info}")
    
    print(f"\n添加车辆到分布式系统...")
    
    # 添加车辆
    added_count = 0
    for scenario in scenarios:
        success = coord_system.add_vehicle(
            scenario['id'],
            scenario['start'],
            scenario['goal'],
            scenario['priority']
        )
        if success:
            added_count += 1
            print(f"  ✅ 车辆 {scenario['id']} 添加成功")
        else:
            print(f"  ❌ 车辆 {scenario['id']} 添加失败")
    
    if added_count == 0:
        print("没有成功添加任何车辆")
        return
    
    print(f"\n开始分布式协调规划 ({added_count} 辆车)...")
    print("✅ 核心修复特性：")
    print("  - 精确时空冲突检测 (高精度时间插值)")
    print("  - 交换冲突预测 (轨迹交叉检测)")
    print("  - 增强分布式协商 (包含动态冲突处理)")
    print("  - 完整邻居轨迹信息交换")
    
    # 执行规划
    start_time = time.time()
    results = coord_system.plan_all_vehicles()
    total_time = time.time() - start_time
    
    print(f"\n规划完成，总用时: {total_time:.2f}s")
    
    # 显示结果
    print("\n规划结果:")
    success_count = 0
    for vehicle_id, success in results.items():
        status = "成功" if success else "失败"
        if success:
            success_count += 1
        print(f"  车辆 {vehicle_id}: {status}")
    
    # 显示统计信息
    coord_system.print_statistics()
    
    # 获取轨迹
    trajectories = coord_system.get_all_trajectories()
    print(f"\n生成轨迹数: {len(trajectories)}")
    
    trajectory_info = []
    for vehicle_id, trajectory in trajectories.items():
        print(f"  车辆 {vehicle_id}: {len(trajectory)} 个轨迹点")
        if trajectory:
            duration = trajectory[-1].t - trajectory[0].t
            distance = sum(
                math.sqrt((trajectory[i+1].x - trajectory[i].x)**2 + 
                         (trajectory[i+1].y - trajectory[i].y)**2)
                for i in range(len(trajectory)-1)
            )
            trajectory_info.append({
                'id': vehicle_id,
                'duration': duration,
                'distance': distance,
                'avg_speed': distance / duration if duration > 0 else 0
            })
    
    if trajectory_info:
        print(f"\n轨迹统计:")
        print(f"  平均行程时间: {np.mean([t['duration'] for t in trajectory_info]):.1f}s")
        print(f"  平均行程距离: {np.mean([t['distance'] for t in trajectory_info]):.1f}m") 
        print(f"  平均行驶速度: {np.mean([t['avg_speed'] for t in trajectory_info]):.1f}m/s")
    
    # 成功率分析
    if len(results) > 0:
        success_rate = success_count / len(results) * 100
        print(f"\n系统性能:")
        print(f"  规划成功率: {success_rate:.1f}%")
        print(f"  平均单车规划时间: {total_time/len(results):.3f}s")
    
    # 冲突检测验证
    print(f"\n✅ 修复验证:")
    print(f"  交换冲突检测: 已启用精确时空插值")
    print(f"  轨迹信息交换: 完整邻居轨迹共享")
    print(f"  动态协商机制: 静态+动态冲突处理")
    
    if trajectories and success_count > 0:
        print(f"\n========== 创建分布式系统动画 ==========")
        print("显示修复后的交换冲突检测效果...")
        
        # 创建可视化器
        visualizer = DistributedVisualization(coord_system, trajectories)
        
        # 询问是否创建动画
        while True:
            user_choice = input("\n请选择下一步操作:\n  1) 创建动画并保存GIF\n  2) 仅显示动画(不保存)\n  3) 退出\n请输入 1, 2, 或 3: ").strip()
            
            if user_choice == '1':
                from datetime import datetime
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                gif_filename = f"distributed_fixed_{environment.map_name}_{timestamp}.gif"
                anim = visualizer.create_animation(filename=gif_filename, fps=10, duration_limit=60.0)
                if anim:
                    plt.tight_layout()
                    plt.show()
                break
            elif user_choice == '2':
                anim = visualizer.create_animation(fps=10, duration_limit=60.0)
                if anim:
                    plt.tight_layout()
                    plt.show()
                break
            elif user_choice == '3':
                print("退出程序")
                break
            else:
                print("请输入有效选择 (1, 2, 或 3)")
    else:
        print("\n⚠️ 没有成功的轨迹，跳过可视化")
    
    print("\n" + "="*60)
    print("分布式协调系统演示完成!")
    print("✅ 主要修复特性:")
    print("  - 解决了交换冲突未检测问题")
    print("  - 复用了原有地图格式和导入功能")
    print("  - 集成了智能优先级分配系统")  
    print("  - 车辆端独立规划和资源协商") 
    print("  - 保持了V-Hybrid A*数学模型完整性")
    print("  - 支持多种地图格式 (portals/teleport_points/start_points)")
    print("  - 实时可视化和GIF动画保存")
    print("  - 分布式冲突解决和性能监控")
    print("  - 精确时空冲突检测和轨迹插值")

if __name__ == "__main__":
    main()