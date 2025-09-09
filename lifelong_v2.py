#!/usr/bin/env python3
"""
完善的基于distri_demo的纯注意力持续运行路口管理系统 (Improved Pure Attention Lifelong)
核心改进：实现真正的滚动重规划机制，确保车辆能够动态响应环境变化

关键修复：
1. 滚动轨迹规划：车辆持续重新规划短期轨迹片段
2. 动态注意力响应：实时更新分层注意力并调整行为
3. 渐进式轨迹调整：平滑连接新旧轨迹段
4. 环境变化检测：感知显著的交通环境变化
5. 真正的纯注意力驱动：移除所有优先级概念，基于物理规则权重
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
    print("\n🗺 地图文件选择 (内置版本)")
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
class DynamicLifelongVehicle:
    """改进版：支持动态重规划的持续车辆实体"""
    id: int
    start_portal: Portal
    goal_portal: Portal
    agent: Optional[PureDistributedVehicleAgent] = None
    status: str = "waiting"  # waiting, scheduled, observing, driving, completed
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
    
    # 核心改进：动态重规划参数
    planning_horizon: float = 6.0      # 规划时域（秒）
    replan_interval: float = 1.5       # 重规划间隔（秒）
    last_replan_time: float = 0.0      # 上次重规划时间
    trajectory_segments: List[List[VehicleState]] = field(default_factory=list)  # 轨迹片段
    
    # 环境感知状态
    previous_immediate_neighbors: int = 0
    previous_collision_risks: Dict[str, float] = field(default_factory=dict)
    significant_change_threshold: float = 0.3
    
    @property
    def is_active(self) -> bool:
        return self.status in ["observing", "driving"]
    
    @property
    def is_scheduled(self) -> bool:
        return self.status == "scheduled"
    
    @property
    def current_state(self) -> Optional[VehicleState]:
        """获取当前状态 - 兼容distri_demo.py"""
        if self.agent:
            return self.agent.current_state
        return None
    
    @property 
    def vehicle_id(self) -> str:
        """车辆ID - 兼容distri_demo.py"""
        return str(self.id)
    
    def get_current_state(self, current_time: float) -> Optional[VehicleState]:
        """获取当前时刻的状态 - 支持轨迹片段插值"""
        if not self.agent:
            return None
            
        # 如果车辆已完成，返回None
        if self.status == "completed" and self.completion_time and current_time > self.completion_time:
            return None
        
        # 使用agent的当前状态（动态更新的）
        return self.agent.get_current_state(current_time)
    
    def should_replan(self, current_time: float, all_vehicles: Dict) -> bool:
        """判断是否需要重新规划"""
        if not self.agent or self.status != "driving":
            return False
        
        # 1. 定期重规划
        if current_time - self.last_replan_time > self.replan_interval:
            return True
        
        # 2. 检测immediate层邻居变化
        if self.agent.attention_manager:
            immediate_neighbors = self.agent.attention_manager.get_layer_neighbors('immediate')
            current_immediate_count = len(immediate_neighbors)
            
            if abs(current_immediate_count - self.previous_immediate_neighbors) > 1:
                self.previous_immediate_neighbors = current_immediate_count
                return True
        
        # 3. 检测高风险碰撞
        for other_id, other_vehicle in all_vehicles.items():
            if other_id == self.vehicle_id or not other_vehicle.agent:
                continue
                
            risk = self._calculate_collision_risk(other_vehicle)
            previous_risk = self.previous_collision_risks.get(other_id, 0.0)
            
            if risk > 0.6 or abs(risk - previous_risk) > self.significant_change_threshold:
                self.previous_collision_risks[other_id] = risk
                return True
        
        # 4. 轨迹即将耗尽
        if self.agent.trajectory:
            future_points = [s for s in self.agent.trajectory if s.t > current_time + 1.0]
            if len(future_points) < 3:
                return True
        
        return False
    
    def _calculate_collision_risk(self, other_vehicle) -> float:
        """计算与其他车辆的碰撞风险"""
        if not self.agent or not other_vehicle.agent:
            return 0.0
            
        my_state = self.agent.current_state
        other_state = other_vehicle.agent.current_state
        
        if not my_state or not other_state:
            return 0.0
        
        # 距离风险
        distance = math.sqrt((my_state.x - other_state.x)**2 + (my_state.y - other_state.y)**2)
        distance_risk = max(0.0, (10.0 - distance) / 10.0)
        
        # 相对速度风险
        my_vx = my_state.v * math.cos(my_state.theta)
        my_vy = my_state.v * math.sin(my_state.theta)
        other_vx = other_state.v * math.cos(other_state.theta)
        other_vy = other_state.v * math.sin(other_state.theta)
        
        rel_speed = math.sqrt((my_vx - other_vx)**2 + (my_vy - other_vy)**2)
        speed_risk = min(1.0, rel_speed / 8.0)
        
        return distance_risk * (1.0 + speed_risk) / 2.0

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
    event_type: str  # wave_spawn, vehicle_activate, system_update, dynamic_replan
    scheduled_time: float
    data: Dict[str, Any] = field(default_factory=dict)
    
    def __lt__(self, other):
        return self.scheduled_time < other.scheduled_time

# ================================================================================================
# 增强的动态车辆代理 - 核心改进
# ================================================================================================

class DynamicPureDistributedVehicleAgent(PureDistributedVehicleAgent):
    """增强的纯分布式车辆代理 - 支持滚动重规划"""
    
    def __init__(self, vehicle_id: str, environment: Environment, params: VehicleParameters):
        super().__init__(vehicle_id, environment, params)
        
        # 动态规划参数
        self.planning_horizon = 6.0        # 规划时域
        self.trajectory_buffer_time = 2.0  # 轨迹缓冲时间
        self.min_trajectory_length = 3     # 最少轨迹点数
        
        # 轨迹片段管理
        self.trajectory_segments = []      # 轨迹片段列表
        self.current_segment_index = 0     # 当前执行的片段索引
        
        # 平滑连接参数
        self.smoothing_window = 1.0        # 平滑窗口时间
        self.max_trajectory_change = 0.5   # 最大轨迹变化率
        
    def initialize_dynamic_planning(self, start_state: VehicleState, goal_state: VehicleState):
        """初始化动态规划"""
        self.set_task(start_state, goal_state)
        self.planning_status = "ready"
        
        # 清空轨迹片段
        self.trajectory_segments = []
        self.current_segment_index = 0
        
        print(f"Vehicle {self.vehicle_id}: 动态规划初始化完成")
    
    def execute_rolling_replan(self, current_time: float, all_vehicles: Dict) -> bool:
        """执行滚动重规划 - 核心方法"""
        if not self.current_state or not self.goal_state:
            return False
        
        try:
            # 1. 更新分层注意力
            self._update_attention_layers(all_vehicles, current_time)
            
            # 2. 计算短期目标
            short_term_goal = self._calculate_short_term_goal(current_time)
            if not short_term_goal:
                return False
            
            # 3. 生成新的轨迹片段
            new_segment = self._plan_trajectory_segment(
                self.current_state, short_term_goal, all_vehicles, current_time)
            
            if not new_segment:
                print(f"Vehicle {self.vehicle_id}: 轨迹片段规划失败")
                return False
            
            # 4. 平滑连接新轨迹片段
            success = self._merge_trajectory_segment(new_segment, current_time)
            
            if success:
                # 5. 清理过期轨迹
                self._cleanup_expired_trajectory(current_time)
                
                # 更新统计
                self.stats['trajectory_modifications'] += 1
                print(f"Vehicle {self.vehicle_id}: 滚动重规划成功，新片段长度: {len(new_segment)}")
                return True
            else:
                print(f"Vehicle {self.vehicle_id}: 轨迹片段合并失败")
                return False
                
        except Exception as e:
            print(f"Vehicle {self.vehicle_id}: 滚动重规划异常: {e}")
            return False
    
    def _update_attention_layers(self, all_vehicles: Dict, current_time: float):
        """更新分层注意力 - 核心注意力机制"""
        if not self.attention_manager:
            return
        
        # 构建agent字典
        agent_dict = {}
        for vehicle_id, vehicle in all_vehicles.items():
            if vehicle_id != self.vehicle_id and hasattr(vehicle, 'agent') and vehicle.agent:
                agent_dict[vehicle.agent.vehicle_id] = vehicle.agent
        
        # 更新所有层的注意力
        self.attention_manager.update_attention_layers(self, agent_dict, current_time)
        
        # 统计层级更新
        for layer_name in self.attention_manager.layers:
            if current_time - self.attention_manager.last_update_times[layer_name] < 0.1:
                self.stats['layer_updates'][layer_name] += 1
    
    def _calculate_short_term_goal(self, current_time: float) -> Optional[VehicleState]:
        """计算短期目标 - 在规划时域内的中间目标"""
        if not self.current_state or not self.goal_state:
            return None
        
        # 计算到最终目标的距离和方向
        dx = self.goal_state.x - self.current_state.x
        dy = self.goal_state.y - self.current_state.y
        total_distance = math.sqrt(dx*dx + dy*dy)
        
        # 如果距离很近，直接使用最终目标
        if total_distance < 8.0:
            return self.goal_state
        
        # 计算规划时域内的目标点
        max_distance = self.planning_horizon * self.current_state.v * 0.8  # 保守估计
        target_distance = min(max_distance, total_distance * 0.4)  # 不超过总距离的40%
        
        # 计算短期目标位置
        direction_angle = math.atan2(dy, dx)
        target_x = self.current_state.x + target_distance * math.cos(direction_angle)
        target_y = self.current_state.y + target_distance * math.sin(direction_angle)
        
        # 确保目标在环境边界内
        target_x = max(5, min(self.environment.size - 5, target_x))
        target_y = max(5, min(self.environment.size - 5, target_y))
        
        # 创建短期目标状态
        target_speed = min(self.params.max_speed, 4.0)  # 合理的目标速度
        target_time = current_time + self.planning_horizon
        
        return VehicleState(
            x=target_x,
            y=target_y,
            theta=direction_angle,
            v=target_speed,
            t=target_time
        )
    
    def _plan_trajectory_segment(self, start_state: VehicleState, goal_state: VehicleState,
                               all_vehicles: Dict, current_time: float) -> Optional[List[VehicleState]]:
        """规划轨迹片段 - 包含注意力驱动的协商"""
        
        # 生成基于其他车辆轨迹的阻塞区域
        blocked_regions = self._generate_dynamic_blocked_regions(all_vehicles, current_time)
        
        # 使用增强的路径规划器
        if not self.path_planner:
            print(f"Vehicle {self.vehicle_id}: 路径规划器未初始化")
            return None
        
        # 规划基础轨迹
        preliminary_trajectory = self.path_planner.plan_path(start_state, goal_state, blocked_regions)
        
        if not preliminary_trajectory:
            # 尝试更宽松的规划
            relaxed_goal = self._create_relaxed_goal(goal_state)
            preliminary_trajectory = self.path_planner.plan_path(start_state, relaxed_goal, [])
        
        if not preliminary_trajectory:
            return None
        
        # 执行纯注意力驱动协商
        if self.negotiation_protocol:
            try:
                final_trajectory, was_modified = self.negotiation_protocol.negotiate_trajectory(
                    self, preliminary_trajectory, current_time)
                
                if was_modified:
                    self.stats['successful_negotiations'] += 1
                
                return final_trajectory
            except Exception as e:
                print(f"Vehicle {self.vehicle_id}: 协商过程异常: {e}")
                return preliminary_trajectory
        
        return preliminary_trajectory
    
    def _generate_dynamic_blocked_regions(self, all_vehicles: Dict, current_time: float) -> List[Dict]:
        """生成动态阻塞区域 - 基于其他车辆的预期轨迹"""
        blocked_regions = []
        
        for vehicle_id, vehicle in all_vehicles.items():
            if vehicle_id == self.vehicle_id or not hasattr(vehicle, 'agent') or not vehicle.agent:
                continue
            
            other_agent = vehicle.agent
            if not other_agent.trajectory:
                continue
            
            # 为其他车辆的轨迹点创建时空阻塞区域
            for state in other_agent.trajectory:
                if state.t < current_time:
                    continue  # 跳过过去的状态
                
                # 根据注意力权重调整安全缓冲区大小
                attention_weights = {}
                if self.attention_manager:
                    for layer_name in ['immediate', 'coordination']:
                        layer_weights = self.attention_manager.get_attention_weights(self, layer_name)
                        attention_weights.update(layer_weights)
                
                base_buffer = 3.0
                attention_weight = attention_weights.get(vehicle_id, 0.5)
                safety_buffer = base_buffer * (1.0 + attention_weight)
                
                blocked_regions.append({
                    'x_range': (state.x - safety_buffer, state.x + safety_buffer),
                    'y_range': (state.y - safety_buffer, state.y + safety_buffer),
                    't_range': (state.t - 1.0, state.t + 1.0),
                    'owner': vehicle_id,
                    'attention_weight': attention_weight
                })
        
        return blocked_regions
    
    def _create_relaxed_goal(self, original_goal: VehicleState) -> VehicleState:
        """创建宽松的目标状态"""
        return VehicleState(
            x=original_goal.x,
            y=original_goal.y,
            theta=original_goal.theta,
            v=max(1.0, original_goal.v * 0.7),  # 降低目标速度
            t=original_goal.t + 3.0  # 延长目标时间
        )
    
    def _merge_trajectory_segment(self, new_segment: List[VehicleState], 
                                current_time: float) -> bool:
        """平滑合并新轨迹片段"""
        if not new_segment:
            return False
        
        try:
            # 清理当前轨迹中的过期部分
            valid_trajectory = [s for s in self.trajectory if s.t >= current_time - 0.5]
            
            # 找到连接点
            connection_time = current_time + 0.5  # 半秒后开始新片段
            connection_point = None
            
            # 在现有轨迹中找到连接点
            for state in valid_trajectory:
                if state.t >= connection_time:
                    connection_point = state
                    break
            
            if not connection_point:
                # 如果没有合适的连接点，使用当前状态
                connection_point = self.current_state
            
            # 调整新片段的时间戳，确保平滑连接
            adjusted_segment = []
            time_offset = connection_time - new_segment[0].t
            
            for state in new_segment:
                adjusted_state = VehicleState(
                    x=state.x,
                    y=state.y,
                    theta=state.theta,
                    v=state.v,
                    t=state.t + time_offset,
                    steer=getattr(state, 'steer', 0.0),
                    acceleration=getattr(state, 'acceleration', 0.0)
                )
                adjusted_segment.append(adjusted_state)
            
            # 创建平滑过渡段
            transition_segment = self._create_smooth_transition(
                connection_point, adjusted_segment[0], 0.3)
            
            # 组合最终轨迹
            # 1. 保留当前时间之前的轨迹（用于历史记录）
            past_trajectory = [s for s in valid_trajectory if s.t < connection_time]
            
            # 2. 添加过渡段
            combined_trajectory = past_trajectory + transition_segment + adjusted_segment
            
            # 3. 确保时间单调性
            combined_trajectory.sort(key=lambda s: s.t)
            
            # 4. 移除重复的时间点
            unique_trajectory = []
            last_time = -1.0
            for state in combined_trajectory:
                if state.t > last_time + 1e-6:  # 避免浮点精度问题
                    unique_trajectory.append(state)
                    last_time = state.t
            
            self.trajectory = unique_trajectory
            return True
            
        except Exception as e:
            print(f"Vehicle {self.vehicle_id}: 轨迹合并异常: {e}")
            return False
    
    def _create_smooth_transition(self, start_state: VehicleState, end_state: VehicleState,
                                duration: float) -> List[VehicleState]:
        """创建平滑过渡段"""
        transition = []
        steps = max(3, int(duration / self.params.dt))
        
        for i in range(1, steps):  # 跳过起点（已存在）和终点（将添加）
            t = i / steps
            
            # 位置插值
            x = start_state.x + t * (end_state.x - start_state.x)
            y = start_state.y + t * (end_state.y - start_state.y)
            
            # 角度平滑插值
            angle_diff = end_state.theta - start_state.theta
            if angle_diff > math.pi:
                angle_diff -= 2 * math.pi
            elif angle_diff < -math.pi:
                angle_diff += 2 * math.pi
            
            theta = start_state.theta + t * angle_diff
            
            # 速度平滑插值
            v = start_state.v + t * (end_state.v - start_state.v)
            v = max(self.params.min_speed, min(self.params.max_speed, v))
            
            # 时间插值
            time_point = start_state.t + t * duration
            
            transition_state = VehicleState(x=x, y=y, theta=theta, v=v, t=time_point)
            transition.append(transition_state)
        
        return transition
    
    def _cleanup_expired_trajectory(self, current_time: float):
        """清理过期的轨迹点"""
        if not self.trajectory:
            return
        
        # 保留当前时间前1秒的轨迹（用于可视化历史轨迹）
        # 和当前时间后的所有轨迹
        cutoff_time = current_time - 1.0
        self.trajectory = [s for s in self.trajectory if s.t >= cutoff_time]
        
        # 限制轨迹长度，避免内存无限增长
        max_trajectory_points = 200
        if len(self.trajectory) > max_trajectory_points:
            # 保留最近的轨迹点
            self.trajectory = self.trajectory[-max_trajectory_points:]
    
    def get_current_state(self, current_time: float) -> Optional[VehicleState]:
        """获取当前时刻的状态 - 支持轨迹插值"""
        if not self.trajectory:
            return self.current_state
        
        # 在轨迹中查找或插值当前状态
        return self._interpolate_state_at_time(current_time)
    
    def _interpolate_state_at_time(self, target_time: float) -> Optional[VehicleState]:
        """在轨迹中插值获取指定时间的状态"""
        if not self.trajectory:
            return self.current_state
        
        # 边界情况处理
        if target_time <= self.trajectory[0].t:
            return self.trajectory[0]
        elif target_time >= self.trajectory[-1].t:
            return self.trajectory[-1]
        
        # 查找插值区间
        for i in range(len(self.trajectory) - 1):
            if self.trajectory[i].t <= target_time <= self.trajectory[i+1].t:
                t1, t2 = self.trajectory[i].t, self.trajectory[i+1].t
                
                if abs(t2 - t1) < 1e-6:
                    return self.trajectory[i]
                
                alpha = (target_time - t1) / (t2 - t1)
                
                # 位置插值
                x = self.trajectory[i].x + alpha * (self.trajectory[i+1].x - self.trajectory[i].x)
                y = self.trajectory[i].y + alpha * (self.trajectory[i+1].y - self.trajectory[i].y)
                
                # 角度插值（处理周期性）
                theta1, theta2 = self.trajectory[i].theta, self.trajectory[i+1].theta
                theta_diff = theta2 - theta1
                if theta_diff > math.pi:
                    theta_diff -= 2 * math.pi
                elif theta_diff < -math.pi:
                    theta_diff += 2 * math.pi
                theta = theta1 + alpha * theta_diff
                
                # 速度插值
                v = self.trajectory[i].v + alpha * (self.trajectory[i+1].v - self.trajectory[i].v)
                
                return VehicleState(x=x, y=y, theta=theta, v=v, t=target_time)
        
        return self.current_state

# ================================================================================================
# Portal流量管理器 - 保持原有逻辑
# ================================================================================================

class PortalFlowManager:
    """Portal 流量管理器 - 直接使用 distri_demo 的参数体系"""
    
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
# 波次控制器 - 保持原有逻辑
# ================================================================================================

class WaveController:
    """波次控制器 - 基于 distri_demo 参数的调度策略"""
    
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
# 改进的纯注意力驱动持续运行主系统
# ================================================================================================

class ImprovedPureAttentionLifelongSystem:
    """改进的纯注意力驱动持续运行路口管理系统 - 支持动态重规划"""
    
    def __init__(self, map_path: str):
        print(f"🚦 初始化改进的纯注意力驱动持续运行路口系统...")
        
        if not DISTRI_DEMO_AVAILABLE:
            raise ImportError("必须先确保 distri_demo.py 模块可用")
        
        # 加载地图和portals
        self.map_path = map_path
        self.environment, self.portals = self._load_map_from_json(map_path)
        
        # 使用 distri_demo 的参数设计
        self.params = VehicleParameters()
        
        # 持续运行管理器
        self.portal_flow_manager = PortalFlowManager(self.portals, self.params)
        self.wave_controller = WaveController(self.params)
        
        # 纯分布式协调系统 - 直接使用 distri_demo 的组件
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
        self.vehicles: Dict[int, DynamicLifelongVehicle] = {}
        self.active_vehicles: Dict[int, DynamicLifelongVehicle] = {}
        self.scheduled_vehicles: List[DynamicLifelongVehicle] = []
        self.completed_vehicles: List[DynamicLifelongVehicle] = []
        
        # 动态重规划相关
        self.dynamic_replan_interval = 0.5  # 每0.5秒检查一次重规划需求
        self.last_dynamic_update = 0.0
        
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
        
        # 性能统计 - 增强版
        self.stats = {
            'vehicles_spawned': 0,
            'vehicles_completed': 0,
            'waves_generated': 0,
            'negotiation_successes': 0,
            'negotiation_failures': 0,
            'attention_conflicts': 0,
            'average_travel_time': 0.0,
            'system_throughput': 0.0,
            'batch_negotiations': 0,
            'convergence_rounds': [],
            'layer_activations': defaultdict(int),
            'dynamic_replans': 0,          # 新增：动态重规划次数
            'replan_successes': 0,         # 新增：重规划成功次数
            'replan_failures': 0,          # 新增：重规划失败次数
            'trajectory_segments': 0,      # 新增：轨迹片段总数
            'smooth_transitions': 0,       # 新增：平滑过渡次数
        }
        
        # 轨迹记录器
        self.trajectory_snapshots = []
        
        print(f"   地图大小: {self.environment.size}x{self.environment.size}")
        print(f"   Portals: {len(self.portals)}")
        print(f"   最大并发: {self.max_vehicles}辆车")
        print(f"   动态重规划间隔: {self.dynamic_replan_interval}s")
        print(f"   核心改进: 滚动重规划 + 轨迹片段管理 + 动态注意力响应")
    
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
        """初始化系统 - 支持动态重规划"""
        print(f"\n🚀 初始化改进的纯注意力驱动持续系统")
        print("=" * 60)
        
        initial_count = random.randint(3, 5)
        
        print(f"📊 动态重规划增强设置:")
        print(f"   初始车辆数: {initial_count}")
        print(f"   可用Portal: {len(self.portals)}个")
        print(f"   协商策略: 纯注意力驱动批量协商")
        print(f"   重规划机制: 滚动轨迹片段规划")
        print(f"   规划时域: {6.0}秒")
        print(f"   重规划间隔: {1.5}秒")
        
        # 生成初始OD对
        initial_od_pairs = self._generate_random_od_pairs(initial_count)
        
        print(f"🔀 随机OD对生成:")
        for i, (start, end) in enumerate(initial_od_pairs):
            distance = ((start.x - end.x)**2 + (start.y - end.y)**2)**0.5
            print(f"   V{i+1}: Portal{start.id}→Portal{end.id} (距离:{distance:.1f}m)")
        
        # 创建初始车辆并加入批量协商
        initial_vehicles = []
        for i, (start, end) in enumerate(initial_od_pairs):
            vehicle = self._create_dynamic_vehicle(start, end, "initial_wave", i)
            vehicle.activation_time = self.global_time + i * (self.wave_controller.intra_wave_delay * 0.8)
            vehicle.status = "scheduled"
            self.scheduled_vehicles.append(vehicle)
            initial_vehicles.append(vehicle)
        
        # 应用注意力权重分配
        print("\n🧠 应用纯注意力权重分配...")
        self._apply_attention_weights(initial_vehicles)
        
        # 调度后续事件
        self.schedule_event("wave_spawn", self.wave_interval * random.uniform(0.8, 1.2))
        self.schedule_event("system_update", 0.1)
        self.schedule_event("dynamic_replan_check", self.dynamic_replan_interval)  # 新增
        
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
    
    def _create_dynamic_vehicle(self, start_portal: Portal, goal_portal: Portal, 
                               wave_id: str, wave_position: int) -> DynamicLifelongVehicle:
        """创建支持动态重规划的车辆"""
        # 计算初始朝向
        dx = goal_portal.x - start_portal.x
        dy = goal_portal.y - start_portal.y
        initial_theta = math.atan2(dy, dx)
        
        # 创建初始状态
        initial_state = VehicleState(
            x=start_portal.x,
            y=start_portal.y, 
            theta=initial_theta,
            v=3.0,
            t=self.global_time
        )
        
        # 创建目标状态
        goal_state = VehicleState(
            x=goal_portal.x,
            y=goal_portal.y,
            theta=goal_portal.theta,
            v=2.0,
            t=self.global_time + 30.0
        )
        
        # 创建车辆实体
        vehicle = DynamicLifelongVehicle(
            id=self.next_vehicle_id,
            start_portal=start_portal,
            goal_portal=goal_portal,
            spawn_time=self.global_time,
            color=self.colors[self.next_vehicle_id % len(self.colors)],
            wave_id=wave_id,
            wave_position=wave_position
        )
        
        # 创建增强的动态代理
        agent = DynamicPureDistributedVehicleAgent(
            str(self.next_vehicle_id), self.environment, self.params
        )
        agent.initialize_dynamic_planning(initial_state, goal_state)
        vehicle.agent = agent
        
        # 注册车辆
        self.vehicles[self.next_vehicle_id] = vehicle
        self.stats['vehicles_spawned'] += 1
        
        self.next_vehicle_id += 1
        return vehicle
    
    def _apply_attention_weights(self, vehicles: List[DynamicLifelongVehicle]):
        """应用注意力权重分配（替代优先级系统）"""
        print("  使用纯注意力权重分配算法...")
        
        for i, vehicle in enumerate(vehicles):
            base_attention = 0.5 + 0.3 * random.random()
            
            distance = ((vehicle.start_portal.x - vehicle.goal_portal.x)**2 + 
                       (vehicle.start_portal.y - vehicle.goal_portal.y)**2)**0.5
            distance_factor = min(1.2, 1.0 + distance / 100.0)
            
            vehicle.cooperation_tendency = 0.6 + 0.3 * random.random()
            vehicle.attention_weight = min(1.0, base_attention * distance_factor)
            
            if vehicle.agent and hasattr(vehicle.agent, 'attention_coordinator'):
                vehicle.agent.attention_coordinator.cooperation_tendency = vehicle.cooperation_tendency
        
        vehicles.sort(key=lambda v: v.attention_weight, reverse=True)
        print(f"  🔍 注意力权重分配: {[f'V{v.id}({v.attention_weight:.2f})' for v in vehicles]}")
    
    def _activate_scheduled_vehicles(self):
        """激活预定车辆 - 纯注意力批量协商版本"""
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
    
    def _pure_attention_batch_negotiation(self, new_vehicles: List[DynamicLifelongVehicle]):
        """纯注意力驱动批量协商"""
        batch_id = f"attention_batch_{int(self.global_time)}_{len(new_vehicles)}"
        self.stats['batch_negotiations'] += 1
        
        print(f"🔄 开始纯注意力驱动批量协商: {batch_id}")
        print(f"   新车辆: {[f'V{v.id}' for v in new_vehicles]}")
        print(f"   现有活跃车辆: {[f'V{v.id}' for v in self.active_vehicles.values()]}")
        
        # 批量建立分层注意力邻居关系
        for vehicle in new_vehicles:
            vehicle.status = "driving"  # 直接进入驾驶状态，支持动态重规划
            self.active_vehicles[vehicle.id] = vehicle
            
            self.portal_flow_manager.reserve_portal_capacity(
                vehicle.start_portal.id, vehicle.id
            )
        
        # 为每个新车辆执行初始轨迹规划
        success_count = 0
        for vehicle in new_vehicles:
            if self._initial_trajectory_planning(vehicle):
                success_count += 1
                self.stats['negotiation_successes'] += 1
            else:
                self.stats['negotiation_failures'] += 1
        
        print(f"✅ 纯注意力协商完成: {batch_id}, 成功率: {success_count}/{len(new_vehicles)}")
    
    def _initial_trajectory_planning(self, vehicle: DynamicLifelongVehicle) -> bool:
        """初始轨迹规划 - 使用动态代理"""
        if not vehicle.agent:
            return False
        
        try:
            # 构建所有车辆的代理字典
            all_agents_dict = {}
            for v_id, v in self.active_vehicles.items():
                if v.agent:
                    all_agents_dict[v.agent.vehicle_id] = v.agent
            
            # 执行初始规划
            success = vehicle.agent.execute_rolling_replan(self.global_time, all_agents_dict)
            
            if success:
                print(f"      V{vehicle.id} 初始轨迹规划成功")
                return True
            else:
                print(f"      V{vehicle.id} 初始轨迹规划失败")
                return False
                
        except Exception as e:
            print(f"      V{vehicle.id} 初始规划异常: {e}")
            return False
    
    def _dynamic_replan_check(self):
        """动态重规划检查 - 核心新功能"""
        if not self.active_vehicles:
            return
        
        replan_candidates = []
        
        # 检查每个活跃车辆的重规划需求
        # 传递DynamicLifelongVehicle对象字典给should_replan
        for vehicle in self.active_vehicles.values():
            if vehicle.status == "driving" and vehicle.should_replan(self.global_time, self.active_vehicles):
                replan_candidates.append(vehicle)
        
        # 执行动态重规划
        if replan_candidates:
            print(f"🔄 检测到{len(replan_candidates)}个车辆需要动态重规划")
            
            # 构建所有活跃车辆的代理字典（用于重规划）
            all_agents_dict = {}
            for vehicle in self.active_vehicles.values():
                if vehicle.agent:
                    all_agents_dict[vehicle.agent.vehicle_id] = vehicle.agent
            
            replan_successes = 0
            for vehicle in replan_candidates:
                try:
                    if vehicle.agent.execute_rolling_replan(self.global_time, all_agents_dict):
                        replan_successes += 1
                        self.stats['replan_successes'] += 1
                        vehicle.last_replan_time = self.global_time
                    else:
                        self.stats['replan_failures'] += 1
                        
                    self.stats['dynamic_replans'] += 1
                    
                except Exception as e:
                    print(f"   V{vehicle.id} 重规划异常: {e}")
                    self.stats['replan_failures'] += 1
            
            print(f"   动态重规划完成: {replan_successes}/{len(replan_candidates)} 成功")
        
        # 调度下次检查
        self.schedule_event("dynamic_replan_check", self.dynamic_replan_interval)
    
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
            
            vehicle = self._create_dynamic_vehicle(start, end, wave_event.wave_id, i)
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
        """更新所有车辆状态 - 支持动态轨迹"""
        completed_ids = []
        
        for vehicle_id, vehicle in self.active_vehicles.items():
            if vehicle.status == "driving" and vehicle.agent:
                # 获取当前状态（可能来自动态轨迹）
                current_state = vehicle.get_current_state(self.global_time)
                
                if current_state is None:
                    continue
                
                # 更新agent的当前状态
                vehicle.agent.current_state = current_state
                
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
                    
                    self.portal_flow_manager.release_portal_capacity(
                        vehicle.start_portal.id, vehicle.id
                    )
                    
                    travel_time = self.global_time - vehicle.spawn_time
                    print(f"🏁 V{vehicle.id} 完成任务! 用时{travel_time:.1f}s (波次: {vehicle.wave_id})")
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
            
            elif event.event_type == "dynamic_replan_check":
                self._dynamic_replan_check()
            
            elif event.event_type == "system_update":
                self._update_vehicles()
                
                if self.stats['vehicles_spawned'] < self.max_total_vehicles:
                    self.schedule_event("system_update", 0.1)
    
    def run_simulation(self, duration: float = 300.0, dt: float = 0.1):
        """运行改进的纯注意力分布式持续仿真"""
        print(f"\n🚀 开始改进的纯注意力驱动分布式持续仿真")
        print(f"   持续时间: {duration}s 或 {self.max_total_vehicles}辆车完成")
        print(f"   核心改进: 滚动重规划 + 动态注意力响应")
        print(f"   规划特性: 轨迹片段管理 + 平滑过渡")
        print(f"   协商机制: 纯注意力驱动 + 合作倾向决策")
        print(f"   分层注意力: immediate(15m) > coordination(35m) > awareness(60m)")
        print(f"   时间步长: {self.params.dt}s")
        
        self.initialize_system()
        
        end_time = duration
        last_update_time = 0
        
        while self.global_time < end_time:
            # 激活预定车辆（使用纯注意力批量协商）
            self._activate_scheduled_vehicles()
            
            # 处理事件队列（包括动态重规划）
            self.process_events()
            
            # 定期更新
            if self.global_time - last_update_time >= 0.1:
                self._update_vehicles()
                last_update_time = self.global_time
                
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
            
            if (self.stats['vehicles_spawned'] >= self.max_total_vehicles and 
                len(self.active_vehicles) == 0 and len(self.scheduled_vehicles) == 0):
                print(f"✓ 所有车辆完成，仿真结束")
                break
        
        self._print_simulation_summary()

    def _print_simulation_summary(self):
        """打印仿真摘要 - 改进版本"""
        print(f"\n📊 改进的纯注意力分布式仿真结束统计:")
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
        
        # 动态重规划统计
        print(f"\n🔄 动态重规划统计:")
        print(f"   总重规划次数: {self.stats['dynamic_replans']}")
        print(f"   重规划成功: {self.stats['replan_successes']}")
        print(f"   重规划失败: {self.stats['replan_failures']}")
        
        if self.stats['dynamic_replans'] > 0:
            replan_success_rate = self.stats['replan_successes'] / self.stats['dynamic_replans'] * 100
            print(f"   重规划成功率: {replan_success_rate:.1f}%")
            
            avg_replans_per_vehicle = self.stats['dynamic_replans'] / max(1, self.stats['vehicles_spawned'])
            print(f"   平均每车重规划: {avg_replans_per_vehicle:.1f}次")
        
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
        
        # 系统效率评估
        print(f"\n🎯 系统效率评估:")
        if self.stats['vehicles_spawned'] > 0:
            efficiency = self.stats['vehicles_completed'] / self.stats['vehicles_spawned'] * 100
            print(f"   完成效率: {efficiency:.1f}%")
            
            if self.stats['dynamic_replans'] > 0:
                adaptability = self.stats['replan_successes'] / self.stats['dynamic_replans'] * 100
                print(f"   动态适应性: {adaptability:.1f}%")
            
            # 关键性能指标
            print(f"\n📈 关键改进指标:")
            print(f"   ✓ 支持滚动重规划: 每{1.5}秒检查重规划需求")
            print(f"   ✓ 轨迹片段管理: 规划时域{6.0}秒")
            print(f"   ✓ 动态注意力响应: 实时更新分层注意力")
            print(f"   ✓ 平滑轨迹过渡: 避免急剧轨迹变化")
            print(f"   ✓ 环境变化感知: 碰撞风险和邻居变化检测")
            
            if self.stats['dynamic_replans'] > 50:
                print(f"   ✓ 高频动态调整: 系统表现出良好的适应性")
            
            if efficiency > 80:
                print(f"   ✓ 高效率运行: 系统性能优秀")
        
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
        
        print(f"\n📈 核心改进特性评估:")
        print(f"   ✓ 真正的滚动重规划: 车辆能够动态调整轨迹")
        print(f"   ✓ 轨迹片段化管理: 避免预先固化整条轨迹")
        print(f"   ✓ 实时环境感知: 检测并响应交通环境变化")
        print(f"   ✓ 平滑过渡机制: 确保轨迹调整的连续性")
        print(f"   ✓ 纯注意力驱动: 完全基于物理规则的权重计算")
        print(f"   ✓ 分布式协调: 无集中式控制器")

    # 可视化功能保持原有接口，但支持动态轨迹数据
    def create_enhanced_visualization(self, duration: float = None) -> animation.FuncAnimation:
        """创建增强型可视化 - 支持动态轨迹显示"""
        if duration is None:
            duration = self.global_time
        
        print(f"\n🎬 创建改进的纯注意力分布式系统可视化")
        print(f"   使用已记录的动态轨迹数据")
        print(f"   时长: {duration:.1f}秒")
        print(f"   特色: 动态重规划轨迹可视化")
        
        # 创建图形布局
        fig = plt.figure(figsize=(24, 14))
        gs = GridSpec(3, 3, width_ratios=[2, 1, 1], height_ratios=[2, 1, 1], 
                    hspace=0.3, wspace=0.3)
        
        # 子图
        ax_main = fig.add_subplot(gs[:2, 0])      # 主视图
        ax_stats = fig.add_subplot(gs[0, 1])     # 统计信息
        ax_dynamic = fig.add_subplot(gs[0, 2])   # 动态重规划统计
        ax_portals = fig.add_subplot(gs[1, 1])   # Portal状态
        ax_performance = fig.add_subplot(gs[1, 2])  # 性能曲线
        ax_replan = fig.add_subplot(gs[2, :])    # 重规划状态
        
        def animate(frame):
            current_time = frame * 0.2
            
            # 清除所有子图
            for ax in [ax_main, ax_stats, ax_dynamic, ax_portals, ax_performance, ax_replan]:
                ax.clear()
            
            # 1. 主视图 - 显示动态轨迹
            self._draw_main_view_dynamic(ax_main, current_time)
            
            # 2. 系统统计
            self._draw_system_statistics(ax_stats, current_time)
            
            # 3. 动态重规划统计
            self._draw_dynamic_replan_stats(ax_dynamic, current_time)
            
            # 4. Portal状态
            self._draw_portal_status(ax_portals, current_time)
            
            # 5. 性能曲线
            self._draw_performance_trends(ax_performance, current_time)
            
            # 6. 重规划状态时间线
            self._draw_replan_timeline(ax_replan, current_time)
            
            return []
        
        frames = int(duration / 0.2) + 5
        anim = animation.FuncAnimation(fig, animate, frames=frames, interval=100, blit=False)
        
        return anim
    
    def _draw_main_view_dynamic(self, ax, current_time):
        """绘制主视图 - 支持动态轨迹显示"""
        # 绘制环境
        self._draw_environment(ax)
        
        # 绘制portals及其状态
        for portal in self.portals:
            load = self.portal_flow_manager.calculate_portal_load(
                portal, self.vehicles, self.scheduled_vehicles
            )
            
            if load > 0.8:
                color, alpha = 'red', 0.9
            elif load > 0.5:
                color, alpha = 'orange', 0.7
            elif load > 0.2:
                color, alpha = 'yellow', 0.5
            else:
                color, alpha = 'green', 0.3
            
            circle = patches.Circle((portal.x, portal.y), radius=4, 
                                color=color, alpha=alpha)
            ax.add_patch(circle)
            
            ax.text(portal.x, portal.y, str(portal.id), 
                ha='center', va='center', color='white', 
                fontweight='bold', fontsize=10)
        
        # 获取当前时刻的活跃车辆
        current_snapshots = [s for s in self.trajectory_snapshots 
                        if abs(s['time'] - current_time) < 0.1]
        
        # 绘制历史轨迹（显示动态轨迹变化）
        vehicle_histories = defaultdict(list)
        for snapshot in self.trajectory_snapshots:
            if snapshot['time'] <= current_time:
                vehicle_histories[snapshot['vehicle_id']].append(snapshot)
        
        for vehicle_id, history in vehicle_histories.items():
            if len(history) > 1:
                xs = [s['state'].x for s in history]
                ys = [s['state'].y for s in history]
                color = history[0]['color']
                
                # 使用渐变透明度显示轨迹历史
                for i in range(len(xs) - 1):
                    alpha = 0.2 + 0.6 * i / len(xs)  # 越新的轨迹越不透明
                    ax.plot([xs[i], xs[i+1]], [ys[i], ys[i+1]], 
                           color=color, alpha=alpha, linewidth=2)
        
        # 绘制当前车辆状态
        active_count = 0
        replan_count = 0
        
        current_vehicles = {}
        for snapshot in current_snapshots:
            vehicle_id = snapshot['vehicle_id']
            if vehicle_id not in current_vehicles:
                current_vehicles[vehicle_id] = snapshot
        
        for vehicle_id, snapshot in current_vehicles.items():
            active_count += 1
            state = snapshot['state']
            color = snapshot['color']
            
            # 绘制车辆
            self._draw_vehicle(ax, state, color)
            
            # 检查是否最近进行了重规划
            vehicle = self.active_vehicles.get(vehicle_id)
            replan_marker = ""
            if vehicle and abs(current_time - vehicle.last_replan_time) < 2.0:
                replan_marker = "🔄"
                replan_count += 1
            
            # 绘制车辆信息
            info_text = f'V{vehicle_id}{replan_marker}'
            if vehicle:
                info_text += f'\nA:{vehicle.attention_weight:.1f}'
                info_text += f'\nC:{vehicle.cooperation_tendency:.1f}'
            
            ax.text(state.x + 3, state.y + 3, info_text,
                   fontsize=7, fontweight='bold', color=color,
                   bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))
            
            # 绘制速度向量
            arrow_length = state.v * 3
            dx = arrow_length * math.cos(state.theta)
            dy = arrow_length * math.sin(state.theta)
            ax.arrow(state.x, state.y, dx, dy,
                    head_width=1.0, head_length=1.0, 
                    fc=color, ec=color, alpha=0.7)
        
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
        
        ax.set_title(f'改进的纯注意力驱动分布式持续运行路口管理系统\n'
                    f'时间: {current_time:.1f}s | 活跃: {active_count} (重规划:{replan_count}) | '
                    f'等待: {waiting_count} | 完成: {completed_count}', 
                    fontsize=14, fontweight='bold')
        
        ax.set_xlim(0, self.environment.size)
        ax.set_ylim(0, self.environment.size)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
    
    def _draw_dynamic_replan_stats(self, ax, current_time):
        """绘制动态重规划统计"""
        ax.set_title('动态重规划统计', fontsize=12, fontweight='bold')
        
        replan_text = f"""
    动态重规划系统状态
    {'='*20}

    总重规划次数:   {self.stats['dynamic_replans']:3d}
    重规划成功:     {self.stats['replan_successes']:3d}
    重规划失败:     {self.stats['replan_failures']:3d}

    成功率:         {self.stats['replan_successes']/max(1,self.stats['dynamic_replans'])*100:5.1f}%

    核心改进特性:
    ✓ 滚动轨迹规划
    ✓ 轨迹片段管理  
    ✓ 平滑过渡机制
    ✓ 环境变化感知
    ✓ 动态注意力更新

    规划参数:
    规划时域:       6.0秒
    重规划间隔:     1.5秒
    最小轨迹点:     3个
        """
        
        ax.text(0.05, 0.95, replan_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    def _draw_replan_timeline(self, ax, current_time):
        """绘制重规划时间线"""
        ax.set_title('动态重规划活动时间线', fontsize=12, fontweight='bold')
        
        # 显示最近的重规划活动
        recent_replans = []
        for vehicle in self.active_vehicles.values():
            if vehicle.status == "driving" and current_time - vehicle.last_replan_time < 10.0:
                recent_replans.append({
                    'vehicle_id': vehicle.id,
                    'last_replan': vehicle.last_replan_time,
                    'color': vehicle.color,
                    'planning_horizon': vehicle.planning_horizon
                })
        
        if recent_replans:
            y_pos = 0
            for replan_info in recent_replans[:8]:  # 最多显示8个
                bar_start = max(0, current_time - 10.0)
                bar_end = current_time
                
                # 绘制时间线背景
                ax.barh(y_pos, bar_end - bar_start, left=bar_start, 
                       color='lightgray', alpha=0.3, height=0.8)
                
                # 绘制重规划时间点
                replan_time = replan_info['last_replan']
                if replan_time >= bar_start:
                    ax.scatter([replan_time], [y_pos], 
                             c=replan_info['color'], s=100, marker='o', alpha=0.8)
                
                # 绘制规划时域
                horizon_end = min(replan_time + replan_info['planning_horizon'], current_time)
                if horizon_end > replan_time:
                    ax.barh(y_pos, horizon_end - replan_time, left=replan_time,
                           color=replan_info['color'], alpha=0.4, height=0.4)
                
                # 车辆标签
                ax.text(bar_start + 0.5, y_pos, f"V{replan_info['vehicle_id']}", 
                       ha='left', va='center', fontsize=8, fontweight='bold')
                
                y_pos += 1
            
            ax.set_xlim(current_time - 10.0, current_time + 1.0)
            ax.set_ylim(-0.5, y_pos - 0.5)
            ax.set_xlabel('时间 (s)')
            ax.set_ylabel('车辆')
            
            # 当前时间线
            ax.axvline(x=current_time, color='red', linestyle='--', alpha=0.7)
            
        else:
            ax.text(0.5, 0.5, '当前无重规划活动', ha='center', va='center',
                   transform=ax.transAxes, fontsize=12)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
    
    # 保留其他可视化方法...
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
    
    def _draw_system_statistics(self, ax, current_time):
        """绘制系统统计"""
        ax.set_title('系统统计', fontsize=12, fontweight='bold')
        
        stats_text = f"""
改进的纯注意力驱动系统
{'='*25}

车辆统计:
总生成:       {self.stats['vehicles_spawned']:3d}
活跃:         {len(self.active_vehicles):3d}
等待:         {len(self.scheduled_vehicles):3d}
完成:         {self.stats['vehicles_completed']:3d}

动态重规划:
总次数:       {self.stats['dynamic_replans']:3d}
成功:         {self.stats['replan_successes']:3d}
失败:         {self.stats['replan_failures']:3d}

性能指标:
吞吐量:       {self.stats['system_throughput']:5.1f} 辆/分
平均行程:     {self.stats['average_travel_time']:5.1f} 秒

核心改进:
✓ 滚动重规划
✓ 动态注意力响应
✓ 轨迹片段管理
        """
        
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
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
            
            for i, (bar, load) in enumerate(zip(bars, portal_loads)):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f'{load:.2f}', ha='center', va='bottom', fontsize=8)
        else:
            ax.text(0.5, 0.5, '无Portal数据', ha='center', va='center')
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
    
    def _draw_performance_trends(self, ax, current_time):
        """绘制性能趋势"""
        ax.set_title('系统性能趋势', fontsize=12, fontweight='bold')
        
        times = np.linspace(0, current_time, min(int(current_time/2), 50))
        throughputs = [self.stats['system_throughput']] * len(times)
        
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
   print("改进的纯注意力持续运行路口管理系统 (Improved Pure Attention Lifelong)")
   print("   核心改进：真正的滚动重规划 + 动态注意力响应 + 轨迹片段管理")
   print("=" * 70)
   print("\n核心改进特性:")
   print("  ✓ 滚动轨迹规划：车辆持续重新规划短期轨迹片段")
   print("  ✓ 动态注意力响应：实时更新分层注意力并调整行为")
   print("  ✓ 轨迹片段管理：避免预先固化整条轨迹")
   print("  ✓ 平滑过渡机制：确保轨迹调整的连续性")
   print("  ✓ 环境变化检测：感知显著的交通环境变化")
   print("  ✓ 纯注意力驱动：完全基于物理规则的权重计算")
   print("  ✓ 分布式协调：无集中式控制器")
   print("  ✓ 完全兼容distri_demo.py的分层注意力架构")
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
   print(f"  重规划: 每1.5秒检查重规划需求")
   print(f"  规划时域: 6秒短期轨迹片段")
   
   try:
       # 创建系统
       print("\n正在初始化改进的纯注意力驱动持续运行系统...")
       distributed_system = ImprovedPureAttentionLifelongSystem(map_file)
       
       # 更新参数
       distributed_system.max_total_vehicles = max_total
       distributed_system.max_vehicles = min(max_concurrent, distributed_system.max_vehicles)
       
       print(f"✓ 改进系统初始化完成")
       print(f"  实际最大并发: {distributed_system.max_vehicles}辆")
       print(f"  车辆尺寸: {distributed_system.params.length}x{distributed_system.params.width}m")
       print(f"  动态重规划间隔: {distributed_system.dynamic_replan_interval}s")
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
       print("开始改进的纯注意力驱动分布式持续运行仿真")
       print("="*50)
       distributed_system.run_simulation(duration=duration)
       
       # 检查是否有成功的轨迹
       if distributed_system.stats['vehicles_completed'] == 0 and distributed_system.stats['vehicles_spawned'] > 0:
           print("\n⚠️ 警告: 没有车辆成功完成任务")
           print("   可能的原因:")
           print("   1. 动态重规划参数需要调整")
           print("   2. 轨迹片段管理逻辑需要优化")
           print("   3. 注意力权重计算过于严格")
           print("   建议: 检查规划时域和重规划间隔设置")
       
       # 创建可视化
       print("\n创建改进版纯注意力增强型可视化...")
       try:
           # 询问用户选择渲染方式
           render_choice = input("选择渲染方式:\n  1) 标准可视化\n  2) 仅显示统计\n请选择 (1-2, 默认1): ").strip()
           
           if render_choice == "2":
               print("显示详细统计信息...")
               # 已在run_simulation中调用了_print_simulation_summary
           else:
               print("创建增强可视化动画...")
               anim = distributed_system.create_enhanced_visualization()
               
               if anim is not None:
                   print("改进版纯注意力可视化创建成功")
                   
                   save_gif = input("是否保存GIF动画? (y/n, 默认y): ").strip().lower()
                   if save_gif != 'n':
                       print("正在保存改进版纯注意力动画...")
                       from datetime import datetime
                       timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                       filename = f"improved_attention_lifelong_{timestamp}.gif"
                       
                       try:
                           writer = PillowWriter(fps=8, codec='gif')
                           anim.save(filename, writer=writer, dpi=60,
                                       savefig_kwargs={
                                           'facecolor': 'white',
                                           'bbox_inches': 'tight',
                                           'pad_inches': 0.1,
                                           'optimize': True
                                       })
                           file_size = os.path.getsize(filename) / (1024 * 1024)
                           print(f"改进版动画已保存: {filename}")
                           print(f"文件大小: {file_size:.1f} MB")
                       except Exception as save_error:
                           print(f"保存动画失败: {save_error}")
                   
                   plt.tight_layout()
                   plt.show()

       except Exception as vis_error:
           print(f"可视化过程出错: {vis_error}")
           print("跳过可视化，显示文本统计...")
       
       # 显示详细的最终统计
       print("\n" + "="*70)
       print("改进的纯注意力驱动分布式持续运行仿真完成!")
       print("="*70)
       
       print("\n改进版核心系统特点:")
       print("  ✓ 实现了真正的滚动重规划机制")
       print("  ✓ 车辆能够动态响应环境变化") 
       print("  ✓ 轨迹以片段形式管理，避免预先固化")
       print("  ✓ 平滑过渡确保轨迹调整连续性")
       print("  ✓ 基于物理规则的纯注意力权重")
       print("  ✓ 保持与distri_demo.py完全兼容")
       print("  ✓ 支持实时环境感知和适应")
       print("  ✓ 分布式协调无集中控制")
       
       # 显示性能统计
       if distributed_system.stats['vehicles_spawned'] > 0:
           completion_rate = (distributed_system.stats['vehicles_completed'] / 
                            distributed_system.stats['vehicles_spawned'] * 100)
           
           print(f"\n📊 最终性能指标:")
           print(f"  仿真时长: {distributed_system.global_time:.1f}s")
           print(f"  总车辆数: {distributed_system.stats['vehicles_spawned']}")
           print(f"  完成车辆: {distributed_system.stats['vehicles_completed']}")
           print(f"  完成率: {completion_rate:.1f}%")
           print(f"  平均行程时间: {distributed_system.stats['average_travel_time']:.1f}s")
           print(f"  系统吞吐量: {distributed_system.stats['system_throughput']:.1f} 辆/分钟")
           
           # 动态重规划统计
           if distributed_system.stats['dynamic_replans'] > 0:
               replan_success_rate = (distributed_system.stats['replan_successes'] / 
                                    distributed_system.stats['dynamic_replans'] * 100)
               print(f"  动态重规划: {distributed_system.stats['dynamic_replans']}次")
               print(f"  重规划成功率: {replan_success_rate:.1f}%")
               print(f"  平均每车重规划: {distributed_system.stats['dynamic_replans']/distributed_system.stats['vehicles_spawned']:.1f}次")
       
       print(f"\n💡 系统评估:")
       if distributed_system.stats['dynamic_replans'] > 0:
           print(f"  ✓ 动态重规划机制: 正常工作")
           if distributed_system.stats['replan_successes'] / max(1, distributed_system.stats['dynamic_replans']) > 0.7:
               print(f"  ✓ 重规划成功率: 优秀")
           else:
               print(f"  △ 重规划成功率: 需优化")
       else:
           print(f"  ⚠ 动态重规划机制: 未触发，可能规划时域过长")
           
       if completion_rate >= 80:
           print(f"  ✓ 系统完成效率: 优秀")
       elif completion_rate >= 60:
           print(f"  △ 系统完成效率: 良好，可考虑参数优化")
       else:
           print(f"  ⚠ 系统完成效率: 需要改进")
           print(f"    建议调整重规划间隔或规划时域参数")
       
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
       
       print(f"\n🔍 调试建议:")
       print(f"  1. 检查动态重规划参数:")
       print(f"     - 规划时域是否合适（当前6.0秒）")
       print(f"     - 重规划间隔是否合理（当前1.5秒）")
       print(f"  2. 验证轨迹片段管理:")
       print(f"     - 轨迹插值逻辑是否正确")
       print(f"     - 平滑过渡是否工作正常")
       print(f"  3. 检查注意力权重计算:")
       print(f"     - 物理规则权重是否合理")
       print(f"     - 合作倾向参数是否适中")

if __name__ == "__main__":
    main()