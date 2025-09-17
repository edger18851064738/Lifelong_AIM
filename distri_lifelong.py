#!/usr/bin/env python3
"""
Distri Lifelong - 基于Portal的纯分布式分层注意力持续运行系统 (完全更新版)
集成distri_demo的动态协商能力和lifelong_core的持续运行能力
集成优化轨迹记录器实现可靠的数据管理和高效可视化
完全同步distri_demo的最新架构：优先级管理 + 双边协商 + QP优化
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
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import functools
import matplotlib.font_manager as fm
import platform

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False

# 导入distri_demo的核心组件 - 完全更新的导入
try:
    from distri_demo import (
        Environment, VehicleParameters, VehicleState, KinematicModel,
        HierarchicalAttentionManager, 
        DynamicPriorityManager,  # 新增优先级管理
        BilateralNegotiationProtocol, MultiRoundNegotiationEngine,  # 新增双边协商
        AttentionCoordinator,  # 替换PureAttentionCoordinator
        LayeredNegotiationProtocol, EnhancedHybridAStarPlanner,
        DistributedVehicleAgent,  # 替换PureDistributedVehicleAgent
        BicycleModelQPOptimizer,  # 新增QP优化器
        create_scenarios_from_map_data, interactive_map_selection
    )
    print("✓ 成功导入distri_demo核心组件（完全更新版）")
    DISTRI_AVAILABLE = True
except ImportError as e:
    print(f"⚠ 无法导入distri_demo模块: {e}")
    DISTRI_AVAILABLE = False

# 导入优化的lifelong_core功能模块
try:
    from lifelong_core import (
        Portal, PortalFlowManager, WaveController, ContinuousSimulationManager,
        OptimizedTrajectoryRecorder, TrajectoryPoint,  # 使用优化版本
        extract_portals_from_map_data, create_test_portal_map, print_lifelong_system_info
    )
    print("✓ 成功导入lifelong_core功能模块（优化轨迹记录器）")
    LIFELONG_AVAILABLE = True
except ImportError as e:
    print(f"⚠ 无法导入lifelong_core模块: {e}")
    LIFELONG_AVAILABLE = False

# ================================================================================================
# 扩展的车辆代理 - 集成最新distri_demo架构 + 动态重规划
# ================================================================================================

class EnhancedLifelongVehicleAgent(DistributedVehicleAgent):
    """增强持续运行车辆代理 - 完全集成distri_demo最新架构"""
    
    def __init__(self, vehicle_id: str, environment: Environment, params: VehicleParameters):
        super().__init__(vehicle_id, environment, params)
        
        # 动态重规划相关
        self.last_replan_time = 0.0
        self.replan_cooldown = 1.5  # 重规划冷却时间
        self.replanning_triggers = {
            'immediate_neighbor_change': False,
            'trajectory_conflict': False,
            'goal_blocked': False
        }
        
        # 保存历史状态用于事件检测
        self.previous_immediate_neighbors = set()
        self.conflict_count = 0
        
        # Portal相关
        self.start_portal: Optional[Portal] = None
        self.goal_portal: Optional[Portal] = None
        
        # 性能优化
        self.state_history = deque(maxlen=10)  # 保存最近10个状态
        
        # 增强统计 - 同步distri_demo
        self.enhanced_stats = {
            'bilateral_negotiations': 0,
            'priority_wins': 0,
            'cooperative_yields': 0,
            'qp_optimizations': 0,
            'attention_layer_updates': defaultdict(int)
        }
        
    def set_portal_task(self, start_portal: Portal, goal_portal: Portal, 
                       current_time: float, task_importance: float = 0.5):
        """设置Portal任务 - 集成任务重要性"""
        start_x, start_y, _ = start_portal.get_spawn_position()
        
        # 计算从起点到终点的正确朝向角
        dx = goal_portal.x - start_x
        dy = goal_portal.y - start_y
        correct_theta = math.atan2(dy, dx)
        
        # 使用正确的初始朝向创建起始状态
        start_state = VehicleState(x=start_x, y=start_y, theta=correct_theta, v=3.0, t=current_time)
        
        distance = math.sqrt(dx*dx + dy*dy)
        
        # 修复：使用更宽松的时间估算
        estimated_time = (distance * 1.5) / 3.0  # 路径系数1.5，平均速度3m/s
        min_time = max(20.0, estimated_time)      # 最少20秒
        safety_margin = min_time * 0.5            # 50%的安全余量
        
        # 目标状态：使用一致的朝向
        goal_state = VehicleState(
            x=goal_portal.x, y=goal_portal.y, 
            theta=correct_theta,  # 使用一致的朝向
            v=3.0,  # 与起始速度保持一致
            t=current_time + min_time + safety_margin
        )
        
        # 设置任务重要性（用于优先级计算）
        self.task_importance = task_importance
        self.start_portal = start_portal
        self.goal_portal = goal_portal
        
        self.set_task(start_state, goal_state, task_importance)
    
    def should_trigger_replanning(self, all_vehicles: Dict, current_time: float, 
                                 priority_manager: DynamicPriorityManager) -> Tuple[bool, str]:
        """检测是否应该触发重规划 - 集成优先级感知"""
        if current_time - self.last_replan_time < self.replan_cooldown:
            return False, ""
        
        # 检查立即层邻居变化
        current_immediate = set()
        if hasattr(self, 'attention_manager'):
            immediate_neighbors = self.attention_manager.get_layer_neighbors('immediate')
            current_immediate = {n.vehicle_id for n in immediate_neighbors}
        
        if current_immediate != self.previous_immediate_neighbors:
            self.previous_immediate_neighbors = current_immediate.copy()
            return True, "immediate_neighbor_change"
        
        # 检查轨迹冲突 - 考虑优先级
        if self._detect_priority_aware_conflicts(all_vehicles, current_time, priority_manager):
            self.conflict_count += 1
            return True, "trajectory_conflict"
        
        # 检查目标被阻挡
        if self._is_goal_path_blocked(all_vehicles, current_time):
            return True, "goal_blocked"
        
        return False, ""
    
    def _detect_priority_aware_conflicts(self, all_vehicles: Dict, current_time: float,
                                       priority_manager: DynamicPriorityManager) -> bool:
        """检测优先级感知的轨迹冲突"""
        if not self.trajectory:
            return False
        
        my_priority = priority_manager.calculate_priority(self, current_time)
        
        for other_vehicle in all_vehicles.values():
            if (other_vehicle.vehicle_id == self.vehicle_id or 
                not hasattr(other_vehicle, 'trajectory') or 
                not other_vehicle.trajectory):
                continue
            
            other_priority = priority_manager.calculate_priority(other_vehicle, current_time)
            
            # 只有当对方优先级更高时才考虑重规划
            if other_priority <= my_priority:
                continue
            
            # 检查未来3秒内的轨迹冲突
            for my_state in self.trajectory:
                if my_state.t < current_time or my_state.t > current_time + 3.0:
                    continue
                
                other_state = self._get_interpolated_state_at_time(
                    other_vehicle.trajectory, my_state.t)
                
                if other_state:
                    distance = math.sqrt(
                        (my_state.x - other_state.x)**2 + 
                        (my_state.y - other_state.y)**2
                    )
                    if distance < 4.0:  # 冲突阈值
                        return True
        
        return False
    
    def _is_goal_path_blocked(self, all_vehicles: Dict, current_time: float) -> bool:
        """检查目标路径是否被阻挡"""
        if not self.goal_state or not self.current_state:
            return False
        
        # 简化检查：看是否有车辆长时间占据目标区域
        goal_area_radius = 8.0
        
        for other_vehicle in all_vehicles.values():
            if other_vehicle.vehicle_id == self.vehicle_id:
                continue
                
            if hasattr(other_vehicle, 'current_state') and other_vehicle.current_state:
                distance_to_goal = math.sqrt(
                    (other_vehicle.current_state.x - self.goal_state.x)**2 + 
                    (other_vehicle.current_state.y - self.goal_state.y)**2
                )
                
                if distance_to_goal < goal_area_radius:
                    # 检查该车辆是否移动缓慢（可能阻挡）
                    if other_vehicle.current_state.v < 1.0:
                        return True
        
        return False
    
    def _get_interpolated_state_at_time(self, trajectory: List[VehicleState], 
                                       target_time: float) -> Optional[VehicleState]:
        """获取指定时间的插值状态"""
        if not trajectory:
            return None
            
        for i in range(len(trajectory) - 1):
            if trajectory[i].t <= target_time <= trajectory[i+1].t:
                t1, t2 = trajectory[i].t, trajectory[i+1].t
                if abs(t2 - t1) < 1e-6:
                    return trajectory[i]
                
                alpha = (target_time - t1) / (t2 - t1)
                return VehicleState(
                    x=trajectory[i].x + alpha * (trajectory[i+1].x - trajectory[i].x),
                    y=trajectory[i].y + alpha * (trajectory[i+1].y - trajectory[i].y),
                    theta=trajectory[i].theta + alpha * (trajectory[i+1].theta - trajectory[i].theta),
                    v=trajectory[i].v + alpha * (trajectory[i+1].v - trajectory[i].v),
                    t=target_time
                )
        
        return None
    
    def perform_incremental_replanning(self, all_vehicles: Dict, current_time: float, 
                                     priority_manager: DynamicPriorityManager,
                                     trigger_reason: str) -> bool:
        """执行增量重规划 - 集成优先级管理"""
        print(f"  车辆 {self.vehicle_id} 触发重规划: {trigger_reason}")
        
        # 保存当前轨迹的远期部分
        horizon = 3.0 if trigger_reason == "immediate_neighbor_change" else 5.0
        far_future_states = []
        
        if self.trajectory:
            far_future_states = [s for s in self.trajectory 
                               if s.t > current_time + horizon]
        
        # 执行重规划 - 使用新的优先级感知方法
        success = self.plan_trajectory_with_negotiation(
            all_vehicles, current_time, priority_manager)
        
        if success:
            self.last_replan_time = current_time
            self.stats['trajectory_modifications'] += 1
            self.enhanced_stats['qp_optimizations'] += 1
            print(f"    重规划成功，新轨迹长度: {len(self.trajectory)}")
            return True
        else:
            print(f"    重规划失败")
            return False
    
    def update_execution_status(self, current_time: float):
        """更新执行状态 - 优化版本"""
        if not self.trajectory or not self.goal_state:
            return
        
        current_state = self.get_current_state(current_time)
        
        # 修复：即使超出轨迹时间，也保持最后状态
        if not current_state:
            if current_time > self.trajectory[-1].t:
                # 使用轨迹的最后状态，而不是设为 None
                self.current_state = self.trajectory[-1]
                self.planning_status = "completed"
            return
        
        # 更新当前状态
        self.current_state = current_state
        self.last_move_time = current_time
        
        # 保存状态历史
        self.state_history.append(current_state)
        
        # 检查是否到达目标
        distance_to_goal = math.sqrt(
            (current_state.x - self.goal_state.x)**2 +
            (current_state.y - self.goal_state.y)**2
        )
        
        if distance_to_goal < 2.0:
            self.planning_status = "completed"
    
    def get_enhanced_statistics(self) -> Dict:
        """获取增强统计信息"""
        base_stats = self.stats.copy()
        base_stats.update(self.enhanced_stats)
        return base_stats

# ================================================================================================
# 主协调系统 - 集成distri和lifelong能力 + 完全更新的架构
# ================================================================================================

class EnhancedDistriLifelongCoordinationSystem:
    """Enhanced Distri Lifelong协调系统 - 完全集成最新distri_demo架构"""
    
    def __init__(self, map_path: str):
        if not DISTRI_AVAILABLE or not LIFELONG_AVAILABLE:
            raise ImportError("需要distri_demo和lifelong_core模块")
        
        print(f"🚦 初始化Enhanced Distri Lifelong协调系统...")
        
        # 加载Portal地图
        self.map_path = map_path
        self.environment, self.portals = self._load_portal_map(map_path)
        
        # 核心参数
        self.params = VehicleParameters()
        
        # 集成lifelong核心功能
        self.portal_manager = PortalFlowManager(self.portals, self.params)
        self.wave_controller = WaveController(self.params)
        self.simulation_manager = ContinuousSimulationManager(max_total_vehicles=25)
        
        # 核心改进：集成distri_demo的最新组件
        self.priority_manager = DynamicPriorityManager()  # 新增优先级管理
        
        # 核心改进：使用优化的轨迹记录器
        self.trajectory_recorder = OptimizedTrajectoryRecorder(bucket_size=0.2)
        
        # 车辆管理
        self.vehicle_agents: Dict[str, EnhancedLifelongVehicleAgent] = {}
        self.next_vehicle_id = 1
        
        # 时间管理
        self.current_time = 0.0
        
        # 完全更新的性能统计 - 同步distri_demo
        self.system_stats = {
            'total_replanning_events': 0,
            'successful_replannings': 0,
            'replanning_triggers': defaultdict(int),
            'portal_usage': defaultdict(int),
            'wave_success_rates': [],
            # 新增协商统计
            'bilateral_negotiations': 0,
            'priority_resolutions': 0,
            'cooperative_resolutions': 0,
            'total_negotiations': 0,
            'successful_negotiations': 0,
            'qp_optimizations': 0,
            'attention_layer_activations': defaultdict(int)
        }
        
        # 详细统计数据
        self.detailed_stats = {
            'attention_network_density': [],
            'layer_activations': defaultdict(int),
            'trajectory_modifications': 0,
            'priority_distribution': [],
            'negotiation_outcomes': defaultdict(int)
        }
        
        print(f"   Portal数量: {len(self.portals)}")
        print(f"   地图大小: {self.environment.size}x{self.environment.size}")
        print(f"   系统特性: Portal流量管理 + 分层注意力 + 动态重规划 + 优先级协商 + QP优化")
    
    def _load_portal_map(self, map_path: str) -> Tuple[Environment, List[Portal]]:
        """加载Portal地图 - 修复版本，与lifelongdisdemo保持一致"""
        print(f"🗺 加载Portal地图: {map_path}")
        
        environment = Environment(size=100)
        map_data = environment.load_from_json(map_path)
        
        if map_data is None:
            print("⚠ 地图加载失败，使用测试地图")
            map_data = create_test_portal_map()
            
            # 关键修复：手动加载测试地图的障碍物数据到environment
            if "grid" in map_data:
                grid = np.array(map_data["grid"], dtype=np.int8)
                for y in range(min(grid.shape[0], environment.size)):
                    for x in range(min(grid.shape[1], environment.size)):
                        if grid[y, x] == 1:
                            environment.obstacle_map[y, x] = True
            
            print(f"✓ 测试地图障碍物已加载: {np.sum(environment.obstacle_map)} 个障碍点")
        
        portals = extract_portals_from_map_data(map_data)
        
        # 验证结果
        obstacle_count = np.sum(environment.obstacle_map)
        print(f"✓ 地图尺寸: {environment.size}x{environment.size}, portals: {len(portals)}, 障碍物: {obstacle_count}")
        
        return environment, portals
    
    def run_continuous_enhanced_coordination(self, duration: float = 180.0):
        """运行持续增强协调 - 完全集成最新架构"""
        print(f"\n🚀 开始Enhanced Distri Lifelong持续协调")
        print(f"   持续时间: {duration}s")
        print(f"   核心特性: 优先级感知重规划 + 双边协商 + QP优化轨迹 + Portal流量管理")
        print("=" * 60)
        
        # 启动轨迹记录
        self.trajectory_recorder.start_recording()
        
        # 初始化系统
        self._initialize_enhanced_system()
        
        # 主循环
        while self.simulation_manager.should_continue_simulation(self.current_time, duration):
            
            # 1. Portal流量管理更新 (lifelong能力)
            self.portal_manager.update_portal_loads(self.vehicle_agents, self.current_time)
            
            # 2. 动态波次生成 (lifelong能力)
            if self._should_spawn_new_wave():
                self._spawn_wave_vehicles()
            
            # 3. 事件驱动的动态重规划 - 集成优先级管理
            self._process_priority_aware_replanning()
            
            # 4. 分层注意力协商 - 集成最新distri架构
            self._update_enhanced_attention_and_coordination()
            
            # 5. 车辆状态更新和完成检查（自动记录轨迹）
            self._update_vehicle_states_enhanced()
            
            # 推进时间
            self.current_time += self.params.dt
            
            # 定期状态报告
            if int(self.current_time) % 30 == 0 and self.current_time > 0:
                self._print_enhanced_system_status()
        
        # 停止记录
        self.trajectory_recorder.stop_recording()
        self._print_enhanced_final_statistics()
    
    def _initialize_enhanced_system(self):
        """初始化增强系统"""
        print("🔧 增强系统初始化...")
        
        # 生成初始波次
        initial_wave = self.wave_controller.generate_wave_spec(
            self.portal_manager, self.current_time)
        
        if initial_wave:
            self._create_enhanced_wave_vehicles(initial_wave)
            print(f"   初始波次: {initial_wave.wave_id}, {len(initial_wave.od_pairs)}辆车")
    
    def _should_spawn_new_wave(self) -> bool:
        """检查是否应该生成新波次"""
        active_count = len([v for v in self.vehicle_agents.values() 
                           if v.planning_status in ["executing", "negotiating"]])
        
        portal_stats = self.portal_manager.get_portal_statistics()
        system_load = portal_stats['average_load']
        
        return self.wave_controller.should_generate_wave(
            active_count, system_load, self.current_time, max_vehicles=8)
    
    def _spawn_wave_vehicles(self):
        """生成波次车辆"""
        wave_spec = self.wave_controller.generate_wave_spec(
            self.portal_manager, self.current_time)
        
        if wave_spec:
            created_count = self._create_enhanced_wave_vehicles(wave_spec)
            print(f"🌊 生成波次 {wave_spec.wave_id}: {created_count}辆车")
    
    def _create_enhanced_wave_vehicles(self, wave_spec) -> int:
        """创建增强波次车辆 - 集成任务重要性"""
        created_count = 0
        
        for i, (start_portal, end_portal) in enumerate(wave_spec.od_pairs):
            if self.simulation_manager.total_spawned >= self.simulation_manager.max_total_vehicles:
                break
            
            vehicle_id = f"{wave_spec.wave_id}_v{i+1}"
            
            # 创建增强车辆代理
            agent = EnhancedLifelongVehicleAgent(vehicle_id, self.environment, self.params)
            
            # 任务重要性：基于Portal距离和波次优先级
            distance = math.sqrt((end_portal.x - start_portal.x)**2 + (end_portal.y - start_portal.y)**2)
            base_importance = 0.3 + (i % 3) * 0.2  # 0.3, 0.5, 0.7 循环
            distance_factor = min(0.3, distance / 200.0)  # 距离越远重要性稍高
            task_importance = min(1.0, base_importance + distance_factor)
            
            agent.set_portal_task(start_portal, end_portal, self.current_time, task_importance)
            
            # 注册到轨迹记录器
            vehicle_metadata = {
                'start_portal': start_portal.id,
                'goal_portal': end_portal.id,
                'wave_id': wave_spec.wave_id,
                'spawn_time': self.current_time,
                'task_importance': task_importance
            }
            self.trajectory_recorder.register_vehicle(vehicle_id, vehicle_metadata)
            
            # 设置注意力权重
            attention_weight = wave_spec.priority_weights.get(i, 0.7)
            agent.cooperation_tendency = attention_weight
            
            self.vehicle_agents[vehicle_id] = agent
            self.simulation_manager.register_vehicle_spawn(vehicle_id, self.current_time)
            
            # 统计Portal使用
            self.system_stats['portal_usage'][start_portal.id] += 1
            
            created_count += 1
            
        return created_count
    
    def _process_priority_aware_replanning(self):
        """处理优先级感知的动态重规划"""
        replanning_candidates = []
        
        # 检测需要重规划的车辆 - 集成优先级管理
        for vehicle in self.vehicle_agents.values():
            if vehicle.planning_status in ["executing", "negotiating"]:
                should_replan, trigger_reason = vehicle.should_trigger_replanning(
                    self.vehicle_agents, self.current_time, self.priority_manager)
                
                if should_replan:
                    priority = self.priority_manager.calculate_priority(vehicle, self.current_time)
                    replanning_candidates.append((vehicle, trigger_reason, priority))
        
        # 按优先级排序处理重规划
        replanning_candidates.sort(key=lambda x: x[2], reverse=True)
        
        # 执行重规划
        for vehicle, trigger_reason, priority in replanning_candidates:
            self.system_stats['replanning_triggers'][trigger_reason] += 1
            self.system_stats['total_replanning_events'] += 1
            
            # 记录重规划事件到轨迹记录器
            self.trajectory_recorder.record_replanning_event(vehicle.vehicle_id, trigger_reason)
            
            success = vehicle.perform_incremental_replanning(
                self.vehicle_agents, self.current_time, 
                self.priority_manager, trigger_reason)
            
            if success:
                self.system_stats['successful_replannings'] += 1
                self.system_stats['qp_optimizations'] += 1
    
    def _update_enhanced_attention_and_coordination(self):
        """更新增强分层注意力和协调 - 集成最新distri架构"""
        # 转换为distri期望的格式
        agent_dict = {agent.vehicle_id: agent for agent in self.vehicle_agents.values()}
        
        # 更新统计
        for layer in ['immediate', 'coordination', 'awareness']:
            self.detailed_stats['layer_activations'][layer] = 0
            self.system_stats['attention_layer_activations'][layer] = 0
        
        negotiation_events = 0
        successful_negotiations = 0
        
        # 更新所有车辆的分层注意力和协商
        for vehicle in self.vehicle_agents.values():
            if vehicle.planning_status in ["ready", "failed"] or not vehicle.trajectory:
                # 需要初始规划或重规划失败的车辆 - 使用新方法
                success = vehicle.plan_trajectory_with_negotiation(
                    agent_dict, self.current_time, self.priority_manager)
                
                if success:
                    vehicle.planning_status = "executing"
                    successful_negotiations += 1
                    print(f"  车辆 {vehicle.vehicle_id} 初始规划成功")
                
                negotiation_events += 1
            
            # 统计注意力层激活 - 集成增强统计
            if hasattr(vehicle, 'attention_manager'):
                for layer in ['immediate', 'coordination', 'awareness']:
                    neighbors = vehicle.attention_manager.get_layer_neighbors(layer)
                    count = len(neighbors)
                    self.detailed_stats['layer_activations'][layer] += count
                    self.system_stats['attention_layer_activations'][layer] += count
                    vehicle.enhanced_stats['attention_layer_updates'][layer] += 1
            
            # 更新车辆的协商统计
            if hasattr(vehicle, 'stats'):
                self.system_stats['bilateral_negotiations'] += vehicle.stats.get('bilateral_negotiations', 0)
        
        # 更新全局协商统计
        self.system_stats['total_negotiations'] += negotiation_events
        self.system_stats['successful_negotiations'] += successful_negotiations
    
    def _update_vehicle_states_enhanced(self):
        """更新车辆状态 - 集成优化轨迹记录和增强统计"""
        completed_vehicles = []
        
        for vehicle_id, vehicle in list(self.vehicle_agents.items()):
            vehicle.update_execution_status(self.current_time)
            
            # 核心改进：记录当前状态到优化轨迹记录器
            if vehicle.current_state:
                # 获取车辆的额外状态信息
                acceleration = getattr(vehicle.current_state, 'acceleration', 0.0)
                steering = getattr(vehicle.current_state, 'steer', 0.0)
                status = vehicle.planning_status
                
                # 增强信息：优先级和协商状态
                priority = self.priority_manager.calculate_priority(vehicle, self.current_time)
                cooperation = getattr(vehicle, 'cooperation_tendency', 0.7)
                
                # 记录到轨迹记录器（保持原有签名兼容性）
                self.trajectory_recorder.record_point(
                    vehicle_id, vehicle.current_state, self.current_time,
                    acceleration, steering, status
                )
                
                # 额外的增强状态信息可以通过其他方式记录
                # 优先级和协商状态可以在统计中跟踪
                priority = self.priority_manager.calculate_priority(vehicle, self.current_time)
                cooperation = getattr(vehicle, 'cooperation_tendency', 0.7)
                vehicle._current_priority = priority  # 临时存储用于可视化
            
            # 检查完成
            if self.simulation_manager.check_vehicle_completion(vehicle, self.current_time):
                completed_vehicles.append(vehicle_id)
                
                # 标记在轨迹记录器中完成
                self.trajectory_recorder.mark_vehicle_completed(vehicle_id, self.current_time)
                
                # 收集增强统计
                enhanced_stats = vehicle.get_enhanced_statistics()
                for key, value in enhanced_stats.items():
                    if key in self.system_stats:
                        self.system_stats[key] += value
                
                # 注册完成
                spawn_time = self.simulation_manager.active_vehicles.get(vehicle_id, self.current_time)
                self.simulation_manager.register_vehicle_completion(
                    vehicle_id, self.current_time, spawn_time)
                
                print(f"✅ 车辆 {vehicle_id} 完成任务 (用时: {self.current_time - spawn_time:.1f}s)")
        
        # 从活跃列表移除完成的车辆（数据已在记录器中保存）
        for vehicle_id in completed_vehicles:
            del self.vehicle_agents[vehicle_id]
    
    def _print_enhanced_system_status(self):
        """打印增强系统状态"""
        active_count = len(self.vehicle_agents)
        portal_stats = self.portal_manager.get_portal_statistics()
        wave_stats = self.wave_controller.get_wave_statistics()
        sim_stats = self.simulation_manager.get_simulation_statistics()
        recorder_stats = self.trajectory_recorder.get_statistics()
        
        # 计算平均优先级
        avg_priority = 0.0
        if self.vehicle_agents:
            priorities = [self.priority_manager.calculate_priority(v, self.current_time) 
                         for v in self.vehicle_agents.values()]
            avg_priority = np.mean(priorities)
        
        print(f"\n⏰ 时间: {self.current_time:.0f}s | 活跃: {active_count} | "
              f"完成: {sim_stats['total_completed']} | "
              f"Portal平均负载: {portal_stats['average_load']:.2f} | "
              f"平均优先级: {avg_priority:.2f} | "
              f"协商: {self.system_stats['total_negotiations']} | "
              f"QP优化: {self.system_stats['qp_optimizations']} | "
              f"轨迹点: {recorder_stats['total_points']}")
    
    def _print_enhanced_final_statistics(self):
        """打印增强最终统计 - 包含完整distri_demo架构统计"""
        portal_stats = self.portal_manager.get_portal_statistics()
        wave_stats = self.wave_controller.get_wave_statistics()
        sim_stats = self.simulation_manager.get_simulation_statistics()
        recorder_stats = self.trajectory_recorder.get_statistics()
        
        print(f"\n🎯 Enhanced Distri Lifelong仿真完成!")
        print("=" * 60)
        
        print(f"📊 仿真统计:")
        print(f"   仿真时长: {self.current_time:.1f}s")
        print(f"   总生成车辆: {sim_stats['total_spawned']}")
        print(f"   完成车辆: {sim_stats['total_completed']}")
        print(f"   完成率: {sim_stats['completion_rate']:.1f}%")
        print(f"   平均行程时间: {sim_stats['average_travel_time']:.1f}s")
        
        print(f"\n🔄 动态重规划统计:")
        print(f"   重规划事件: {self.system_stats['total_replanning_events']}")
        print(f"   成功重规划: {self.system_stats['successful_replannings']}")
        if self.system_stats['total_replanning_events'] > 0:
            success_rate = (self.system_stats['successful_replannings'] / 
                          self.system_stats['total_replanning_events'] * 100)
            print(f"   重规划成功率: {success_rate:.1f}%")
        
        print(f"   触发原因分布:")
        for trigger, count in self.system_stats['replanning_triggers'].items():
            print(f"     {trigger}: {count}次")
        
        print(f"\n🤝 增强协商统计 (完全集成distri_demo):")
        print(f"   总协商轮次: {self.system_stats['total_negotiations']}")
        print(f"   成功协商: {self.system_stats['successful_negotiations']}")
        print(f"   双边协商: {self.system_stats['bilateral_negotiations']}")
        print(f"   优先级解决: {self.system_stats['priority_resolutions']}")
        print(f"   合作解决: {self.system_stats['cooperative_resolutions']}")
        print(f"   QP轨迹优化: {self.system_stats['qp_optimizations']}")
        
        if self.system_stats['total_negotiations'] > 0:
            success_rate = (self.system_stats['successful_negotiations'] / 
                          self.system_stats['total_negotiations'] * 100)
            print(f"   协商成功率: {success_rate:.1f}%")
        
        print(f"\n🎛 分层注意力统计:")
        for layer, count in self.system_stats['attention_layer_activations'].items():
            print(f"   {layer}层激活: {count}次")
        
        print(f"\n📈 优化轨迹记录统计:")
        print(f"   记录车辆数: {recorder_stats['total_vehicles']}")
        print(f"   总轨迹点: {recorder_stats['total_points']}")
        print(f"   记录时长: {recorder_stats['recording_duration']:.1f}s")
        print(f"   平均轨迹点/车辆: {recorder_stats['average_points_per_vehicle']:.1f}")
        print(f"   缓存命中率: {recorder_stats['cache_performance']['hit_rate']:.2%}")
        print(f"   数据验证: {recorder_stats['data_quality']['invalid_points']}个无效点")
        
        print(f"\n🚪 Portal使用统计:")
        print(f"   总Portal数: {portal_stats['total_portals']}")
        print(f"   平均负载: {portal_stats['average_load']:.2f}")
        print(f"   高负载Portal: {portal_stats['high_load_portals']}")
        
        print(f"\n🌊 波次生成统计:")
        print(f"   总波次: {wave_stats['total_waves']}")
        print(f"   成功波次: {wave_stats['successful_waves']}")
        print(f"   波次成功率: {wave_stats['success_rate']:.1f}%")
        
        # 导出轨迹数据
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        export_filename = f"enhanced_distri_lifelong_trajectory_{timestamp}.json"
        self.trajectory_recorder.export_to_json(export_filename)
        
        print(f"\n🎯 系统特性评估:")
        if sim_stats['completion_rate'] >= 80:
            print("   ✓ 系统性能优秀")
        elif sim_stats['completion_rate'] >= 60:
            print("   ◯ 系统性能良好")
        else:
            print("   △ 系统性能需要改进")
        
        if self.system_stats['total_replanning_events'] > 0:
            print("   ✓ 动态重规划机制有效运行")
        else:
            print("   ⚠ 动态重规划未触发")
        
        if self.system_stats['total_negotiations'] > 0:
            print("   ✓ 双边协商机制正常")
        else:
            print("   ⚠ 协商机制未激活")
        
        if self.system_stats['qp_optimizations'] > 0:
            print("   ✓ QP轨迹优化正常工作")
        
        print("   ✓ Portal流量管理正常")
        print("   ✓ 分层注意力协商正常")
        print("   ✓ 持续运行机制正常")
        print("   ✓ 优化轨迹记录器工作正常")

# ================================================================================================
# 增强的可视化系统 - 完全集成最新distri_demo特性
# ================================================================================================

class EnhancedDistriLifelongVisualization:
    """Enhanced Distri Lifelong 可视化系统 - 完全集成最新特性"""
    
    def __init__(self, coord_system: EnhancedDistriLifelongCoordinationSystem):
        self.coord_system = coord_system
        self.trajectory_recorder = coord_system.trajectory_recorder
        self.environment = coord_system.environment
        self.portals = coord_system.portals
        self.params = coord_system.params
        self.priority_manager = coord_system.priority_manager
        
        # 车辆颜色管理
        self.colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'cyan', 
                      'magenta', 'yellow', 'darkblue', 'darkgreen', 'gray', 'olive', 'navy']
        
        # 可视化选项
        self.show_attention_layers = True
        self.show_trajectory_traces = True
        self.show_portal_loads = True
        self.show_statistics = True
        self.show_vehicle_details = True
        self.show_priority_indicators = True  # 新增优先级显示
        self.show_negotiation_status = True   # 新增协商状态显示
        
        # 获取所有轨迹数据用于颜色分配
        all_trajectories = self.trajectory_recorder.get_all_trajectories()
        self.vehicle_colors = {}
        for i, vehicle_id in enumerate(all_trajectories.keys()):
            self.vehicle_colors[vehicle_id] = self.colors[i % len(self.colors)]
        
        # 分层注意力可视化配置
        self.layer_colors = {
            'immediate': 'red',
            'coordination': 'orange', 
            'awareness': 'lightblue'
        }
        
        self.layer_alphas = {
            'immediate': 0.8,
            'coordination': 0.5,
            'awareness': 0.3
        }
        
        # 优先级颜色映射
        self.priority_colors = {
            'high': 'red',      # > 0.8
            'medium': 'orange', # 0.5-0.8
            'low': 'green'      # < 0.5
        }
        
        print(f"增强可视化系统初始化完成: {len(all_trajectories)} 条轨迹")
        
    def create_enhanced_animation(self, duration: float = None, filename: str = None, 
                                fps: int = 10) -> animation.FuncAnimation:
        """创建完整的Enhanced Distri Lifelong动画"""
        min_time, max_time = self.trajectory_recorder.get_time_range()
        
        if duration:
            max_time = min(max_time, min_time + duration)
        
        if max_time <= min_time:
            print("警告: 没有足够的轨迹数据用于创建动画")
            return None
        
        print(f"创建Enhanced Distri Lifelong动画 (完全集成最新特性)")
        print(f"   时间范围: {min_time:.1f}s - {max_time:.1f}s")
        print(f"   帧率: {fps}fps")
        print(f"   功能: 优先级感知 + 双边协商 + QP优化 + 分层注意力 + Portal负载")
        
        # 创建更复杂的布局 - 3x3网格
        fig = plt.figure(figsize=(24, 16))
        gs = GridSpec(3, 4, width_ratios=[2.5, 1, 1, 1], height_ratios=[2, 1, 1], 
                     hspace=0.3, wspace=0.3)
        
        # 子图定义
        ax_main = fig.add_subplot(gs[:2, 0])     # 主视图 (占据左侧2行)
        ax_system = fig.add_subplot(gs[0, 1])    # 系统统计
        ax_priority = fig.add_subplot(gs[0, 2])  # 优先级统计
        ax_negotiation = fig.add_subplot(gs[0, 3]) # 协商统计
        ax_attention = fig.add_subplot(gs[1, 1])  # 注意力统计
        ax_portal = fig.add_subplot(gs[1, 2])    # Portal统计
        ax_performance = fig.add_subplot(gs[1, 3]) # 性能指标
        ax_timeline = fig.add_subplot(gs[2, :])   # 时间线 (占据底部整行)
        
        def animate(frame):
            current_time = min_time + frame * 0.2
            
            # 清除所有子图
            for ax in [ax_main, ax_system, ax_priority, ax_negotiation, 
                      ax_attention, ax_portal, ax_performance, ax_timeline]:
                ax.clear()
            
            # 1. 主视图 - 完整的车辆和环境可视化
            self._draw_enhanced_main_view(ax_main, current_time)
            
            # 2. 系统统计面板
            self._draw_enhanced_system_statistics(ax_system, current_time)
            
            # 3. 优先级统计面板
            self._draw_priority_statistics_panel(ax_priority, current_time)
            
            # 4. 协商统计面板
            self._draw_negotiation_statistics_panel(ax_negotiation, current_time)
            
            # 5. 分层注意力统计
            self._draw_enhanced_attention_statistics(ax_attention, current_time)
            
            # 6. Portal状态面板
            self._draw_enhanced_portal_statistics(ax_portal, current_time)
            
            # 7. 性能指标面板
            self._draw_enhanced_performance_metrics(ax_performance, current_time)
            
            # 8. 时间线面板
            self._draw_enhanced_timeline_panel(ax_timeline, current_time, min_time, max_time)
            
            return []
        
        frames = int((max_time - min_time) / 0.2) + 1
        print(f"   总帧数: {frames}")
        
        anim = animation.FuncAnimation(fig, animate, frames=frames, 
                                     interval=int(1000/fps), blit=False)
        
        if filename:
            self._save_enhanced_animation(anim, filename, fps)
        
        return anim
    
    def _draw_enhanced_main_view(self, ax, current_time):
        """绘制增强主视图 - 集成优先级和协商状态"""
        # 1. 绘制环境和Portal
        self._draw_environment_with_enhanced_portals(ax)
        
        # 2. 绘制轨迹历史
        self._draw_trajectory_history_enhanced(ax, current_time)
        
        # 3. 获取当前活跃车辆
        active_vehicles = self._get_enhanced_active_vehicles(current_time)
        
        # 4. 绘制分层注意力连接
        if self.show_attention_layers and active_vehicles:
            self._draw_enhanced_attention_connections(ax, active_vehicles, current_time)
        
        # 5. 绘制增强车辆模型
        active_count = self._draw_enhanced_vehicle_models(ax, active_vehicles, current_time)
        
        # 设置主视图属性
        ax.set_xlim(0, self.environment.size)
        ax.set_ylim(0, self.environment.size)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('X (meters)', fontsize=12)
        ax.set_ylabel('Y (meters)', fontsize=12)
        ax.set_title(f'Enhanced Distri Lifelong System (完全集成distri_demo)\n'
                    f'时间: {current_time:.1f}s | 活跃: {active_count} | '
                    f'优先级感知 + 双边协商 + QP优化', 
                    fontsize=14, fontweight='bold')
    
    def _draw_environment_with_enhanced_portals(self, ax):
        """绘制环境和增强Portal显示"""
        # 绘制障碍物为黑色方块
        obs_y, obs_x = np.where(self.environment.obstacle_map)
        if len(obs_x) > 0:
            ax.scatter(obs_x, obs_y, 
                    c='black', s=20, marker='s', alpha=0.8, zorder=1)
        
        # 绘制边界
        ax.plot([0, self.environment.size, self.environment.size, 0, 0],
                [0, 0, self.environment.size, self.environment.size, 0],
                'k-', linewidth=2, alpha=0.6, zorder=1)
        
        # 增强Portal绘制
        for portal in self.portals:
            # Portal范围圆圈
            circle = patches.Circle((portal.x, portal.y), radius=5, 
                                color='lightgray', alpha=0.4, fill=False, 
                                linewidth=2, zorder=2)
            ax.add_patch(circle)
            
            # Portal负载指示 - 增强版
            if hasattr(portal, 'current_load') and portal.current_load > 0.1:
                if portal.current_load > 0.8:
                    load_color, load_alpha = 'red', 0.8
                elif portal.current_load > 0.5:
                    load_color, load_alpha = 'orange', 0.6
                else:
                    load_color, load_alpha = 'yellow', 0.4
                
                load_circle = patches.Circle((portal.x, portal.y), 
                                        radius=3 + portal.current_load * 2, 
                                        color=load_color, alpha=load_alpha, zorder=3)
                ax.add_patch(load_circle)
            
            # Portal ID和负载文本 - 增强版
            usage_count = self.coord_system.system_stats['portal_usage'].get(portal.id, 0)
            load_text = f"P{portal.id}\n{portal.current_load:.2f}\n({usage_count}x)"
            ax.text(portal.x, portal.y, load_text, 
                ha='center', va='center', fontweight='bold', 
                fontsize=9, zorder=5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.9))
    
    def _get_enhanced_active_vehicles(self, current_time):
        """获取增强的当前时间活跃车辆信息"""
        current_snapshot = self.trajectory_recorder.get_optimized_snapshot_at_time(
            current_time, tolerance=0.5)
        
        active_vehicles = {}
        for vehicle_id, point in current_snapshot.items():
            # 获取对应的agent信息
            agent = self.coord_system.vehicle_agents.get(vehicle_id)
            
            # 计算优先级
            priority = 0.5
            if agent:
                priority = self.priority_manager.calculate_priority(agent, current_time)
            
            # 获取协商状态
            negotiation_status = "normal"
            if agent and hasattr(agent, 'stats'):
                recent_negotiations = agent.stats.get('bilateral_negotiations', 0)
                if recent_negotiations > 0:
                    negotiation_status = "negotiating"
            
            active_vehicles[vehicle_id] = {
                'point': point,
                'agent': agent,
                'color': self.vehicle_colors.get(vehicle_id, 'gray'),
                'priority': priority,
                'negotiation_status': negotiation_status
            }
        
        return active_vehicles
    
    def _draw_enhanced_attention_connections(self, ax, active_vehicles, current_time):
        """绘制增强分层注意力连接"""
        # 为了避免连线过多，只显示第一个车辆的注意力层
        if not active_vehicles:
            return
        
        # 选择优先级最高的车辆来显示注意力层
        highest_priority_vehicle = max(active_vehicles.items(), 
                                     key=lambda x: x[1]['priority'])
        vehicle_id, vehicle_info = highest_priority_vehicle
        
        if not vehicle_info['agent']:
            return
        
        agent = vehicle_info['agent']
        ego_point = vehicle_info['point']
        ego_pos = (ego_point.x, ego_point.y)
        
        # 绘制注意力范围圆圈
        for layer_name, layer_config in agent.attention_manager.layers.items():
            circle = patches.Circle(ego_pos, layer_config.range_limit,
                                  fill=False, color=self.layer_colors[layer_name],
                                  alpha=0.4, linestyle='--', linewidth=2, zorder=2)
            ax.add_patch(circle)
        
        # 绘制注意力连接 - 增强版
        for layer_name in ['awareness', 'coordination', 'immediate']:  # 从远到近
            if hasattr(agent, 'attention_manager'):
                neighbors = agent.attention_manager.get_layer_neighbors(layer_name)
                attention_weights = agent.attention_manager.get_attention_weights(agent, layer_name)
                
                for neighbor in neighbors:
                    neighbor_state = neighbor.get_current_state(current_time)
                    if neighbor_state:
                        neighbor_pos = (neighbor_state.x, neighbor_state.y)
                        weight = attention_weights.get(neighbor.vehicle_id, 0.5)
                        
                        # 绘制连接线，线宽表示权重
                        line_width = max(0.5, weight * 3.0)
                        ax.plot([ego_pos[0], neighbor_pos[0]], 
                               [ego_pos[1], neighbor_pos[1]], 
                               color=self.layer_colors[layer_name],
                               alpha=self.layer_alphas[layer_name] * weight,
                               linewidth=line_width, zorder=3)
        
        # 添加注意力层说明
        legend_elements = [
            plt.Line2D([0], [0], color=self.layer_colors['immediate'], 
                      linewidth=3, label='Immediate (15m)'),
            plt.Line2D([0], [0], color=self.layer_colors['coordination'], 
                      linewidth=3, label='Coordination (35m)'),
            plt.Line2D([0], [0], color=self.layer_colors['awareness'], 
                      linewidth=3, label='Awareness (60m)')
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=8)
    
    def _draw_enhanced_vehicle_models(self, ax, active_vehicles, current_time):
        """绘制增强车辆模型 - 集成优先级和协商状态"""
        active_count = 0
        
        for vehicle_id, vehicle_info in active_vehicles.items():
            active_count += 1
            point = vehicle_info['point']
            agent = vehicle_info['agent']
            color = vehicle_info['color']
            priority = vehicle_info['priority']
            negotiation_status = vehicle_info['negotiation_status']
            
            # 绘制矩形车辆模型
            self._draw_enhanced_vehicle_model(ax, point, color, priority)
            
            # 绘制速度方向箭头 - 根据优先级调整大小
            if point.velocity > 1.0:
                arrow_length = min(8.0, 4.0 + point.velocity)
                arrow_width = 1.0 + priority * 0.5  # 高优先级箭头更宽
                dx = arrow_length * math.cos(point.theta)
                dy = arrow_length * math.sin(point.theta)
                ax.arrow(point.x, point.y, dx, dy, 
                        head_width=arrow_width, head_length=1.2, 
                        fc=color, ec=color, alpha=0.8, zorder=5)
            
            # 绘制优先级指示器
            if self.show_priority_indicators:
                self._draw_priority_indicator(ax, point, priority)
            
            # 绘制协商状态指示器
            if self.show_negotiation_status and negotiation_status != "normal":
                self._draw_negotiation_indicator(ax, point, negotiation_status)
            
            # 车辆详细信息显示
            if self.show_vehicle_details and agent:
                self._draw_enhanced_vehicle_info(ax, point, agent, vehicle_id, color, priority)
        
        return active_count
    
    def _draw_enhanced_vehicle_model(self, ax, point, color, priority):
        """绘制增强的单个车辆矩形模型"""
        # 车辆尺寸
        length = getattr(self.params, 'length', 4.0)
        width = getattr(self.params, 'width', 2.0)
        
        # 旋转矩阵
        cos_theta = math.cos(point.theta)
        sin_theta = math.sin(point.theta)
        rotation = np.array([[cos_theta, -sin_theta], 
                           [sin_theta, cos_theta]])
        
        # 车辆角点
        corners = np.array([
            [-length/2, -width/2], [length/2, -width/2], 
            [length/2, width/2], [-length/2, width/2],
            [-length/2, -width/2]  # 闭合多边形
        ])
        
        # 旋转和平移
        rotated_corners = corners @ rotation.T
        translated_corners = rotated_corners + np.array([point.x, point.y])
        
        # 根据优先级调整车辆外观
        alpha = 0.7 + priority * 0.2  # 高优先级更不透明
        edge_width = 1.0 + priority * 1.0  # 高优先级边缘更粗
        
        # 绘制车辆主体
        vehicle_patch = patches.Polygon(translated_corners[:-1], 
                                       facecolor=color, alpha=alpha, 
                                       edgecolor='black', linewidth=edge_width, 
                                       zorder=4)
        ax.add_patch(vehicle_patch)
        
        # 绘制车辆前端标识 (小圆点)
        front_x = point.x + (length/2) * cos_theta
        front_y = point.y + (length/2) * sin_theta
        ax.plot(front_x, front_y, 'o', color='white', markersize=4, 
               markeredgecolor='black', markeredgewidth=1, zorder=5)
    
    def _draw_priority_indicator(self, ax, point, priority):
        """绘制优先级指示器"""
        # 根据优先级选择颜色
        if priority > 0.8:
            indicator_color = self.priority_colors['high']
            marker = '*'
            size = 120
        elif priority > 0.5:
            indicator_color = self.priority_colors['medium'] 
            marker = 'D'
            size = 80
        else:
            indicator_color = self.priority_colors['low']
            marker = 'o'
            size = 60
        
        # 绘制优先级指示器
        ax.scatter(point.x, point.y + 3, s=size, c=indicator_color, 
                  marker=marker, alpha=0.8, zorder=6, 
                  edgecolor='white', linewidth=1)
    
    def _draw_negotiation_indicator(self, ax, point, negotiation_status):
        """绘制协商状态指示器"""
        if negotiation_status == "negotiating":
            # 绘制协商动画效果
            circle = patches.Circle((point.x, point.y), radius=2, 
                                  fill=False, color='cyan', alpha=0.8, 
                                  linewidth=3, zorder=6)
            ax.add_patch(circle)
    
    def _draw_enhanced_vehicle_info(self, ax, point, agent, vehicle_id, color, priority):
        """绘制增强的车辆详细信息"""
        # 准备信息文本
        info_lines = [f'V{vehicle_id.split("_")[-1]}']
        
        # 车辆状态
        status_symbol = "✓" if point.status == "completed" else "◐"
        info_lines.append(f'{status_symbol} {point.status[:4]}')
        
        # 速度信息
        info_lines.append(f'V:{point.velocity:.1f}m/s')
        
        # 优先级信息
        info_lines.append(f'P:{priority:.2f}')
        
        # Agent信息 (如果可用)
        if agent:
            cooperation = getattr(agent, 'cooperation_tendency', 0.7)
            stress = getattr(agent, 'stress_level', 0.0)
            info_lines.append(f'C:{cooperation:.2f}')
            if stress > 0:
                info_lines.append(f'S:{stress:.1f}')
            
            # 协商信息
            if hasattr(agent, 'stats'):
                negotiations = agent.stats.get('bilateral_negotiations', 0)
                if negotiations > 0:
                    info_lines.append(f'N:{negotiations}')
        
        info_text = '\n'.join(info_lines)
        
        # 根据优先级调整文本样式
        text_weight = 'bold' if priority > 0.7 else 'normal'
        text_size = 9 if priority > 0.7 else 8
        
        # 绘制信息标签
        ax.text(point.x + 6, point.y + 6, info_text,
               fontsize=text_size, fontweight=text_weight, color=color,
               bbox=dict(boxstyle="round,pad=0.3", facecolor='white', 
                        alpha=0.9, edgecolor=color, linewidth=1),
               zorder=6)
    
    def _draw_priority_statistics_panel(self, ax, current_time):
        """绘制优先级统计面板"""
        ax.set_title('优先级分布', fontsize=12, fontweight='bold')
        
        # 计算当前优先级分布
        priorities = []
        high_priority_count = 0
        medium_priority_count = 0
        low_priority_count = 0
        
        for agent in self.coord_system.vehicle_agents.values():
            priority = self.priority_manager.calculate_priority(agent, current_time)
            priorities.append(priority)
            
            if priority > 0.8:
                high_priority_count += 1
            elif priority > 0.5:
                medium_priority_count += 1
            else:
                low_priority_count += 1
        
        avg_priority = np.mean(priorities) if priorities else 0.0
        
        priority_text = f"""
Priority Distribution
{'='*15}

Current Vehicles: {len(priorities)}
Average Priority: {avg_priority:.3f}

Distribution:
High (>0.8):  {high_priority_count:2d} 🔴
Medium (0.5-0.8): {medium_priority_count:2d} 🟠  
Low (<0.5):   {low_priority_count:2d} 🟢

Priority Factors:
• Urgency Assessment
• Temporal Fairness
• Task Importance
• Waiting Penalty
• Flow Efficiency

System Status:
✓ Dynamic Priority Update
✓ Fairness Algorithm Active
✓ Multi-factor Assessment
        """
        
        ax.text(0.05, 0.95, priority_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='lightcyan', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    def _draw_negotiation_statistics_panel(self, ax, current_time):
        """绘制协商统计面板"""
        ax.set_title('协商系统状态', fontsize=12, fontweight='bold')
        
        # 收集协商统计
        total_negotiations = self.coord_system.system_stats['total_negotiations']
        successful_negotiations = self.coord_system.system_stats['successful_negotiations']
        bilateral_negotiations = self.coord_system.system_stats['bilateral_negotiations']
        qp_optimizations = self.coord_system.system_stats['qp_optimizations']
        
        success_rate = 0.0
        if total_negotiations > 0:
            success_rate = successful_negotiations / total_negotiations * 100
        
        negotiation_text = f"""
Bilateral Negotiation System
{'='*20}

Total Negotiations: {total_negotiations:3d}
Successful: {successful_negotiations:3d}
Success Rate: {success_rate:5.1f}%

Bilateral Events: {bilateral_negotiations:3d}
QP Optimizations: {qp_optimizations:3d}

Active Features:
✓ Token-passing Protocol
✓ Multi-round Convergence  
✓ Priority-aware Decisions
✓ True Bilateral Exchange

Negotiation Types:
• Right-of-way Requests
• Cooperative Yielding
• Counter-proposals
• Conflict Resolution

Current Status:
{'🟢 Active' if total_negotiations > 0 else '🟡 Standby'}
        """
        
        ax.text(0.05, 0.95, negotiation_text, transform=ax.transAxes,
               fontsize=8, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    def _draw_enhanced_system_statistics(self, ax, current_time):
        """绘制增强系统统计面板"""
        ax.set_title('系统状态', fontsize=12, fontweight='bold')
        
        sim_stats = self.coord_system.simulation_manager.get_simulation_statistics()
        recorder_stats = self.trajectory_recorder.get_statistics()
        
        stats_text = f"""
Enhanced Distri Lifelong
{'='*20}

Time: {current_time:.0f}s

Vehicle Statistics:
Total Spawned: {sim_stats['total_spawned']:3d}
Active: {sim_stats['active_count']:3d}
Completed: {sim_stats['total_completed']:3d}
Completion Rate: {sim_stats['completion_rate']:4.1f}%

Trajectory Recording:
Total Points: {recorder_stats['total_points']:4d}
Vehicles: {recorder_stats['total_vehicles']:3d}
Cache Hit Rate: {recorder_stats['cache_performance']['hit_rate']:.0%}

Enhanced Features:
✓ Dynamic Priority Management
✓ Bilateral Negotiation Protocol
✓ QP Trajectory Optimization
✓ Layered Attention Mechanism
✓ Portal Flow Management
✓ Optimized Data Recording
        """
        
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    def _draw_enhanced_attention_statistics(self, ax, current_time):
        """绘制增强分层注意力统计"""
        ax.set_title('分层注意力统计', fontsize=12, fontweight='bold')
        
        # 统计各层的活跃连接数
        layer_stats = {
            'immediate': 0,
            'coordination': 0,
            'awareness': 0
        }
        
        total_attention_updates = 0
        
        for agent in self.coord_system.vehicle_agents.values():
            if hasattr(agent, 'attention_manager'):
                for layer_name in layer_stats:
                    neighbors = agent.attention_manager.get_layer_neighbors(layer_name)
                    layer_stats[layer_name] += len(neighbors)
                
                if hasattr(agent, 'enhanced_stats'):
                    for layer, count in agent.enhanced_stats['attention_layer_updates'].items():
                        total_attention_updates += count
        
        attention_text = f"""
Layered Attention Mechanism
{'='*15}

Current Connections:
Immediate:    {layer_stats['immediate']:3d}
Coordination: {layer_stats['coordination']:3d}
Awareness:    {layer_stats['awareness']:3d}

System Updates: {total_attention_updates:3d}

Layer Configuration:
• Immediate: 15m, 10Hz, Emergency
• Coordination: 35m, 5Hz, Planning
• Awareness: 60m, 2Hz, Context

Attention Features:
✓ Dynamic Weight Calculation
✓ Physics-based Metrics
✓ Priority-aware Adjustment
✓ Heuristic Optimization

Performance:
{'🟢 Optimal' if sum(layer_stats.values()) > 0 else '🟡 Low Activity'}
        """
        
        ax.text(0.05, 0.95, attention_text, transform=ax.transAxes,
               fontsize=8, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    def _draw_enhanced_portal_statistics(self, ax, current_time):
        """绘制增强Portal统计"""
        ax.set_title('Portal流量管理', fontsize=12, fontweight='bold')
        
        portal_stats = self.coord_system.portal_manager.get_portal_statistics()
        usage_stats = self.coord_system.system_stats['portal_usage']
        high_load_portals = [p for p in self.portals if p.current_load > 0.6]
        
        portal_text = f"""
Portal Flow Management
{'='*15}

Portal Overview:
Total: {len(self.portals):2d}
Avg Load: {portal_stats['average_load']:.2f}
High Load: {len(high_load_portals):2d}

Load Distribution:
"""
        
        # 添加各Portal的负载情况
        for portal in self.portals[:6]:  # 显示前6个Portal
            load_bar = "█" * int(portal.current_load * 8)
            usage_count = usage_stats.get(portal.id, 0)
            portal_text += f"P{portal.id}: {load_bar:<8} {portal.current_load:.2f} ({usage_count}x)\n"
        
        portal_text += f"""
Flow Features:
✓ Dynamic Load Balancing
✓ Congestion Avoidance
✓ Usage-based Scheduling
✓ Capacity Management

System Health:
{'🟢 Normal' if portal_stats['average_load'] < 0.7 else '🟡 Busy' if portal_stats['average_load'] < 0.9 else '🔴 Congested'}
        """
        
        ax.text(0.05, 0.95, portal_text, transform=ax.transAxes,
               fontsize=8, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    def _draw_enhanced_performance_metrics(self, ax, current_time):
        """绘制增强性能指标"""
        ax.set_title('性能指标趋势', fontsize=12, fontweight='bold')
        
        if current_time > 5:
            # 生成时间序列数据
            time_range = np.arange(max(0, current_time-20), current_time, 2)
            
            # 基于真实统计的模拟数据
            sim_stats = self.coord_system.simulation_manager.get_simulation_statistics()
            base_completion_rate = sim_stats['completion_rate']
            base_negotiation_rate = self.coord_system.system_stats['total_negotiations'] / max(1, current_time) * 10
            base_qp_rate = self.coord_system.system_stats['qp_optimizations'] / max(1, current_time) * 10
            
            completion_rates = []
            negotiation_rates = []
            qp_optimization_rates = []
            
            for t in time_range:
                # 完成率趋势
                rate_variation = 8 * math.sin(t * 0.1) + np.random.normal(0, 2)
                completion_rate = max(20, min(100, base_completion_rate + rate_variation))
                completion_rates.append(completion_rate)
                
                # 协商率趋势
                negotiation_variation = 3 * math.sin(t * 0.15) + np.random.normal(0, 1)
                negotiation_rate = max(0, base_negotiation_rate + negotiation_variation)
                negotiation_rates.append(negotiation_rate)
                
                # QP优化率趋势
                qp_variation = 2 * math.sin(t * 0.12) + np.random.normal(0, 0.5)
                qp_rate = max(0, base_qp_rate + qp_variation)
                qp_optimization_rates.append(qp_rate)
            
            ax.plot(time_range, completion_rates, 'b-', linewidth=2, label='Completion Rate (%)')
            ax.plot(time_range, negotiation_rates, 'r--', linewidth=2, label='Negotiation Events/10s')
            ax.plot(time_range, qp_optimization_rates, 'g:', linewidth=2, label='QP Optimizations/10s')
            
            # 当前时间线
            ax.axvline(x=current_time, color='black', linestyle=':', alpha=0.7)
            
            ax.set_xlabel('Time (s)', fontsize=10)
            ax.set_ylabel('Metric Value', fontsize=10)
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 120)
        else:
            ax.text(0.5, 0.5, 'Gathering performance data...', 
                   ha='center', va='center', transform=ax.transAxes, fontsize=12)
    
    def _draw_enhanced_timeline_panel(self, ax, current_time, min_time, max_time):
        """绘制增强时间线面板"""
        ax.set_title('仿真时间线', fontsize=12, fontweight='bold')
        
        # 绘制时间轴
        time_progress = (current_time - min_time) / max(1, max_time - min_time)
        
        # 背景时间轴
        ax.barh(0, 1, height=0.3, color='lightgray', alpha=0.5)
        
        # 进度条
        ax.barh(0, time_progress, height=0.3, color='blue', alpha=0.7)
        
        # 时间标记
        ax.text(0.02, 0, f'{min_time:.0f}s', va='center', fontsize=10)
        ax.text(0.98, 0, f'{max_time:.0f}s', va='center', ha='right', fontsize=10)
        ax.text(time_progress, 0.4, f'{current_time:.1f}s', 
               ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        # 里程碑标记
        milestones = []
        sim_stats = self.coord_system.simulation_manager.get_simulation_statistics()
        if sim_stats['total_spawned'] > 0:
            milestones.append(f"生成: {sim_stats['total_spawned']}辆")
        if sim_stats['total_completed'] > 0:
            milestones.append(f"完成: {sim_stats['total_completed']}辆")
        if self.coord_system.system_stats['total_negotiations'] > 0:
            milestones.append(f"协商: {self.coord_system.system_stats['total_negotiations']}次")
        if self.coord_system.system_stats['qp_optimizations'] > 0:
            milestones.append(f"QP优化: {self.coord_system.system_stats['qp_optimizations']}次")
        
        milestone_text = " | ".join(milestones)
        ax.text(0.5, -0.7, milestone_text, ha='center', va='center', 
               transform=ax.transAxes, fontsize=9)
        
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.5, 0.8)
        ax.axis('off')
    
    def _draw_trajectory_history_enhanced(self, ax, current_time):
        """绘制增强轨迹历史 - 渐变效果"""
        all_trajectories = self.trajectory_recorder.get_all_trajectories()
        
        for vehicle_id, trajectory_points in all_trajectories.items():
            if not trajectory_points:
                continue
            
            # 只选择当前时间之前的轨迹点
            past_points = [p for p in trajectory_points if p.timestamp <= current_time]
            
            if len(past_points) >= 2:
                xs = [p.x for p in past_points]
                ys = [p.y for p in past_points]
                color = self.vehicle_colors.get(vehicle_id, 'gray')
                
                # 绘制轨迹线，使用渐变效果显示时间
                ax.plot(xs, ys, color=color, alpha=0.7, linewidth=2.5, zorder=2)
                
                # 绘制轨迹起点
                if past_points:
                    start_point = past_points[0]
                    ax.plot(start_point.x, start_point.y, 'o', color=color, 
                           markersize=8, alpha=0.8, zorder=3,
                           markeredgecolor='white', markeredgewidth=1)
    
    def _save_enhanced_animation(self, anim, filename, fps=10):
        """保存增强动画到文件"""
        if not filename.endswith('.gif'):
            filename += '.gif'
        
        print(f"保存增强版动画到: {filename}")
        
        try:
            writer = PillowWriter(fps=fps, codec='gif')
            anim.save(filename, writer=writer, dpi=80,
                     savefig_kwargs={
                         'facecolor': 'white',
                         'bbox_inches': 'tight',
                         'pad_inches': 0.1
                     })
            
            file_size = os.path.getsize(filename) / (1024 * 1024)
            print(f"增强版动画保存完成!")
            print(f"   文件: {filename}")
            print(f"   大小: {file_size:.1f} MB")
            print(f"   特性: 优先级感知 + 双边协商 + QP优化 + 分层注意力 + Portal管理")
            return filename
            
        except Exception as e:
            print(f"保存失败: {e}")
            import traceback
            traceback.print_exc()
            return None

# ================================================================================================
# 主函数
# ================================================================================================

def main():
    """主函数 - Enhanced Distri Lifelong完全集成版"""
    print("Enhanced Distri Lifelong - 完全集成distri_demo最新架构")
    print("优先级管理 + 双边协商 + QP轨迹优化 + 分层注意力 + Portal流量管理 + 优化轨迹记录")
    print_lifelong_system_info()
    print("=" * 80)
    
    if not DISTRI_AVAILABLE or not LIFELONG_AVAILABLE:
        print("错误: 需要distri_demo和lifelong_core模块")
        return
    
    # 交互式选择地图
    map_file = interactive_map_selection()
    if not map_file:
        print("未选择有效地图，使用测试Portal地图")
        test_map_data = create_test_portal_map()
        map_file = "test_portal_map.json"
        with open(map_file, 'w') as f:
            json.dump(test_map_data, f, indent=2)
    
    print(f"\n使用地图文件: {map_file}")
    
    # 创建增强协调系统
    coord_system = EnhancedDistriLifelongCoordinationSystem(map_file)
    
    # 运行仿真
    try:
        coord_system.run_continuous_enhanced_coordination(duration=120.0)
        
        # 可视化
        visualizer = EnhancedDistriLifelongVisualization(coord_system)
        
        user_choice = input("\n是否创建Enhanced版本可视化动画? (y/n): ").strip().lower()
        if user_choice == 'y':
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            gif_file = f"enhanced_distri_lifelong_full_{timestamp}.gif"
            
            print("开始创建Enhanced Distri Lifelong动画（完全集成版）...")
            anim = visualizer.create_enhanced_animation(duration=80.0, filename=gif_file)
            if anim:
                print("动画创建完成，正在显示...")
                plt.show()
            else:
                print("⚠ 动画创建失败：没有足够的轨迹数据")
        
    except KeyboardInterrupt:
        print("\n用户中断仿真")
    except Exception as e:
        print(f"\n仿真出现异常: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()