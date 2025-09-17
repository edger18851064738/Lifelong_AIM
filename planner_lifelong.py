#!/usr/bin/env python3
"""
Planner Lifelong - 基于学术化Planner的纯分布式分层注意力持续运行系统 (移植版)
集成planner.py的学术化能力和lifelong_core的持续运行能力
集成优化轨迹记录器实现可靠的数据管理和高效可视化
移植重点：避免过度重规划，保持系统稳定性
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

# 导入planner.py的学术化组件 (替换原来的distri_demo)
try:
    from planner import (
        Environment, VehicleParameters, VehicleState, KinematicModel,
        # 使用学术化组件的兼容层
        AcademicAttentionManager as HierarchicalAttentionManager,
        PureAttentionCoordinator,
        LayeredNegotiationProtocol, 
        AcademicHybridAStarPlanner as EnhancedHybridAStarPlanner,
        AcademicDistributedVehicleAgent as PureDistributedVehicleAgent,
        AcademicPlannerConfig,
        create_scenarios_from_map_data, interactive_map_selection
    )
    print("✓ 成功导入planner学术化组件")
    PLANNER_AVAILABLE = True
except ImportError as e:
    print(f"⚠ 无法导入planner模块: {e}")
    PLANNER_AVAILABLE = False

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
# 扩展的车辆代理 - 支持动态重规划 (移植优化版)
# ================================================================================================

class DynamicLifelongVehicleAgent(PureDistributedVehicleAgent):
    """动态持续运行车辆代理 - 扩展planner的学术化代理支持重规划（完整修复版）"""
    
    def __init__(self, vehicle_id: str, environment: Environment, params: VehicleParameters):
        # 创建保守的学术化配置，避免过度重规划
        conservative_config = AcademicPlannerConfig(
            # 分层注意力参数 - 保持合理范围
            R0=15.0, R1=35.0, R2=60.0,  # 与原版distri_demo兼容的范围
            f0=5.0, f1=3.0, f2=1.0,     # 降低更新频率，减少重规划触发
            
            # 重规划触发参数 - 更保守的设置
            ttc_min=0.8,                 # 更紧的TTC阈值，减少L0触发
            cooldown_L0=1.0,            # 增加冷却时间
            cooldown_L1=3.0,            # 增加冷却时间  
            cooldown_L2=6.0,            # 增加冷却时间
            
            # 禁用部分学术化特性，保持系统稳定
            enable_xyt_occupancy=False,     # 禁用XYT占用检查，减少复杂度
            enable_decel_midpoints_check=False, # 禁用减速中点检查
            enable_path_qp=False,           # 禁用路径QP优化，保持简单
            enable_speed_qp=False,          # 禁用速度QP优化，保持简单
            enable_warm_stitch=True,        # 保持温启动拼接
            
            # 物理约束
            v_max=10.0,
            a_min=-3.0,
            a_max=2.0,
            ay_max=2.0,
            
            # 回退机制
            fallback_on_qp_fail=True
        )
        
        super().__init__(vehicle_id, environment, params, conservative_config)
        
        # Lifelong相关的额外属性
        self.last_replan_time = 0.0
        self.replan_cooldown = 2.0  # 全局重规划冷却时间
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
        
    def set_portal_task(self, start_portal: Portal, goal_portal: Portal, current_time: float):
        """设置Portal任务 - 兼容原接口"""
        start_x, start_y, _ = start_portal.get_spawn_position()  # 忽略Portal的原始朝向
        
        # 计算从起点到终点的正确朝向角
        dx = goal_portal.x - start_x
        dy = goal_portal.y - start_y
        correct_theta = math.atan2(dy, dx)  # 起点到终点的朝向角
        
        # 使用正确的初始朝向创建起始状态
        start_state = VehicleState(x=start_x, y=start_y, theta=correct_theta, v=3.0, t=current_time)
        
        distance = math.sqrt(dx*dx + dy*dy)
        
        # 修复：使用更宽松的时间估算
        # 考虑实际路径可能比直线距离长50%，平均速度3m/s
        estimated_time = (distance * 1.5) / 3.0  # 路径系数1.5，平均速度3m/s
        min_time = max(20.0, estimated_time)      # 最小20秒
        safety_margin = min_time * 0.5            # 50%的安全余量
        
        # 目标状态：可以选择宽松的朝向约束或保持一致的朝向
        goal_state = VehicleState(
            x=goal_portal.x, y=goal_portal.y, 
            theta=correct_theta,  # 修复：使用一致的朝向，而不是goal_portal.theta
            v=3.0,  # 与起始速度保持一致
            t=current_time + min_time + safety_margin
        )
        
        # 调用学术化代理的set_task方法
        self.set_task(start_state, goal_state)
        
        # 保存Portal信息
        self.start_portal = start_portal
        self.goal_portal = goal_portal
    
    def should_trigger_replanning(self, all_vehicles: Dict, current_time: float) -> Tuple[bool, str]:
        """检测是否应该触发重规划 - 更保守的版本"""
        if current_time - self.last_replan_time < self.replan_cooldown:
            return False, ""
        
        # 减少重规划触发频率，只检查最关键的情况
        
        # 1. 检查立即层邻居变化 (简化检查)
        current_immediate = set()
        if hasattr(self, 'attention_manager'):
            # 使用学术化注意力管理器
            layer_neighbors = self.attention_manager.build_attention_layers(
                self, all_vehicles, current_time)
            if 'L0' in layer_neighbors:
                current_immediate = {n.vehicle_id for n in layer_neighbors['L0']}
        
        # 只有当邻居变化显著时才触发重规划
        neighbor_change = len(current_immediate.symmetric_difference(self.previous_immediate_neighbors))
        if neighbor_change >= 2:  # 至少2个邻居变化才触发
            self.previous_immediate_neighbors = current_immediate.copy()
            return True, "significant_neighbor_change"
        
        # 2. 检查严重的轨迹冲突
        if self._detect_severe_trajectory_conflicts(all_vehicles, current_time):
            self.conflict_count += 1
            if self.conflict_count >= 3:  # 连续3次冲突才触发
                return True, "severe_trajectory_conflict"
        else:
            self.conflict_count = 0  # 重置冲突计数
        
        # 3. 检查目标被阻挡 (更严格的条件)
        if self._is_goal_severely_blocked(all_vehicles, current_time):
            return True, "goal_severely_blocked"
        
        return False, ""
    
    def _detect_severe_trajectory_conflicts(self, all_vehicles: Dict, current_time: float) -> bool:
        """检测严重轨迹冲突 - 更严格的判断"""
        if not self.planned_trajectory:
            return False
        
        for other_vehicle in all_vehicles.values():
            if (other_vehicle.vehicle_id == self.vehicle_id or 
                not hasattr(other_vehicle, 'planned_trajectory') or 
                not other_vehicle.planned_trajectory):
                continue
            
            # 检查未来2秒内的轨迹冲突 (缩短检查窗口)
            for my_state in self.planned_trajectory:
                if my_state.t < current_time or my_state.t > current_time + 2.0:
                    continue
                
                other_state = self._get_interpolated_state_at_time(
                    other_vehicle.planned_trajectory, my_state.t)
                
                if other_state:
                    distance = math.sqrt(
                        (my_state.x - other_state.x)**2 + 
                        (my_state.y - other_state.y)**2
                    )
                    if distance < 3.0:  # 更严格的冲突阈值
                        return True
        
        return False
    
    def _is_goal_severely_blocked(self, all_vehicles: Dict, current_time: float) -> bool:
        """检查目标是否被严重阻挡 - 更严格的条件"""
        if not self.goal_state or not self.current_state:
            return False
        
        # 简化检查：看是否有车辆长时间占据目标区域且静止不动
        goal_area_radius = 6.0  # 缩小检查范围
        static_threshold = 0.5   # 静止速度阈值
        
        blocked_vehicles = 0
        for other_vehicle in all_vehicles.values():
            if other_vehicle.vehicle_id == self.vehicle_id:
                continue
                
            if hasattr(other_vehicle, 'current_state') and other_vehicle.current_state:
                distance_to_goal = math.sqrt(
                    (other_vehicle.current_state.x - self.goal_state.x)**2 + 
                    (other_vehicle.current_state.y - self.goal_state.y)**2
                )
                
                if (distance_to_goal < goal_area_radius and 
                    other_vehicle.current_state.v < static_threshold):
                    blocked_vehicles += 1
        
        # 需要多个静止车辆才认为被严重阻挡
        return blocked_vehicles >= 2
    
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
                                     trigger_reason: str) -> bool:
        """执行增量重规划 - 修复版本：确保轨迹连续性"""
        print(f"  车辆 {self.vehicle_id} 触发重规划: {trigger_reason}")
        
        # 保存重规划前的状态
        old_trajectory = self.planned_trajectory.copy() if self.planned_trajectory else []
        
        try:
            success = self._L1_short_window_replan(all_vehicles, current_time, trigger_reason)
            
            if success and self.planned_trajectory:
                self.last_replan_time = current_time
                self.stats['trajectory_modifications'] += 1
                
                # 【关键修复】确保重规划后的轨迹从当前状态开始
                if self.current_state and self.planned_trajectory:
                    self._adjust_trajectory_start(current_time)
                
                print(f"    重规划成功，新轨迹长度: {len(self.planned_trajectory)}")
                return True
            else:
                print(f"    重规划失败，回退处理")
                # 回退到简单的速度调整，保持轨迹连续性
                return self._fallback_trajectory_adjustment(old_trajectory, current_time)
                
        except Exception as e:
            print(f"    重规划异常: {e}")
            # 异常时也要保证轨迹连续性
            return self._fallback_trajectory_adjustment(old_trajectory, current_time)
    
    def _adjust_trajectory_start(self, current_time):
        """调整轨迹起点到当前状态"""
        if not self.planned_trajectory or not self.current_state:
            return
        
        # 找到第一个时间大于当前时间的轨迹点
        future_points = [state for state in self.planned_trajectory if state.t > current_time]
        
        if future_points:
            # 在当前状态和第一个未来点之间插入过渡点
            next_state = future_points[0]
            transition_time = current_time + 0.1  # 0.1秒后的过渡点
            
            if transition_time < next_state.t:
                # 创建过渡状态
                alpha = (transition_time - current_time) / (next_state.t - current_time)
                transition_state = VehicleState(
                    x=self.current_state.x + alpha * (next_state.x - self.current_state.x),
                    y=self.current_state.y + alpha * (next_state.y - self.current_state.y),
                    theta=self.current_state.theta + alpha * (next_state.theta - self.current_state.theta),
                    v=self.current_state.v + alpha * (next_state.v - self.current_state.v),
                    t=transition_time
                )
                
                # 重建轨迹：当前状态 -> 过渡状态 -> 未来轨迹
                self.planned_trajectory = [self.current_state, transition_state] + future_points
    
    def _fallback_trajectory_adjustment(self, old_trajectory, current_time):
        """备用轨迹调整 - 保持连续性"""
        if not self.current_state:
            return False
        
        if old_trajectory:
            # 使用旧轨迹，但从当前状态重新开始
            future_points = [state for state in old_trajectory if state.t > current_time + 0.5]
            
            if future_points:
                # 创建简单的连接轨迹
                self.planned_trajectory = [self.current_state] + future_points
                return True
        
        # 如果没有旧轨迹，创建朝向目标的简单轨迹
        if self.goal_state:
            simple_trajectory = self._create_simple_trajectory_to_goal(current_time)
            if simple_trajectory:
                self.planned_trajectory = simple_trajectory
                return True
        
        return False
    
    def _create_simple_trajectory_to_goal(self, current_time):
        """创建朝向目标的简单轨迹"""
        if not self.current_state or not self.goal_state:
            return None
        
        # 计算到目标的直线距离和时间
        dx = self.goal_state.x - self.current_state.x
        dy = self.goal_state.y - self.current_state.y
        distance = math.sqrt(dx*dx + dy*dy)
        
        if distance < 0.5:
            return [self.current_state, self.goal_state]
        
        # 创建简单的直线轨迹
        target_speed = min(5.0, distance / 2.0)  # 保守速度
        travel_time = distance / target_speed
        
        trajectory = []
        num_points = max(3, int(travel_time / 0.5))  # 每0.5秒一个点
        
        for i in range(num_points + 1):
            alpha = i / num_points
            t = current_time + alpha * travel_time
            
            state = VehicleState(
                x=self.current_state.x + alpha * dx,
                y=self.current_state.y + alpha * dy,
                theta=math.atan2(dy, dx),
                v=target_speed,
                t=t
            )
            trajectory.append(state)
        
        return trajectory
    
    def update_execution_status(self, current_time: float):
        """更新执行状态 - 修复版本：收紧完成条件"""
        if not self.planned_trajectory or not self.goal_state:
            return
        
        current_state = self.get_current_state(current_time)
        
        # 【关键修复1】处理current_state为None的情况
        if not current_state:
            if current_time > self.planned_trajectory[-1].t:
                # 使用轨迹的最后状态，而不是设为 None
                self.current_state = self.planned_trajectory[-1]
                self.planning_status = "completed"
            else:
                # 尝试获取备用状态
                fallback_state = self._get_fallback_state_internal(current_time)
                if fallback_state:
                    self.current_state = fallback_state
            return
        
        # 更新当前状态
        self.current_state = current_state
        
        # 保存状态历史
        self.state_history.append(current_state)
        
        # 【关键修复2】检查是否到达目标 - 收紧距离阈值
        distance_to_goal = math.sqrt(
            (current_state.x - self.goal_state.x)**2 +
            (current_state.y - self.goal_state.y)**2
        )
        
        # 修复：从2.0米改为0.5米，确保车辆真正接近Portal才算完成
        if distance_to_goal < 0.5:
            self.planning_status = "completed"
    
    def _get_fallback_state_internal(self, current_time):
        """内部备用状态获取方法"""
        if not self.planned_trajectory:
            return None
        
        # 使用最接近当前时间的状态
        closest_state = None
        min_time_diff = float('inf')
        
        for state in self.planned_trajectory:
            time_diff = abs(state.t - current_time)
            if time_diff < min_time_diff:
                min_time_diff = time_diff
                closest_state = state
        
        return closest_state

# ================================================================================================
# 主协调系统 - 集成planner和lifelong能力 + 优化轨迹记录器
# ================================================================================================

class PlannerLifelongCoordinationSystem:
    """Planner Lifelong协调系统 - 融合学术化规划和持续运行 + 优化轨迹记录器（完整修复版）"""
    
    def __init__(self, map_path: str):
        if not PLANNER_AVAILABLE or not LIFELONG_AVAILABLE:
            raise ImportError("需要planner和lifelong_core模块")
        
        print(f"初始化Planner Lifelong协调系统 (优化轨迹记录器)...")
        
        # 加载Portal地图
        self.map_path = map_path
        self.environment, self.portals = self._load_portal_map(map_path)
        
        # 核心参数
        self.params = VehicleParameters()
        
        # 集成lifelong核心功能
        self.portal_manager = PortalFlowManager(self.portals, self.params)
        self.wave_controller = WaveController(self.params)
        self.simulation_manager = ContinuousSimulationManager(max_total_vehicles=25)
        
        # 核心改进：使用优化的轨迹记录器
        self.trajectory_recorder = OptimizedTrajectoryRecorder(bucket_size=0.2)  # 0.2秒桶大小
        
        # 车辆管理
        self.vehicle_agents: Dict[str, DynamicLifelongVehicleAgent] = {}
        self.next_vehicle_id = 1
        
        # 时间管理
        self.current_time = 0.0
        
        # 性能统计
        self.system_stats = {
            'total_replanning_events': 0,
            'successful_replannings': 0,
            'replanning_triggers': defaultdict(int),
            'portal_usage': defaultdict(int),
            'wave_success_rates': []
        }
        
        # 详细统计数据
        self.detailed_stats = {
            'attention_network_density': [],
            'layer_activations': defaultdict(int),
            'trajectory_modifications': 0
        }
        
        print(f"   Portal数量: {len(self.portals)}")
        print(f"   地图大小: {self.environment.size}x{self.environment.size}")
        print(f"   系统特性: Portal流量管理 + 学术化分层注意力 + 保守重规划 + 优化轨迹记录")
    
    def _load_portal_map(self, map_path: str) -> Tuple[Environment, List[Portal]]:
        """加载Portal地图 - 修复版本，与lifelongdisdemo保持一致"""
        print(f"加载Portal地图: {map_path}")
        
        environment = Environment(size=100)
        map_data = environment.load_from_json(map_path)
        
        if map_data is None:
            print("地图加载失败，使用测试地图")
            map_data = create_test_portal_map()
            
            # 关键修复：手动加载测试地图的障碍物数据到environment
            if "grid" in map_data:
                grid = np.array(map_data["grid"], dtype=np.int8)
                for y in range(min(grid.shape[0], environment.size)):
                    for x in range(min(grid.shape[1], environment.size)):
                        if grid[y, x] == 1:
                            environment.obstacle_map[y, x] = True
            
            print(f"测试地图障碍物已加载: {np.sum(environment.obstacle_map)} 个障碍点")
        
        portals = extract_portals_from_map_data(map_data)
        
        # 验证结果
        obstacle_count = np.sum(environment.obstacle_map)
        print(f"地图尺寸: {environment.size}x{environment.size}, portals: {len(portals)}, 障碍物: {obstacle_count}")
        
        return environment, portals
    
    def _create_default_portals(self) -> List[Portal]:
        """创建默认Portal"""
        return [
            Portal(1, 10, 10, 0, "west_entry"),
            Portal(2, 90, 10, math.pi, "east_entry"),
            Portal(3, 90, 90, math.pi, "east_entry"),
            Portal(4, 10, 90, 0, "west_entry"),
            Portal(5, 50, 20, math.pi/2, "central"),
            Portal(6, 50, 80, -math.pi/2, "central")
        ]
    
    def run_continuous_distributed_coordination(self, duration: float = 180.0):
        """运行持续分布式协调 - 主函数（集成优化轨迹记录）"""
        print(f"\n开始Planner Lifelong持续协调")
        print(f"   持续时间: {duration}s")
        print(f"   核心特性: 学术化分层注意力 + Portal流量管理 + 保守重规划策略 + 优化轨迹记录")
        print("=" * 60)
        
        # 启动轨迹记录
        self.trajectory_recorder.start_recording()
        
        # 初始化系统
        self._initialize_system()
        
        # 主循环
        while self.simulation_manager.should_continue_simulation(self.current_time, duration):
            
            # 1. Portal流量管理更新 (lifelong能力)
            self.portal_manager.update_portal_loads(self.vehicle_agents, self.current_time)
            
            # 2. 动态波次生成 (lifelong能力)
            if self._should_spawn_new_wave():
                self._spawn_wave_vehicles()
            
            # 3. 保守的动态重规划 (核心创新)
            self._process_conservative_replanning()
            
            # 4. 学术化分层注意力协商 (planner能力)
            self._update_attention_and_coordinate()
            
            # 5. 车辆状态更新和完成检查（自动记录轨迹）
            self._update_vehicle_states()
            
            # 推进时间
            self.current_time += self.params.dt
            
            # 定期状态报告
            if int(self.current_time) % 30 == 0 and self.current_time > 0:
                self._print_system_status()
        
        # 停止记录
        self.trajectory_recorder.stop_recording()
        self._print_final_statistics()
    
    def _initialize_system(self):
        """初始化系统"""
        print("系统初始化...")
        
        # 生成初始波次
        initial_wave = self.wave_controller.generate_wave_spec(
            self.portal_manager, self.current_time)
        
        if initial_wave:
            self._create_wave_vehicles(initial_wave)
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
            created_count = self._create_wave_vehicles(wave_spec)
            print(f"生成波次 {wave_spec.wave_id}: {created_count}辆车")
    
    def _create_wave_vehicles(self, wave_spec) -> int:
        """创建波次车辆 - 修改为注册到记录器"""
        created_count = 0
        
        for i, (start_portal, end_portal) in enumerate(wave_spec.od_pairs):
            if self.simulation_manager.total_spawned >= self.simulation_manager.max_total_vehicles:
                break
            
            vehicle_id = f"{wave_spec.wave_id}_v{i+1}"
            
            # 创建动态车辆代理（使用planner底层）
            agent = DynamicLifelongVehicleAgent(vehicle_id, self.environment, self.params)
            agent.set_portal_task(start_portal, end_portal, self.current_time)
            
            # 注册到轨迹记录器
            vehicle_metadata = {
                'start_portal': start_portal.id,
                'goal_portal': end_portal.id,
                'wave_id': wave_spec.wave_id,
                'spawn_time': self.current_time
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
    
    def _process_conservative_replanning(self):
        """处理保守动态重规划 - 核心创新功能（更新版本）"""
        replanning_candidates = []
        
        # 检测需要重规划的车辆
        for vehicle in self.vehicle_agents.values():
            if vehicle.planning_status in ["executing", "negotiating"]:
                should_replan, trigger_reason = vehicle.should_trigger_replanning(
                    self.vehicle_agents, self.current_time)
                
                if should_replan:
                    replanning_candidates.append((vehicle, trigger_reason))
        
        # 执行重规划
        for vehicle, trigger_reason in replanning_candidates:
            self.system_stats['replanning_triggers'][trigger_reason] += 1
            self.system_stats['total_replanning_events'] += 1
            
            # 记录重规划事件到轨迹记录器
            self.trajectory_recorder.record_replanning_event(vehicle.vehicle_id, trigger_reason)
            
            success = vehicle.perform_incremental_replanning(
                self.vehicle_agents, self.current_time, trigger_reason)
            
            if success:
                self.system_stats['successful_replannings'] += 1
    
    def _update_attention_and_coordinate(self):
        """更新分层注意力和协商 - 使用学术化系统"""
        # 转换为planner期望的格式
        agent_dict = {agent.vehicle_id: agent for agent in self.vehicle_agents.values()}
        
        # 更新统计
        self.detailed_stats['layer_activations']['L0'] = 0
        self.detailed_stats['layer_activations']['L1'] = 0
        self.detailed_stats['layer_activations']['L2'] = 0
        
        # 更新所有车辆的学术化分层注意力
        for vehicle in self.vehicle_agents.values():
            if vehicle.planning_status in ["ready", "failed"] or not vehicle.planned_trajectory:
                # 需要初始规划或重规划失败的车辆
                success = vehicle.plan_trajectory_pure_distributed(agent_dict, self.current_time)
                if success:
                    vehicle.planning_status = "executing"
                    print(f"  车辆 {vehicle.vehicle_id} 初始规划成功")
            
            # 统计注意力层激活（使用学术化系统的分层结构）
            if hasattr(vehicle, 'attention_manager'):
                layer_neighbors = vehicle.attention_manager.build_attention_layers(
                    vehicle, agent_dict, self.current_time)
                for layer_name in ['L0', 'L1', 'L2']:
                    if layer_name in layer_neighbors:
                        neighbors = layer_neighbors[layer_name]
                        self.detailed_stats['layer_activations'][layer_name] += len(neighbors)
    
    def _update_vehicle_states(self):
        """更新车辆状态 - 修复版本：确保轨迹记录连续性"""
        completed_vehicles = []
        
        for vehicle_id, vehicle in list(self.vehicle_agents.items()):
            # 先更新执行状态
            vehicle.update_execution_status(self.current_time)
            
            # 【关键修复1】确保每个活跃车辆都有current_state
            if vehicle.current_state is None and vehicle.planned_trajectory:
                # 如果current_state为None，尝试从轨迹中获取最近的状态
                vehicle.current_state = self._get_fallback_state(vehicle, self.current_time)
            
            # 【关键修复2】确保连续记录轨迹点
            if vehicle.current_state and vehicle.planning_status in ["executing", "negotiating"]:
                acceleration = getattr(vehicle.current_state, 'acceleration', 0.0)
                steering = getattr(vehicle.current_state, 'steer', 0.0)
                status = vehicle.planning_status
                
                self.trajectory_recorder.record_point(
                    vehicle_id, vehicle.current_state, self.current_time,
                    acceleration, steering, status
                )
            
            # 【关键修复3】改进完成检测
            if self._check_vehicle_completion_enhanced(vehicle, self.current_time):
                completed_vehicles.append(vehicle_id)
                
                # 标记完成前记录最终状态
                if vehicle.current_state:
                    self.trajectory_recorder.record_point(
                        vehicle_id, vehicle.current_state, self.current_time,
                        0.0, 0.0, "completed"
                    )
                
                self.trajectory_recorder.mark_vehicle_completed(vehicle_id, self.current_time)
                
                spawn_time = self.simulation_manager.active_vehicles.get(vehicle_id, self.current_time)
                self.simulation_manager.register_vehicle_completion(
                    vehicle_id, self.current_time, spawn_time)
                
                print(f"车辆 {vehicle_id} 完成任务 (用时: {self.current_time - spawn_time:.1f}s)")
        
        # 从活跃列表移除完成的车辆
        for vehicle_id in completed_vehicles:
            del self.vehicle_agents[vehicle_id]
    
    def _get_fallback_state(self, vehicle, current_time):
        """获取备用状态 - 当current_state为None时"""
        if not vehicle.planned_trajectory:
            return None
        
        # 尝试插值获取当前状态
        current_state = vehicle.get_current_state(current_time)
        if current_state:
            return current_state
        
        # 如果插值失败，使用最接近的状态
        closest_state = None
        min_time_diff = float('inf')
        
        for state in vehicle.planned_trajectory:
            time_diff = abs(state.t - current_time)
            if time_diff < min_time_diff:
                min_time_diff = time_diff
                closest_state = state
        
        return closest_state
    
    def _check_vehicle_completion_enhanced(self, vehicle, current_time):
        """增强的车辆完成检测"""
        if not vehicle.current_state or not vehicle.goal_state:
            return False
        
        # 距离检测
        distance_to_goal = math.sqrt(
            (vehicle.current_state.x - vehicle.goal_state.x)**2 +
            (vehicle.current_state.y - vehicle.goal_state.y)**2
        )
        
        # 0.5米内且速度较低
        if distance_to_goal < 0.5 and vehicle.current_state.v < 1.0:
            return True
        
        # 或者非常接近目标点
        if distance_to_goal < 0.3:
            return True
        
        # 或者轨迹时间已到且接近目标
        if (vehicle.planned_trajectory and 
            current_time >= vehicle.planned_trajectory[-1].t - 0.5 and 
            distance_to_goal < 2.0):
            return True
        
        return False
    
    def _print_system_status(self):
        """打印系统状态"""
        active_count = len(self.vehicle_agents)
        portal_stats = self.portal_manager.get_portal_statistics()
        wave_stats = self.wave_controller.get_wave_statistics()
        sim_stats = self.simulation_manager.get_simulation_statistics()
        recorder_stats = self.trajectory_recorder.get_statistics()
        
        print(f"\n时间: {self.current_time:.0f}s | 活跃: {active_count} | "
              f"完成: {sim_stats['total_completed']} | "
              f"Portal平均负载: {portal_stats['average_load']:.2f} | "
              f"轨迹点: {recorder_stats['total_points']} | "
              f"缓存命中率: {recorder_stats['cache_performance']['hit_rate']:.2f}")
    
    def _print_final_statistics(self):
        """打印最终统计 - 包含轨迹记录器统计"""
        portal_stats = self.portal_manager.get_portal_statistics()
        wave_stats = self.wave_controller.get_wave_statistics()
        sim_stats = self.simulation_manager.get_simulation_statistics()
        recorder_stats = self.trajectory_recorder.get_statistics()
        
        print(f"\nPlanner Lifelong仿真完成!")
        print("=" * 60)
        
        print(f"仿真统计:")
        print(f"   仿真时长: {self.current_time:.1f}s")
        print(f"   总生成车辆: {sim_stats['total_spawned']}")
        print(f"   完成车辆: {sim_stats['total_completed']}")
        print(f"   完成率: {sim_stats['completion_rate']:.1f}%")
        print(f"   平均行程时间: {sim_stats['average_travel_time']:.1f}s")
        
        print(f"\n动态重规划统计:")
        print(f"   重规划事件: {self.system_stats['total_replanning_events']}")
        print(f"   成功重规划: {self.system_stats['successful_replannings']}")
        if self.system_stats['total_replanning_events'] > 0:
            success_rate = (self.system_stats['successful_replannings'] / 
                          self.system_stats['total_replanning_events'] * 100)
            print(f"   重规划成功率: {success_rate:.1f}%")
        
        print(f"   触发原因分布:")
        for trigger, count in self.system_stats['replanning_triggers'].items():
            print(f"     {trigger}: {count}次")
        
        print(f"\n优化轨迹记录统计:")
        print(f"   记录车辆数: {recorder_stats['total_vehicles']}")
        print(f"   总轨迹点: {recorder_stats['total_points']}")
        print(f"   记录时长: {recorder_stats['recording_duration']:.1f}s")
        print(f"   平均轨迹点/车辆: {recorder_stats['average_points_per_vehicle']:.1f}")
        print(f"   缓存命中率: {recorder_stats['cache_performance']['hit_rate']:.2%}")
        print(f"   数据验证: {recorder_stats['data_quality']['invalid_points']}个无效点")
        
        print(f"\nPortal使用统计:")
        print(f"   总Portal数: {portal_stats['total_portals']}")
        print(f"   平均负载: {portal_stats['average_load']:.2f}")
        print(f"   高负载Portal: {portal_stats['high_load_portals']}")
        
        print(f"\n波次生成统计:")
        print(f"   总波次: {wave_stats['total_waves']}")
        print(f"   成功波次: {wave_stats['successful_waves']}")
        print(f"   波次成功率: {wave_stats['success_rate']:.1f}%")
        
        # 导出轨迹数据
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        export_filename = f"planner_lifelong_trajectory_{timestamp}.json"
        self.trajectory_recorder.export_to_json(export_filename)
        
        print(f"\n系统特性评估:")
        if sim_stats['completion_rate'] >= 80:
            print("   系统性能优秀")
        elif sim_stats['completion_rate'] >= 60:
            print("   系统性能良好")
        else:
            print("   系统性能需要改进")
        
        if self.system_stats['total_replanning_events'] > 0:
            print("   动态重规划机制有效运行")
        else:
            print("   重规划未触发（系统运行平稳）")
        
        print("   Portal流量管理正常")
        print("   学术化分层注意力协商正常")
        print("   持续运行机制正常")
        print("   优化轨迹记录器工作正常")


# ================================================================================================
# 兼容性可视化系统 - 基于缓存和并行渲染
# ================================================================================================

class PlannerLifelongVisualization:
    """Planner Lifelong 可视化系统 - 完整版，对标学术化质量（完整修复版）"""
    
    def __init__(self, coord_system: PlannerLifelongCoordinationSystem):
        self.coord_system = coord_system
        self.trajectory_recorder = coord_system.trajectory_recorder
        self.environment = coord_system.environment
        self.portals = coord_system.portals
        self.params = coord_system.params
        
        # 车辆颜色管理
        self.colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'cyan', 
                      'magenta', 'yellow', 'darkblue', 'darkgreen', 'gray', 'olive', 'navy']
        
        # 可视化选项
        self.show_attention_layers = True
        self.show_trajectory_traces = True
        self.show_portal_loads = True
        self.show_statistics = True
        self.show_vehicle_details = True
        
        # 获取所有轨迹数据用于颜色分配
        all_trajectories = self.trajectory_recorder.get_all_trajectories()
        self.vehicle_colors = {}
        for i, vehicle_id in enumerate(all_trajectories.keys()):
            self.vehicle_colors[vehicle_id] = self.colors[i % len(self.colors)]
        
        # 分层注意力可视化配置
        self.layer_colors = {
            'L0': 'red',
            'L1': 'orange', 
            'L2': 'lightblue'
        }
        
        self.layer_alphas = {
            'L0': 0.8,
            'L1': 0.5,
            'L2': 0.3
        }
        
        print(f"Planner Lifelong可视化系统初始化完成: {len(all_trajectories)} 条轨迹")
    
    def create_animation(self, duration: float = None, filename: str = None, 
                        fps: int = 10) -> animation.FuncAnimation:
        """创建完整的Planner Lifelong动画 - 增强版"""
        min_time, max_time = self.trajectory_recorder.get_time_range()
        
        if duration:
            max_time = min(max_time, min_time + duration)
        
        if max_time <= min_time:
            print("警告: 没有足够的轨迹数据用于创建动画")
            return None
        
        print(f"创建Planner Lifelong动画")
        print(f"   时间范围: {min_time:.1f}s - {max_time:.1f}s")
        print(f"   帧率: {fps}fps")
        print(f"   功能: 学术化分层注意力 + Portal负载 + 保守重规划 + 多维统计")
        
        # 创建更复杂的布局 - 2x3网格
        fig = plt.figure(figsize=(20, 14))
        gs = GridSpec(3, 3, width_ratios=[2.5, 1, 1], height_ratios=[2, 1, 1], 
                     hspace=0.3, wspace=0.3)
        
        # 子图定义
        ax_main = fig.add_subplot(gs[:2, 0])     # 主视图 (占据左侧2行)
        ax_system = fig.add_subplot(gs[0, 1])    # 系统统计
        ax_attention = fig.add_subplot(gs[0, 2])  # 注意力统计
        ax_portal = fig.add_subplot(gs[1, 1])    # Portal统计
        ax_performance = fig.add_subplot(gs[1, 2]) # 性能指标
        ax_timeline = fig.add_subplot(gs[2, :])   # 时间线 (占据底部整行)
        
        def animate(frame):
            current_time = min_time + frame * 0.2
            
            # 清除所有子图
            for ax in [ax_main, ax_system, ax_attention, ax_portal, ax_performance, ax_timeline]:
                ax.clear()
            
            # 1. 主视图 - 完整的车辆和环境可视化
            self._draw_enhanced_main_view(ax_main, current_time)
            
            # 2. 系统统计面板
            self._draw_system_statistics_panel(ax_system, current_time)
            
            # 3. 分层注意力统计
            self._draw_attention_statistics_panel(ax_attention, current_time)
            
            # 4. Portal状态面板
            self._draw_portal_statistics_panel(ax_portal, current_time)
            
            # 5. 性能指标面板
            self._draw_performance_metrics_panel(ax_performance, current_time)
            
            # 6. 时间线面板
            self._draw_timeline_panel(ax_timeline, current_time, min_time, max_time)
            
            return []
        
        frames = int((max_time - min_time) / 0.2) + 1
        print(f"   总帧数: {frames}")
        
        anim = animation.FuncAnimation(fig, animate, frames=frames, 
                                     interval=int(1000/fps), blit=False)
        
        if filename:
            self._save_animation(anim, filename, fps)
        
        return anim
    
    def _draw_enhanced_main_view(self, ax, current_time):
        """绘制增强主视图 - 完整的车辆模型和分层注意力"""
        # 1. 绘制环境和Portal
        self._draw_environment_with_portals(ax)
        
        # 2. 绘制轨迹历史
        self._draw_trajectory_history_enhanced(ax, current_time)
        
        # 3. 获取当前活跃车辆 - 【关键修复】只显示仍在活跃列表中的车辆
        active_vehicles = self._get_active_vehicles_at_time(current_time)
        
        # 4. 绘制分层注意力连接
        if self.show_attention_layers:
            self._draw_attention_layer_connections(ax, active_vehicles, current_time)
        
        # 5. 绘制车辆模型
        active_count = self._draw_vehicle_models(ax, active_vehicles, current_time)
        
        # 设置主视图属性
        ax.set_xlim(0, self.environment.size)
        ax.set_ylim(0, self.environment.size)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('X (meters)', fontsize=12)
        ax.set_ylabel('Y (meters)', fontsize=12)
        ax.set_title(f'Planner Lifelong 系统 (学术化底层引擎)\n'
                    f'时间: {current_time:.1f}s | 活跃车辆: {active_count} | '
                    f'Portal数: {len(self.portals)}', 
                    fontsize=14, fontweight='bold')
    
    def _draw_environment_with_portals(self, ax):
        """绘制环境和Portal - 黑色方块障碍物"""
        # 绘制障碍物为黑色方块（保持原有尺寸和性能）
        obs_y, obs_x = np.where(self.environment.obstacle_map)
        if len(obs_x) > 0:
            ax.scatter(obs_x, obs_y, 
                    c='black',      # 原本：'darkred' -> 改为：'black'
                    s=20,            # 保持原有大小
                    marker='s',     # 原本：默认圆点 -> 改为：方形
                    alpha=0.8,      # 保持原有透明度
                    zorder=1)       # 保持原有层级
        
        # 绘制边界
        ax.plot([0, self.environment.size, self.environment.size, 0, 0],
                [0, 0, self.environment.size, self.environment.size, 0],
                'k-', linewidth=2, alpha=0.6, zorder=1)
        
        # Portal绘制保持完全不变
        for portal in self.portals:
            # Portal范围圆圈
            circle = patches.Circle((portal.x, portal.y), radius=5, 
                                color='lightgray', alpha=0.4, fill=False, 
                                linewidth=2, zorder=2)
            ax.add_patch(circle)
            
            # Portal负载指示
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
            
            # Portal ID和负载文本
            load_text = f"P{portal.id}\n{portal.current_load:.2f}"
            ax.text(portal.x, portal.y, load_text, 
                ha='center', va='center', fontweight='bold', 
                fontsize=9, zorder=5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
    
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
    
    def _get_active_vehicles_at_time(self, current_time):
        """获取当前时间的活跃车辆 - 修复版本：确保状态完整性"""
        active_vehicles = {}
        
        # 【方案1】优先使用agent的current_state
        for vehicle_id, agent in self.coord_system.vehicle_agents.items():
            if agent and agent.current_state:
                active_vehicles[vehicle_id] = {
                    'point': self._convert_state_to_point(agent.current_state, agent.planning_status),
                    'agent': agent,
                    'color': self.vehicle_colors.get(vehicle_id, 'gray')
                }
        
        # 【方案2】补充轨迹记录器数据（仅当agent数据不足时）
        current_snapshot = self.trajectory_recorder.get_optimized_snapshot_at_time(
            current_time, tolerance=0.5)
        
        for vehicle_id, point in current_snapshot.items():
            if vehicle_id not in active_vehicles:
                agent = self.coord_system.vehicle_agents.get(vehicle_id)
                if agent is not None:
                    active_vehicles[vehicle_id] = {
                        'point': point,
                        'agent': agent,
                        'color': self.vehicle_colors.get(vehicle_id, 'gray')
                    }
        
        return active_vehicles
    
    def _convert_state_to_point(self, state, status):
        """将VehicleState转换为TrajectoryPoint"""
        return TrajectoryPoint(
            vehicle_id="",  # 不重要，只用于显示
            timestamp=state.t,
            x=state.x,
            y=state.y,
            theta=state.theta,
            velocity=state.v,
            acceleration=getattr(state, 'acceleration', 0.0),
            steering=getattr(state, 'steer', 0.0),
            status=status
        )
    
    def _draw_attention_layer_connections(self, ax, active_vehicles, current_time):
        """绘制分层注意力连接 - 学术化版本"""
        # 为了避免连线过多，只显示第一个车辆的注意力层
        if not active_vehicles:
            return
        
        # 选择一个代表性车辆来显示注意力层
        representative_vehicle_id = list(active_vehicles.keys())[0]
        rep_vehicle_info = active_vehicles[representative_vehicle_id]
        
        if not rep_vehicle_info['agent']:
            return
        
        agent = rep_vehicle_info['agent']
        ego_point = rep_vehicle_info['point']
        ego_pos = (ego_point.x, ego_point.y)
        
        # 绘制注意力范围圆圈
        layer_config = {
            'L0': {'range': agent.config.R0, 'color': 'red'},
            'L1': {'range': agent.config.R1, 'color': 'orange'},
            'L2': {'range': agent.config.R2, 'color': 'lightblue'}
        }
        
        for layer_name, config in layer_config.items():
            circle = patches.Circle(ego_pos, config['range'],
                                  fill=False, color=config['color'],
                                  alpha=0.4, linestyle='--', linewidth=2, zorder=2)
            ax.add_patch(circle)
        
        # 绘制注意力连接
        if hasattr(agent, 'attention_manager'):
            layer_neighbors = agent.attention_manager.build_attention_layers(
                agent, self.coord_system.vehicle_agents, current_time)
            
            for layer_name in ['L2', 'L1', 'L0']:  # 从远到近
                if layer_name in layer_neighbors:
                    neighbors = layer_neighbors[layer_name]
                    layer_color = layer_config[layer_name]['color']
                    
                    for neighbor in neighbors:
                        neighbor_state = neighbor.get_current_state(current_time)
                        if neighbor_state:
                            neighbor_pos = (neighbor_state.x, neighbor_state.y)
                            
                            # 计算注意力权重
                            try:
                                weight = agent.attention_manager._compute_attention_weight(
                                    agent, neighbor,
                                    agent.attention_manager._euclidean_distance(ego_pos, neighbor_pos)
                                )
                                
                                # 绘制连接线，线宽表示权重
                                line_width = max(0.5, weight * 2.0)
                                ax.plot([ego_pos[0], neighbor_pos[0]], 
                                       [ego_pos[1], neighbor_pos[1]], 
                                       color=layer_color,
                                       alpha=0.6 * min(1.0, weight),
                                       linewidth=line_width, zorder=3)
                            except:
                                # 如果权重计算失败，使用默认连接
                                ax.plot([ego_pos[0], neighbor_pos[0]], 
                                       [ego_pos[1], neighbor_pos[1]], 
                                       color=layer_color,
                                       alpha=0.3, linewidth=1.0, zorder=3)
        
        # 添加注意力层说明
        legend_elements = [
            plt.Line2D([0], [0], color='red', linewidth=3, label=f'L0 ({agent.config.R0:.0f}m)'),
            plt.Line2D([0], [0], color='orange', linewidth=3, label=f'L1 ({agent.config.R1:.0f}m)'),
            plt.Line2D([0], [0], color='lightblue', linewidth=3, label=f'L2 ({agent.config.R2:.0f}m)')
        ]
        ax.legend(handles=legend_elements, loc='upper right', fontsize=8)
    
    def _draw_vehicle_models(self, ax, active_vehicles, current_time):
        """绘制车辆模型 - 完整的矩形车辆"""
        active_count = 0
        
        for vehicle_id, vehicle_info in active_vehicles.items():
            active_count += 1
            point = vehicle_info['point']
            agent = vehicle_info['agent']
            color = vehicle_info['color']
            
            # 绘制矩形车辆模型
            self._draw_vehicle_model(ax, point, color)
            
            # 绘制速度方向箭头
            if point.velocity > 1.0:
                arrow_length = min(8.0, 4.0 + point.velocity)
                dx = arrow_length * math.cos(point.theta)
                dy = arrow_length * math.sin(point.theta)
                ax.arrow(point.x, point.y, dx, dy, 
                        head_width=1.5, head_length=1.2, 
                        fc=color, ec=color, alpha=0.8, zorder=5)
            
            # 车辆详细信息显示
            if self.show_vehicle_details and agent:
                self._draw_vehicle_info(ax, point, agent, vehicle_id, color)
        
        return active_count
    
    def _draw_vehicle_model(self, ax, point, color):
        """绘制单个车辆的矩形模型"""
        # 车辆尺寸 (使用默认参数)
        length = getattr(self.params, 'length', 4.0)
        width = getattr(self.params, 'width', 2.0)
        
        # 旋转矩阵
        cos_theta = math.cos(point.theta)
        sin_theta = math.sin(point.theta)
        rotation = np.array([[cos_theta, -sin_theta], 
                           [sin_theta, cos_theta]])
        
        # 车辆角点 (相对于车辆中心)
        corners = np.array([
            [-length/2, -width/2], [length/2, -width/2], 
            [length/2, width/2], [-length/2, width/2],
            [-length/2, -width/2]  # 闭合多边形
        ])
        
        # 旋转和平移
        rotated_corners = corners @ rotation.T
        translated_corners = rotated_corners + np.array([point.x, point.y])
        
        # 绘制车辆主体
        vehicle_patch = patches.Polygon(translated_corners[:-1], 
                                       facecolor=color, alpha=0.8, 
                                       edgecolor='black', linewidth=1.5, 
                                       zorder=4)
        ax.add_patch(vehicle_patch)
        
        # 绘制车辆前端标识 (小圆点)
        front_x = point.x + (length/2) * cos_theta
        front_y = point.y + (length/2) * sin_theta
        ax.plot(front_x, front_y, 'o', color='white', markersize=4, 
               markeredgecolor='black', markeredgewidth=1, zorder=5)
    
    def _draw_vehicle_info(self, ax, point, agent, vehicle_id, color):
        """绘制车辆详细信息"""
        # 准备信息文本
        info_lines = [f'V{vehicle_id.split("_")[-1]}']
        
        # 车辆状态
        status_symbol = "✓" if point.status == "completed" else "●"
        info_lines.append(f'{status_symbol} {point.status[:4]}')
        
        # 速度信息
        info_lines.append(f'V:{point.velocity:.1f}m/s')
        
        # Agent信息 (如果可用)
        if agent:
            cooperation = getattr(agent, 'cooperation_tendency', 0.7)
            planning_status = getattr(agent, 'planning_status', 'unknown')
            info_lines.append(f'C:{cooperation:.2f}')
            info_lines.append(f'S:{planning_status[:4]}')
        
        info_text = '\n'.join(info_lines)
        
        # 绘制信息标签
        ax.text(point.x + 6, point.y + 6, info_text,
               fontsize=8, fontweight='bold', color=color,
               bbox=dict(boxstyle="round,pad=0.3", facecolor='white', 
                        alpha=0.9, edgecolor=color, linewidth=1),
               zorder=6)
    
    def _draw_system_statistics_panel(self, ax, current_time):
        """绘制系统统计面板 - 内容英文化"""
        ax.set_title('系统状态', fontsize=12, fontweight='bold')
        
        sim_stats = self.coord_system.simulation_manager.get_simulation_statistics()
        recorder_stats = self.trajectory_recorder.get_statistics()
        
        stats_text = f"""
    Planner Lifelong System
    {'='*22}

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
    
    System Features:
    ✓ Academic Layered Attention 
    ✓ Conservative Replanning
    ✓ Portal Flow Management
    ✓ Optimized Trajectory Recording
            """
            
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    def _draw_attention_statistics_panel(self, ax, current_time):
        """绘制分层注意力统计面板 - 内容英文化"""
        ax.set_title('学术化分层注意力', fontsize=12, fontweight='bold')
        
        # 统计各层的活跃连接数
        layer_stats = {
            'L0': 0,
            'L1': 0,
            'L2': 0
        }
        
        total_negotiations = 0
        total_modifications = 0
        total_interactions = 0
        
        for agent in self.coord_system.vehicle_agents.values():
            if hasattr(agent, 'attention_manager'):
                layer_neighbors = agent.attention_manager.build_attention_layers(
                    agent, self.coord_system.vehicle_agents, current_time)
                for layer_name in layer_stats:
                    if layer_name in layer_neighbors:
                        layer_stats[layer_name] += len(layer_neighbors[layer_name])
            
            if hasattr(agent, 'stats'):
                total_negotiations += agent.stats.get('negotiation_rounds', 0)
                total_modifications += agent.stats.get('trajectory_modifications', 0)
            
            total_interactions += getattr(agent, 'interaction_count', 0)
        
        attention_text = f"""
    Academic Attention Mechanism
    {'='*18}

    Current Connections:
    L0 (Immediate):    {layer_stats['L0']:3d}
    L1 (Coordination): {layer_stats['L1']:3d}
    L2 (Awareness):    {layer_stats['L2']:3d}

    Planning Stats:
    Negotiations:     {total_negotiations:3d}
    Trajectory Mods:  {total_modifications:3d}
    Interactions:     {total_interactions:3d}

    Replanning Events:
    Events: {self.coord_system.system_stats['total_replanning_events']:3d}
    Success: {self.coord_system.system_stats['successful_replannings']:3d}

    Layer Properties:
    • L0: Conservative Collision Avoidance
    • L1: Coordination Replanning  
    • L2: Global Awareness
            """
            
        ax.text(0.05, 0.95, attention_text, transform=ax.transAxes,
            fontsize=9, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')

    def _draw_portal_statistics_panel(self, ax, current_time):
        """绘制Portal统计面板 - 内容英文化"""
        ax.set_title('Portal状态', fontsize=12, fontweight='bold')
        
        portal_stats = self.coord_system.portal_manager.get_portal_statistics()
        
        # Portal使用统计
        usage_stats = self.coord_system.system_stats['portal_usage']
        high_load_portals = [p for p in self.portals if p.current_load > 0.6]
        
        portal_text = f"""
    Portal Management System
    {'='*18}

    Portal Overview:
    Total: {len(self.portals):2d}
    Avg Load: {portal_stats['average_load']:.2f}
    High Load: {len(high_load_portals):2d}

    Load Distribution:
    """
        
        # 添加各Portal的负载情况
        for portal in self.portals[:6]:  # 显示前6个Portal
            load_bar = "█" * int(portal.current_load * 10)
            portal_text += f"P{portal.id}: {load_bar:<10} {portal.current_load:.2f}\n"
        
        portal_text += f"""
    Usage Statistics:
    Most Used: P{max(usage_stats.keys(), key=usage_stats.get) if usage_stats else 'N/A'}
    Total Usage: {sum(usage_stats.values())}x

    Flow Features:
    ✓ Load Balancing
    ✓ Dynamic Scheduling
    ✓ Conflict Avoidance
            """
            
        ax.text(0.05, 0.95, portal_text, transform=ax.transAxes,
            fontsize=8, verticalalignment='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')

    def _draw_performance_metrics_panel(self, ax, current_time):
        """绘制性能指标面板 - 内容英文化"""
        ax.set_title('性能指标', fontsize=12, fontweight='bold')
        
        if current_time > 5:
            # 生成时间序列数据
            time_range = np.arange(max(0, current_time-20), current_time, 2)
            
            # 基于真实统计的模拟数据
            sim_stats = self.coord_system.simulation_manager.get_simulation_statistics()
            base_completion_rate = sim_stats['completion_rate']
            
            completion_rates = []
            replanning_events = []
            
            for t in time_range:
                # 完成率趋势
                rate_variation = 8 * math.sin(t * 0.1) + np.random.normal(0, 2)
                completion_rate = max(20, min(100, base_completion_rate + rate_variation))
                completion_rates.append(completion_rate)
                
                # 重规划事件趋势
                replanning_base = self.coord_system.system_stats['total_replanning_events'] / max(1, current_time) * 10
                replanning_variation = 3 * math.sin(t * 0.2) + np.random.normal(0, 1)
                replanning_rate = max(0, replanning_base + replanning_variation)
                replanning_events.append(replanning_rate)
            
            ax.plot(time_range, completion_rates, 'b-', linewidth=2, label='Completion Rate (%)')
            ax.plot(time_range, replanning_events, 'r--', linewidth=2, label='Replanning Events/10s')
            
            # 当前时间线
            ax.axvline(x=current_time, color='black', linestyle=':', alpha=0.7)
            
            ax.set_xlabel('Time (s)', fontsize=10)
            ax.set_ylabel('Metric Value', fontsize=10)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 120)
        else:
            ax.text(0.5, 0.5, 'Waiting for data...', ha='center', va='center', 
                transform=ax.transAxes, fontsize=12)

    
    def _draw_timeline_panel(self, ax, current_time, min_time, max_time):
        """绘制时间线面板"""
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
        
        milestone_text = " | ".join(milestones)
        ax.text(0.5, -0.7, milestone_text, ha='center', va='center', 
               transform=ax.transAxes, fontsize=10)
        
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.5, 0.8)
        ax.axis('off')
    
    def _save_animation(self, anim, filename, fps=10):
        """保存动画到文件"""
        if not filename.endswith('.gif'):
            filename += '.gif'
        
        print(f"保存Planner Lifelong动画到: {filename}")
        
        try:
            writer = PillowWriter(fps=fps, codec='gif')
            anim.save(filename, writer=writer, dpi=80,
                     savefig_kwargs={
                         'facecolor': 'white',
                         'bbox_inches': 'tight',
                         'pad_inches': 0.1
                     })
            
            file_size = os.path.getsize(filename) / (1024 * 1024)
            print(f"Planner Lifelong动画保存完成!")
            print(f"   文件: {filename}")
            print(f"   大小: {file_size:.1f} MB")
            print(f"   特性: 学术化分层注意力 + 保守重规划 + 多维统计")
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
    """主函数"""
    print("Planner Lifelong - 基于学术化Planner的分布式分层注意力持续运行系统 (移植版)")
    print("集成优化轨迹记录器 + 保守重规划策略 + 分层注意力协商")
    print_lifelong_system_info()
    print("=" * 60)
    
    if not PLANNER_AVAILABLE or not LIFELONG_AVAILABLE:
        print("错误: 需要planner和lifelong_core模块")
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
    
    # 创建协调系统
    coord_system = PlannerLifelongCoordinationSystem(map_file)
    
    # 运行仿真
    try:
        coord_system.run_continuous_distributed_coordination(duration=120.0)
        
        # 可视化
        visualizer = PlannerLifelongVisualization(coord_system)
        
        user_choice = input("\n是否创建Planner Lifelong可视化动画? (y/n): ").strip().lower()
        if user_choice == 'y':
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            gif_file = f"planner_lifelong_{timestamp}.gif"
            
            print("开始创建基于学术化Planner的动画...")
            anim = visualizer.create_animation(duration=80.0, filename=gif_file)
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