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
import random
QP_AVAILABLE = True
try:
    from distri import (
        Environment, VehicleParameters, VehicleState, KinematicModel,
        create_scenarios_from_map_data, interactive_map_selection, create_test_map
    )
    print("✓ Successfully imported distri base components")
    DISTRI_AVAILABLE = True
except ImportError as e:
    print(f"✗ Failed to import distri module: {e}")
    DISTRI_AVAILABLE = False
try:
    import cvxpy as cp
    QP_AVAILABLE = True
    print("✓ CVXPY available for QP trajectory optimization")
except ImportError:
    QP_AVAILABLE = False
    print("⚠ CVXPY not available, using fallback trajectory smoothing")
    cp = None
class BicycleModelQPOptimizer:
    """
    完整版自行车模型QP优化器 - 解决CVXPY兼容性的序列化二次规划实现
    
    核心特性：
    1. 序列化二次规划(SQP)避免双线性约束问题
    2. 完全兼容CVXPY 1.7.2+语法规则
    3. 多重优化策略：分解优化、直接平滑、序列化线性化
    4. 鲁棒的错误处理和fallback机制
    5. 自行车运动学约束的线性化处理
    6. 舒适性约束：急动度、横向加速度、转向速率
    7. 信赖域方法确保收敛稳定性
    8. QP兼容的阻塞区域处理
    
    算法架构：
    - 主要方法：分解优化（几何路径 + 速度剖面）
    - 备用方法：直接平滑QP优化
    - 回退方法：序列化线性化SQP
    - 最终fallback：增强平滑算法
    
    技术细节：
    - 避免所有双线性约束 v*delta, v*cos(theta) 等
    - 使用信赖域控制SQP收敛
    - CVXPY表达式正确构建，避免列表传递错误
    - 自适应求解器参数优化
    """
    
    def __init__(self, params):
        self.params = params
        
        # 优化权重配置
        self.w_smooth = 1.0      # 平滑性权重
        self.w_comfort = 0.5     # 舒适性权重  
        self.w_tracking = 2.0    # 轨迹跟踪权重
        self.w_velocity = 1.5    # 速度跟踪权重
        self.w_control = 0.5     # 控制努力权重
        self.w_progress = 0.1    # 前进激励权重
        
        # 车辆物理参数
        self.wheelbase = getattr(params, 'wheelbase', 2.8)
        
        # 舒适性约束参数
        self.max_lateral_accel = getattr(params, 'max_lateral_accel', 2.0)
        self.max_jerk = getattr(params, 'max_jerk', 2.0)
        self.max_curvature_rate = getattr(params, 'max_curvature_rate', 0.5)
        
        # 数值计算参数
        self.numerical_tolerance = 1e-6
        self.convergence_tolerance = 1e-3
        
        # 序列化二次规划参数
        self.max_sqp_iterations = 5
        self.trust_region_radius = 2.0
        self.trust_region_reduction = 0.5
        self.trust_region_expansion = 1.5
        self.min_trust_region = 0.1
        self.max_trust_region = 10.0
        
        # 约束管理参数
        self.max_constraints = 3000
        self.max_blocked_regions = 5
        
        # 优化策略选择
        self.enable_decomposed_optimization = True
        self.enable_direct_smoothing = True
        self.enable_sqp_fallback = True
        
    def optimize_trajectory(self, reference_path, blocked_regions=None):
        """
        主要轨迹优化方法 - 多重策略确保鲁棒性
        
        优化策略层次：
        1. 分解优化：几何路径 + 速度剖面分离优化
        2. 直接平滑：联合位置速度平滑QP
        3. SQP序列化：处理运动学约束的线性化迭代
        4. 增强fallback：数值稳定的平滑算法
        
        Args:
            reference_path: List[VehicleState] - 参考轨迹点序列
            blocked_regions: List[Dict] - 时空阻塞区域约束
            
        Returns:
            List[VehicleState] - 优化后的轨迹
        """
        if not QP_AVAILABLE or len(reference_path) < 3:
            print("QP optimization unavailable or insufficient waypoints, using fallback")
            return self._enhanced_fallback_smoothing(reference_path)
            
        try:
            n = len(reference_path)
            
            # 预处理：验证参考轨迹合理性
            if not self._validate_reference_path(reference_path):
                print("Reference path validation failed, using fallback")
                return self._enhanced_fallback_smoothing(reference_path)
            
            print(f"Starting multi-strategy QP optimization with {n} waypoints")
            
            # 策略1：分解优化（首选方法）
            if self.enable_decomposed_optimization:
                print("Attempting decomposed optimization (geometry + speed)")
                decomposed_result = self._decomposed_optimization(reference_path, blocked_regions)
                if decomposed_result:
                    print("Decomposed optimization successful")
                    return decomposed_result
                print("Decomposed optimization failed, trying next strategy")
            
            # 策略2：直接平滑优化
            if self.enable_direct_smoothing:
                print("Attempting direct smoothing QP optimization")
                direct_result = self._direct_smoothing_optimization(reference_path, blocked_regions)
                if direct_result:
                    print("Direct smoothing optimization successful")
                    return direct_result
                print("Direct smoothing failed, trying next strategy")
            
            # 策略3：序列化二次规划（处理复杂约束）
            if self.enable_sqp_fallback:
                print("Attempting sequential QP with kinematic constraints")
                sqp_result = self._sequential_qp_optimization(reference_path, blocked_regions)
                if sqp_result:
                    print("Sequential QP optimization successful")
                    return sqp_result
                print("Sequential QP failed, using enhanced fallback")
            
            # 最终回退：增强平滑
            print("All QP strategies failed, using enhanced fallback smoothing")
            return self._enhanced_fallback_smoothing(reference_path)
            
        except Exception as e:
            print(f"QP optimization critical error: {e}")
            return self._enhanced_fallback_smoothing(reference_path)
    
    def _decomposed_optimization(self, reference_path, blocked_regions=None):
        """分解优化：分别优化几何路径和速度剖面"""
        try:
            # 步骤1：几何路径优化
            print("  Step 1: Geometric path optimization")
            geometric_optimized = self._optimize_geometric_path(reference_path)
            
            if not geometric_optimized:
                print("  Geometric optimization failed, using original path")
                geometric_optimized = reference_path
            else:
                print("  Geometric optimization successful")
                
            # 步骤2：速度剖面优化
            print("  Step 2: Speed profile optimization")
            speed_optimized = self._optimize_speed_profile(geometric_optimized, blocked_regions)
            
            if speed_optimized:
                print("  Speed profile optimization successful")
                return speed_optimized
            else:
                print("  Speed profile optimization failed")
                return geometric_optimized if geometric_optimized != reference_path else None
            
        except Exception as e:
            print(f"  Decomposed optimization error: {e}")
            return None
    
    def _optimize_geometric_path(self, reference_path):
        """几何路径优化 - CVXPY兼容版本"""
        try:
            n = len(reference_path)
            print(f"    Optimizing geometric path with {n} points")
            
            # 定义优化变量
            x = cp.Variable(n, name="x_pos")
            y = cp.Variable(n, name="y_pos")
            
            # 参考数据
            ref_x = np.array([s.x for s in reference_path], dtype=np.float64)
            ref_y = np.array([s.y for s in reference_path], dtype=np.float64)
            
            # 构建目标函数 - 避免CVXPY列表错误
            objective_terms = []
            
            # 1. 轨迹跟踪性能
            tracking_x = cp.sum_squares(x - ref_x)
            tracking_y = cp.sum_squares(y - ref_y)
            objective_terms.append(self.w_tracking * (tracking_x + tracking_y))
            
            # 2. 路径平滑性（最小化曲率）
            if n >= 3:
                curvature_x = cp.sum_squares(x[2:] - 2*x[1:-1] + x[:-2])
                curvature_y = cp.sum_squares(y[2:] - 2*y[1:-1] + y[:-2])
                objective_terms.append(self.w_smooth * (curvature_x + curvature_y))
            
            # 3. 路径长度正则化
            if n >= 2:
                length_x = cp.sum_squares(x[1:] - x[:-1])
                length_y = cp.sum_squares(y[1:] - y[:-1])
                objective_terms.append(self.w_smooth * 0.1 * (length_x + length_y))
            
            # 组合目标函数
            objective = sum(objective_terms)
            
            # 构建约束
            constraints = []
            
            # 端点固定约束
            constraints.extend([
                x[0] == ref_x[0],
                y[0] == ref_y[0],
                x[-1] == ref_x[-1],
                y[-1] == ref_y[-1]
            ])
            
            # 几何连续性约束（防止路径跳跃）
            max_segment_length = 8.0
            for i in range(n-1):
                constraints.extend([
                    x[i+1] - x[i] >= -max_segment_length,
                    x[i+1] - x[i] <= max_segment_length,
                    y[i+1] - y[i] >= -max_segment_length,
                    y[i+1] - y[i] <= max_segment_length
                ])
            
            # 路径偏差约束（不能偏离参考路径太远）
            max_deviation = 5.0
            for i in range(n):
                constraints.extend([
                    x[i] >= ref_x[i] - max_deviation,
                    x[i] <= ref_x[i] + max_deviation,
                    y[i] >= ref_y[i] - max_deviation,
                    y[i] <= ref_y[i] + max_deviation
                ])
            
            print(f"    Built geometric optimization problem: {len(constraints)} constraints")
            
            # 求解QP问题
            problem = cp.Problem(cp.Minimize(objective), constraints)
            
            # 自适应求解器设置
            solver_params = self._get_adaptive_solver_params(n, len(constraints))
            result = problem.solve(**solver_params)
            
            if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
                print(f"    Geometric optimization solved: {problem.status}")
                return self._extract_geometric_solution(x, y, reference_path)
            else:
                print(f"    Geometric optimization failed: {problem.status}")
                return None
                
        except Exception as e:
            print(f"    Geometric optimization error: {e}")
            return None
    
    def _optimize_speed_profile(self, path_with_geometry, blocked_regions=None):
        """速度剖面优化 - 沿固定几何路径优化速度和加速度"""
        try:
            n = len(path_with_geometry)
            print(f"    Optimizing speed profile with {n} points")
            
            # 定义优化变量
            v = cp.Variable(n, name="velocity")
            a = cp.Variable(n-1, name="acceleration")
            print(f"    Defined variables: v({n}), a({n-1})")
            
            # 参考数据
            ref_v = np.array([s.v for s in path_with_geometry], dtype=np.float64)
            dt = self.params.dt
            
            # 构建目标函数
            objective_terms = []
            print(f"    Building objective function...")
            
            # 1. 速度跟踪
            velocity_tracking = cp.sum_squares(v - ref_v)
            objective_terms.append(self.w_velocity * velocity_tracking)
            
            # 2. 加速度最小化（舒适性）
            acceleration_comfort = cp.sum_squares(a)
            objective_terms.append(self.w_comfort * acceleration_comfort)
            
            # 3. 急动度最小化（平滑性）
            if n >= 3:
                print(f"    Adding jerk constraints for n={n}")
                # a是(n-1)维，a[1:]是(n-2)维，a[:-1]也是(n-2)维
                jerk = (a[1:] - a[:-1]) / dt
                jerk_comfort = cp.sum_squares(jerk)
                objective_terms.append(self.w_comfort * 0.5 * jerk_comfort)
            
            # 4. 效率激励（在安全范围内鼓励更高速度）
            efficiency_bonus = cp.sum(v)
            objective_terms.append(-self.w_progress * efficiency_bonus)
            
            # 组合目标函数
            objective = sum(objective_terms)
            print(f"    Objective function built successfully")
            
            # 构建约束
            constraints = []
            print(f"    Building constraints...")
            
            # 初始条件约束
            constraints.append(v[0] == path_with_geometry[0].v)
            
            # 运动学约束：速度积分关系
            for i in range(n-1):
                constraints.append(v[i+1] == v[i] + a[i] * dt)
            
            # 物理约束
            constraints.extend([
                v >= self.params.min_speed,
                v <= self.params.max_speed,
                a >= self.params.max_decel,
                a <= self.params.max_accel
            ])
            print(f"    Added basic constraints: {len(constraints)}")
            
            # 舒适性约束
            print(f"    Adding comfort constraints...")
            comfort_constraints = self._build_speed_comfort_constraints(v, a, n, dt)
            constraints.extend(comfort_constraints)
            print(f"    Added comfort constraints: {len(comfort_constraints)}")
            
            # 转弯速度约束（基于路径曲率）
            print(f"    Adding curvature speed constraints...")
            curvature_constraints = self._build_curvature_speed_constraints(v, path_with_geometry, n)
            constraints.extend(curvature_constraints)
            print(f"    Added curvature constraints: {len(curvature_constraints)}")
            
            # 阻塞区域速度约束
            if blocked_regions:
                print(f"    Adding blocked region constraints...")
                blocked_constraints = self._build_blocked_speed_constraints(
                    v, path_with_geometry, blocked_regions, n)
                constraints.extend(blocked_constraints)
                print(f"    Added blocked region constraints: {len(blocked_constraints)}")
            
            print(f"    Built speed optimization problem: {len(constraints)} constraints")
            
            # 求解QP问题
            problem = cp.Problem(cp.Minimize(objective), constraints)
            solver_params = self._get_adaptive_solver_params(n, len(constraints))
            print(f"    Solving QP problem...")
            result = problem.solve(**solver_params)
            
            if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
                print(f"    Speed optimization solved: {problem.status}")
                return self._extract_speed_solution(v, a, path_with_geometry)
            else:
                print(f"    Speed optimization failed: {problem.status}")
                return None
                
        except Exception as e:
            print(f"    Speed optimization error: {e}")
            import traceback
            print(f"    Traceback: {traceback.format_exc()}")
            return None
    
    def _direct_smoothing_optimization(self, reference_path, blocked_regions=None):
        """直接平滑优化 - 联合优化位置和速度"""
        try:
            n = len(reference_path)
            print(f"  Direct smoothing optimization with {n} points")
            
            # 定义优化变量
            x = cp.Variable(n, name="x_smooth")
            y = cp.Variable(n, name="y_smooth")
            v = cp.Variable(n, name="v_smooth")
            
            # 参考数据
            ref_x = np.array([s.x for s in reference_path], dtype=np.float64)
            ref_y = np.array([s.y for s in reference_path], dtype=np.float64)
            ref_v = np.array([s.v for s in reference_path], dtype=np.float64)
            
            # 构建目标函数
            objective_terms = []
            
            # 1. 跟踪性能
            position_tracking = cp.sum_squares(x - ref_x) + cp.sum_squares(y - ref_y)
            velocity_tracking = cp.sum_squares(v - ref_v)
            objective_terms.append(self.w_tracking * position_tracking)
            objective_terms.append(self.w_velocity * velocity_tracking)
            
            # 2. 平滑性
            if n >= 3:
                position_smoothness = (cp.sum_squares(x[2:] - 2*x[1:-1] + x[:-2]) +
                                     cp.sum_squares(y[2:] - 2*y[1:-1] + y[:-2]))
                velocity_smoothness = cp.sum_squares(v[2:] - 2*v[1:-1] + v[:-2])
                objective_terms.append(self.w_smooth * position_smoothness)
                objective_terms.append(self.w_smooth * velocity_smoothness)
            
            # 3. 控制努力最小化
            if n >= 2:
                control_effort = (cp.sum_squares(x[1:] - x[:-1]) +
                                cp.sum_squares(y[1:] - y[:-1]) +
                                cp.sum_squares(v[1:] - v[:-1]))
                objective_terms.append(self.w_control * 0.1 * control_effort)
            
            # 组合目标函数
            objective = sum(objective_terms)
            
            # 构建约束
            constraints = []
            
            # 端点约束
            constraints.extend([
                x[0] == ref_x[0],
                y[0] == ref_y[0],
                v[0] == ref_v[0]
            ])
            
            # 物理约束
            constraints.extend([
                v >= self.params.min_speed,
                v <= self.params.max_speed
            ])
            
            # 位置偏差约束
            max_position_deviation = 4.0
            for i in range(n):
                constraints.extend([
                    x[i] >= ref_x[i] - max_position_deviation,
                    x[i] <= ref_x[i] + max_position_deviation,
                    y[i] >= ref_y[i] - max_position_deviation,
                    y[i] <= ref_y[i] + max_position_deviation
                ])
            
            # 几何连续性约束
            max_step = 6.0
            for i in range(n-1):
                constraints.extend([
                    x[i+1] - x[i] >= -max_step,
                    x[i+1] - x[i] <= max_step,
                    y[i+1] - y[i] >= -max_step,
                    y[i+1] - y[i] <= max_step
                ])
            
            print(f"  Built direct smoothing problem: {len(constraints)} constraints")
            
            # 求解QP问题
            problem = cp.Problem(cp.Minimize(objective), constraints)
            solver_params = self._get_adaptive_solver_params(n, len(constraints))
            result = problem.solve(**solver_params)
            
            if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
                print(f"  Direct smoothing solved: {problem.status}")
                return self._extract_direct_solution(x, y, v, reference_path)
            else:
                print(f"  Direct smoothing failed: {problem.status}")
                return None
                
        except Exception as e:
            print(f"  Direct smoothing error: {e}")
            return None
    
    def _sequential_qp_optimization(self, reference_path, blocked_regions=None):
        """序列化二次规划 - 处理运动学约束的迭代线性化"""
        try:
            n = len(reference_path)
            print(f"  Starting SQP optimization with {n} points")
            
            # 初始化解
            current_solution = self._initialize_sqp_solution(reference_path)
            trust_radius = self.trust_region_radius
            
            for sqp_iter in range(self.max_sqp_iterations):
                print(f"    SQP iteration {sqp_iter + 1}/{self.max_sqp_iterations}")
                
                # 提取线性化数据
                lin_data = self._extract_linearization_data(current_solution)
                
                # 构建并求解线性化QP子问题
                qp_solution = self._solve_sqp_subproblem(
                    reference_path, lin_data, trust_radius, blocked_regions, n)
                
                if qp_solution is None:
                    print(f"      QP subproblem failed")
                    if sqp_iter == 0:
                        return None
                    else:
                        break  # 使用上一次的解
                
                # 计算解的变化
                solution_change = self._calculate_solution_change(current_solution, qp_solution)
                print(f"      Solution change: {solution_change:.6f}")
                
                # 检查收敛
                if solution_change < self.convergence_tolerance:
                    print(f"      SQP converged at iteration {sqp_iter + 1}")
                    current_solution = qp_solution
                    break
                
                # 信赖域更新
                current_solution, trust_radius = self._update_trust_region(
                    current_solution, qp_solution, trust_radius, solution_change)
                
                print(f"      Updated trust radius: {trust_radius:.3f}")
            
            print(f"  SQP optimization completed")
            return self._post_process_sqp_solution(current_solution, reference_path)
            
        except Exception as e:
            print(f"  SQP optimization error: {e}")
            return None
    
    def _solve_sqp_subproblem(self, reference_path, lin_data, trust_radius, 
                             blocked_regions, n):
        """求解SQP线性化子问题"""
        try:
            # 定义优化变量
            x = cp.Variable(n, name="x_sqp")
            y = cp.Variable(n, name="y_sqp")
            theta = cp.Variable(n, name="theta_sqp")
            v = cp.Variable(n, name="v_sqp")
            delta = cp.Variable(n-1, name="delta_sqp")
            a = cp.Variable(n-1, name="a_sqp")
            
            # 构建目标函数
            objective = self._build_sqp_objective(
                x, y, theta, v, delta, a, reference_path, lin_data, n)
            
            # 构建约束
            constraints = self._build_sqp_constraints(
                x, y, theta, v, delta, a, reference_path, lin_data, 
                trust_radius, blocked_regions, n)
            
            if len(constraints) > self.max_constraints:
                print(f"      Too many constraints: {len(constraints)}")
                return None
            
            # 求解QP问题
            problem = cp.Problem(cp.Minimize(objective), constraints)
            solver_params = self._get_adaptive_solver_params(n, len(constraints))
            result = problem.solve(**solver_params)
            
            if problem.status in [cp.OPTIMAL, cp.OPTIMAL_INACCURATE]:
                return self._extract_sqp_solution(x, y, theta, v, delta, a, reference_path)
            else:
                return None
                
        except Exception as e:
            print(f"      SQP subproblem error: {e}")
            return None
    
    def _build_sqp_objective(self, x, y, theta, v, delta, a, reference_path, lin_data, n):
        """构建SQP目标函数"""
        
        # 参考数据
        ref_x = np.array([s.x for s in reference_path], dtype=np.float64)
        ref_y = np.array([s.y for s in reference_path], dtype=np.float64)
        ref_theta = np.array([s.theta for s in reference_path], dtype=np.float64)
        ref_v = np.array([s.v for s in reference_path], dtype=np.float64)
        
        objective_terms = []
        
        # 1. 跟踪性能
        tracking_terms = (
            cp.sum_squares(x - ref_x) +
            cp.sum_squares(y - ref_y) +
            cp.sum_squares(theta - ref_theta) +
            cp.sum_squares(v - ref_v)
        )
        objective_terms.append(self.w_tracking * tracking_terms)
        
        # 2. 控制努力
        control_terms = cp.sum_squares(delta) + cp.sum_squares(a)
        objective_terms.append(self.w_control * control_terms)
        
        # 3. 平滑性
        if n >= 3:
            smoothness_terms = (
                cp.sum_squares(x[2:] - 2*x[1:-1] + x[:-2]) +
                cp.sum_squares(y[2:] - 2*y[1:-1] + y[:-2]) +
                cp.sum_squares(v[2:] - 2*v[1:-1] + v[:-2])
            )
            objective_terms.append(self.w_smooth * smoothness_terms)
        
        if n >= 2:
            control_smoothness = (
                cp.sum_squares(delta[1:] - delta[:-1]) +
                cp.sum_squares(a[1:] - a[:-1])
            )
            objective_terms.append(self.w_comfort * control_smoothness)
        
        # 4. 信赖域项（偏离线性化点的惩罚）
        trust_penalty = 0.1
        deviation_terms = (
            cp.sum_squares(x - lin_data['x']) +
            cp.sum_squares(y - lin_data['y']) +
            cp.sum_squares(theta - lin_data['theta']) +
            cp.sum_squares(v - lin_data['v']) +
            cp.sum_squares(delta - lin_data['delta'][:-1])
        )
        objective_terms.append(trust_penalty * deviation_terms)
        
        return sum(objective_terms)
    
    def _build_sqp_constraints(self, x, y, theta, v, delta, a, reference_path, 
                              lin_data, trust_radius, blocked_regions, n):
        """构建SQP约束"""
        constraints = []
        dt = self.params.dt
        
        # 初始条件
        constraints.extend([
            x[0] == reference_path[0].x,
            y[0] == reference_path[0].y,
            theta[0] == reference_path[0].theta,
            v[0] == reference_path[0].v
        ])
        
        # 线性化运动学约束
        for i in range(n-1):
            # 线性化点数据
            v_lin = lin_data['v'][i]
            delta_lin = lin_data['delta'][i]
            cos_lin = lin_data['cos_theta'][i]
            sin_lin = lin_data['sin_theta'][i]
            
            # 位置更新约束（线性化）
            constraints.append(
                x[i+1] == x[i] + v_lin * cos_lin * dt
            )
            constraints.append(
                y[i+1] == y[i] + v_lin * sin_lin * dt
            )
            
            # 角度更新约束（线性化）
            constraints.append(
                theta[i+1] == theta[i] + v_lin * delta[i] / self.wheelbase * dt
            )
            
            # 速度更新约束（线性）
            constraints.append(
                v[i+1] == v[i] + a[i] * dt
            )
        
        # 物理约束
        constraints.extend([
            v >= self.params.min_speed,
            v <= self.params.max_speed,
            a >= self.params.max_decel,
            a <= self.params.max_accel,
            delta >= -self.params.max_steer,
            delta <= self.params.max_steer
        ])
        
        # 信赖域约束
        constraints.extend(self._build_trust_region_constraints(
            x, y, theta, v, delta, lin_data, trust_radius, n))
        
        # 舒适性约束
        constraints.extend(self._build_sqp_comfort_constraints(v, a, delta, n, dt))
        
        return constraints
    
    def _build_speed_comfort_constraints(self, v, a, n, dt):
        """构建速度优化的舒适性约束"""
        constraints = []
        
        # 急动度约束
        if n >= 3:
            for i in range (n - 2):
                jerk_i = (a[i+1] - a[i]) / dt
                constraints.extend([
                    jerk_i >= -self.max_jerk,
                    jerk_i <= self.max_jerk
                ])
        
        return constraints
    
    def _build_curvature_speed_constraints(self, v, path_geometry, n):
        """基于路径曲率的速度约束"""
        constraints = []
        
        for i in range(1, n-1):
            try:
                # 计算局部曲率近似
                prev_state = path_geometry[i-1]
                curr_state = path_geometry[i]
                next_state = path_geometry[i+1]
                
                # 计算转向角变化
                theta1 = math.atan2(curr_state.y - prev_state.y, 
                                  curr_state.x - prev_state.x)
                theta2 = math.atan2(next_state.y - curr_state.y, 
                                  next_state.x - curr_state.x)
                
                delta_theta = abs(theta2 - theta1)
                if delta_theta > math.pi:
                    delta_theta = 2*math.pi - delta_theta
                
                # 如果转弯角度显著，限制速度
                if delta_theta > 0.1:  # 约6度
                    distance = math.sqrt((next_state.x - prev_state.x)**2 + 
                                       (next_state.y - prev_state.y)**2)
                    if distance > self.numerical_tolerance:
                        # 近似曲率
                        curvature = delta_theta / distance
                        
                        # 横向加速度限制: v^2 * curvature <= max_lateral_accel
                        max_curve_speed = math.sqrt(self.max_lateral_accel / 
                                                  max(curvature, 0.01))
                        max_curve_speed = min(max_curve_speed, self.params.max_speed)
                        
                        constraints.append(v[i] <= max_curve_speed)
                        
            except (ZeroDivisionError, ValueError, AttributeError):
                continue  # 跳过问题点
        
        return constraints
    
    def _build_blocked_speed_constraints(self, v, path_geometry, blocked_regions, n):
        """阻塞区域的速度约束"""
        constraints = []
        
        try:
            for region in blocked_regions[:self.max_blocked_regions]:
                x_range = region.get('x_range', (0, 0))
                y_range = region.get('y_range', (0, 0))
                t_range = region.get('t_range', (0, float('inf')))
                
                if x_range[1] <= x_range[0] or y_range[1] <= y_range[0]:
                    continue
                
                # 检查路径与阻塞区域的交集
                for i in range(n):
                    state = path_geometry[i]
                    
                    # 检查时空交集
                    if (x_range[0] <= state.x <= x_range[1] and
                        y_range[0] <= state.y <= y_range[1] and
                        t_range[0] <= state.t <= t_range[1]):
                        
                        # 在阻塞区域附近降低速度
                        safety_speed = self.params.min_speed * 1.5
                        constraints.append(v[i] <= safety_speed)
                        
        except Exception as e:
            print(f"      Warning: Error building blocked speed constraints: {e}")
        
        return constraints
    
    def _build_trust_region_constraints(self, x, y, theta, v, delta, lin_data, 
                                       trust_radius, n):
        """构建信赖域约束"""
        constraints = []
        
        # 位置信赖域
        for i in range(n):
            constraints.extend([
                x[i] >= lin_data['x'][i] - trust_radius,
                x[i] <= lin_data['x'][i] + trust_radius,
                y[i] >= lin_data['y'][i] - trust_radius,
                y[i] <= lin_data['y'][i] + trust_radius
            ])
        
        # 角度信赖域
        angle_trust = trust_radius * 0.3
        for i in range(n):
            constraints.extend([
                theta[i] >= lin_data['theta'][i] - angle_trust,
                theta[i] <= lin_data['theta'][i] + angle_trust
            ])
        
        # 速度信赖域
        speed_trust = trust_radius * 0.5
        for i in range(n):
            constraints.extend([
                v[i] >= lin_data['v'][i] - speed_trust,
                v[i] <= lin_data['v'][i] + speed_trust
            ])
        
        # 控制输入信赖域 - 使用已知维度(n-1)
        control_trust = trust_radius * 0.2
        for i in range(n - 1):  # delta是(n-1)维的变量
            constraints.extend([
                delta[i] >= lin_data['delta'][i] - control_trust,
                delta[i] <= lin_data['delta'][i] + control_trust
            ])
        
        return constraints
    
    def _build_sqp_comfort_constraints(self, v, a, delta, n, dt):
        """SQP舒适性约束"""
        constraints = []
        
        # 急动度约束
        if n >= 3:
            for i in range(len(a) - 1):
                jerk_i = (a[i+1] - a[i]) / dt
                constraints.extend([
                    jerk_i >= -self.max_jerk,
                    jerk_i <= self.max_jerk
                ])
        
        # 转向角速度约束
        if hasattr(self.params, 'max_steer_rate') and n >= 3:
            for i in range(len(delta) - 1):
                steer_rate_i = (delta[i+1] - delta[i]) / dt
                constraints.extend([
                    steer_rate_i >= -self.params.max_steer_rate,
                    steer_rate_i <= self.params.max_steer_rate
                ])
        
        return constraints
    
    def _get_adaptive_solver_params(self, n_variables, n_constraints):
        """自适应求解器参数"""
        base_params = {
            'solver': cp.OSQP,
            'verbose': False,
            'adaptive_rho': True,
            'polish': True,
            'check_termination': 25
        }
        
        if n_constraints > 1000:
            base_params.update({
                'eps_abs': 1e-3,
                'eps_rel': 1e-3,
                'max_iter': 8000,
                'rho': 0.1,
                'sigma': 1e-6
            })
        else:
            base_params.update({
                'eps_abs': 1e-4,
                'eps_rel': 1e-4,
                'max_iter': 4000,
                'rho': 0.1
            })
        
        return base_params
    
    def _extract_geometric_solution(self, x, y, reference_path):
        """提取几何优化解"""
        if x.value is None or y.value is None:
            return None
        
        n = len(reference_path)
        optimized_path = []
        
        for i in range(n):
            # 重新计算航向角
            if i < n-1:
                dx = float(x.value[i+1]) - float(x.value[i])
                dy = float(y.value[i+1]) - float(y.value[i])
                if abs(dx) + abs(dy) > self.numerical_tolerance:
                    theta = math.atan2(dy, dx)
                else:
                    theta = reference_path[i].theta
            else:
                theta = reference_path[i].theta
            
            state = VehicleState(
                x=float(x.value[i]),
                y=float(y.value[i]),
                theta=theta,
                v=reference_path[i].v,
                t=reference_path[i].t,
                steer=0.0,
                acceleration=0.0
            )
            optimized_path.append(state)
        
        return optimized_path
    
    def _extract_speed_solution(self, v, a, path_geometry):
        """提取速度优化解"""
        if v.value is None or a.value is None:
            return None
        
        n = len(path_geometry)
        optimized_path = []
        
        for i in range(n):
            accel = float(a.value[i]) if i < n-1 else 0.0
            
            state = VehicleState(
                x=path_geometry[i].x,
                y=path_geometry[i].y,
                theta=path_geometry[i].theta,
                v=float(v.value[i]),
                t=path_geometry[i].t,
                steer=0.0,
                acceleration=accel
            )
            optimized_path.append(state)
        
        return optimized_path
    
    def _extract_direct_solution(self, x, y, v, reference_path):
        """提取直接平滑解"""
        if x.value is None or y.value is None or v.value is None:
            return None
        
        n = len(reference_path)
        optimized_path = []
        
        for i in range(n):
            # 重新计算航向角
            if i < n-1:
                dx = float(x.value[i+1]) - float(x.value[i])
                dy = float(y.value[i+1]) - float(y.value[i])
                theta = math.atan2(dy, dx) if abs(dx) + abs(dy) > self.numerical_tolerance else reference_path[i].theta
            else:
                theta = reference_path[i].theta
            
            state = VehicleState(
                x=float(x.value[i]),
                y=float(y.value[i]),
                theta=theta,
                v=float(v.value[i]),
                t=reference_path[i].t,
                steer=0.0,
                acceleration=0.0
            )
            optimized_path.append(state)
        
        return optimized_path
    
    def _extract_sqp_solution(self, x, y, theta, v, delta, a, reference_path):
        """提取SQP解"""
        if any(var.value is None for var in [x, y, theta, v, delta, a]):
            return None
        
        n = len(reference_path)
        solution = []
        
        for i in range(n):
            steer = float(delta.value[i]) if i < n-1 else 0.0
            accel = float(a.value[i]) if i < n-1 else 0.0
            
            state = VehicleState(
                x=float(x.value[i]),
                y=float(y.value[i]),
                theta=float(theta.value[i]),
                v=float(v.value[i]),
                t=reference_path[i].t,
                steer=steer,
                acceleration=accel
            )
            solution.append(state)
        
        return solution
    
    def _initialize_sqp_solution(self, reference_path):
        """初始化SQP解"""
        initial_solution = []
        
        for i, ref_state in enumerate(reference_path):
            # 确保物理可行性
            feasible_v = max(self.params.min_speed, 
                           min(self.params.max_speed, ref_state.v))
            
            # 估计转向角
            if i < len(reference_path) - 1:
                dx = reference_path[i+1].x - ref_state.x
                dy = reference_path[i+1].y - ref_state.y
                dt = reference_path[i+1].t - ref_state.t
                
                if dt > self.numerical_tolerance and feasible_v > self.numerical_tolerance:
                    target_theta = math.atan2(dy, dx)
                    theta_change = target_theta - ref_state.theta
                    
                    # 角度包装
                    while theta_change > math.pi:
                        theta_change -= 2*math.pi
                    while theta_change < -math.pi:
                        theta_change += 2*math.pi
                    
                    curvature = theta_change / (feasible_v * dt)
                    steer = math.atan(curvature * self.wheelbase)
                    steer = max(-self.params.max_steer, 
                              min(self.params.max_steer, steer))
                else:
                    steer = 0.0
            else:
                steer = 0.0
            
            state = VehicleState(
                x=ref_state.x, y=ref_state.y, theta=ref_state.theta,
                v=feasible_v, t=ref_state.t, steer=steer, acceleration=0.0
            )
            initial_solution.append(state)
        
        return initial_solution
    
    def _extract_linearization_data(self, solution):
        """提取线性化数据"""
        n = len(solution)
        
        return {
            'x': np.array([s.x for s in solution]),
            'y': np.array([s.y for s in solution]),
            'theta': np.array([s.theta for s in solution]),
            'v': np.array([s.v for s in solution]),
            'delta': np.array([s.steer for s in solution] + [0.0]),
            'cos_theta': np.array([math.cos(s.theta) for s in solution]),
            'sin_theta': np.array([math.sin(s.theta) for s in solution])
        }
    
    def _calculate_solution_change(self, old_solution, new_solution):
        """计算解变化量"""
        if not old_solution or not new_solution or len(old_solution) != len(new_solution):
            return float('inf')
        
        total_change = 0.0
        for i in range(len(old_solution)):
            old_s, new_s = old_solution[i], new_solution[i]
            
            pos_change = math.sqrt((new_s.x - old_s.x)**2 + (new_s.y - old_s.y)**2)
            theta_change = abs(new_s.theta - old_s.theta)
            v_change = abs(new_s.v - old_s.v)
            
            total_change += pos_change + theta_change + v_change
        
        return total_change / len(old_solution)
    
    def _update_trust_region(self, old_solution, new_solution, trust_radius, solution_change):
        """更新信赖域"""
        # 线性插值更新
        step_size = min(1.0, trust_radius / max(solution_change, 0.1))
        
        updated_solution = []
        for i in range(len(old_solution)):
            old_s, new_s = old_solution[i], new_solution[i]
            
            updated_state = VehicleState(
                x=old_s.x + step_size * (new_s.x - old_s.x),
                y=old_s.y + step_size * (new_s.y - old_s.y),
                theta=old_s.theta + step_size * (new_s.theta - old_s.theta),
                v=old_s.v + step_size * (new_s.v - old_s.v),
                t=old_s.t,
                steer=old_s.steer + step_size * (new_s.steer - old_s.steer),
                acceleration=old_s.acceleration + step_size * (new_s.acceleration - old_s.acceleration)
            )
            updated_solution.append(updated_state)
        
        # 调整信赖域半径
        if solution_change < self.convergence_tolerance * 2:
            new_trust_radius = min(self.max_trust_region, 
                                 trust_radius * self.trust_region_expansion)
        elif solution_change > trust_radius:
            new_trust_radius = max(self.min_trust_region, 
                                 trust_radius * self.trust_region_reduction)
        else:
            new_trust_radius = trust_radius
        
        return updated_solution, new_trust_radius
    
    def _post_process_sqp_solution(self, solution, reference_path):
        """后处理SQP解"""
        if not solution:
            return None
        
        processed_solution = []
        
        for i, state in enumerate(solution):
            # 物理约束检查
            processed_v = max(self.params.min_speed, 
                            min(self.params.max_speed, state.v))
            processed_steer = max(-self.params.max_steer,
                                min(self.params.max_steer, state.steer))
            
            # 时间单调性
            if i > 0 and state.t <= processed_solution[-1].t:
                processed_t = processed_solution[-1].t + self.params.dt
            else:
                processed_t = state.t
            
            processed_state = VehicleState(
                x=state.x, y=state.y, theta=state.theta, v=processed_v, 
                t=processed_t, steer=processed_steer, acceleration=state.acceleration
            )
            processed_solution.append(processed_state)
        
        return processed_solution
    
    def _validate_reference_path(self, reference_path):
        """验证参考路径"""
        if len(reference_path) < 2:
            return False
        
        for i, state in enumerate(reference_path):
            if not all(math.isfinite(x) for x in [state.x, state.y, state.theta, state.v, state.t]):
                return False
            
            if not (0 <= state.v <= self.params.max_speed * 1.2):
                return False
        
        for i in range(1, len(reference_path)):
            if reference_path[i].t <= reference_path[i-1].t:
                return False
        
        return True
    
    def _enhanced_fallback_smoothing(self, path):
        """增强回退平滑算法"""
        if len(path) < 3:
            return path
        
        print("Using enhanced bicycle-aware fallback smoothing")
        
        smoothed = [path[0]]
        
        for i in range(1, len(path) - 1):
            prev_state = path[i-1]
            curr_state = path[i]
            next_state = path[i+1]
            
            # 自适应权重平滑
            w_prev, w_curr, w_next = 0.25, 0.5, 0.25
            
            smooth_x = w_prev*prev_state.x + w_curr*curr_state.x + w_next*next_state.x
            smooth_y = w_prev*prev_state.y + w_curr*curr_state.y + w_next*next_state.y
            smooth_v = w_prev*prev_state.v + w_curr*curr_state.v + w_next*next_state.v
            
            # 重新计算航向角
            dx = smooth_x - smoothed[-1].x
            dy = smooth_y - smoothed[-1].y
            smooth_theta = math.atan2(dy, dx) if abs(dx) + abs(dy) > self.numerical_tolerance else curr_state.theta
            
            # 物理约束应用
            smooth_v = max(self.params.min_speed, min(self.params.max_speed, smooth_v))
            
            # 运动学一致性检查
            dt = curr_state.t - prev_state.t
            if dt > self.numerical_tolerance and i > 0:
                delta_theta = smooth_theta - smoothed[-1].theta
                
                # 角度包装
                while delta_theta > math.pi:
                    delta_theta -= 2*math.pi
                while delta_theta < -math.pi:
                    delta_theta += 2*math.pi
                
                # 转向角可行性检查
                if abs(smooth_v) > self.numerical_tolerance:
                    required_curvature = delta_theta / (smooth_v * dt)
                    required_steer = math.atan(required_curvature * self.wheelbase)
                    
                    if abs(required_steer) > self.params.max_steer:
                        limited_steer = math.copysign(self.params.max_steer, required_steer)
                        limited_curvature = math.tan(limited_steer) / self.wheelbase
                        smooth_theta = smoothed[-1].theta + limited_curvature * smooth_v * dt
            
            smooth_state = VehicleState(
                smooth_x, smooth_y, smooth_theta, smooth_v, curr_state.t,
                getattr(curr_state, 'steer', 0.0),
                getattr(curr_state, 'acceleration', 0.0)
            )
            smoothed.append(smooth_state)
        
        smoothed.append(path[-1])
        return smoothed

class TrajectoryPredictor:
    """
    轻量级短期轨迹预测器
    
    核心功能：
    1. 基于物理模型的轨迹外推 (CV/CA模型)
    2. 基于已知规划路径的精准预测
    3. 预测缓存机制提升性能
    4. 多种预测策略的智能选择
    """
    
    def __init__(self, horizon: float = 3.0, dt: float = 0.2, wheelbase: float = 2.8):
        """
        初始化轨迹预测器
        
        Args:
            horizon: 预测时间范围(秒)，建议2-5秒
            dt: 预测轨迹的时间步长(秒)
            wheelbase: 车辆轴距，用于运动学模型
        """
        self.horizon = horizon
        self.dt = dt
        self.num_steps = int(horizon / dt)
        
        # 运动学模型用于物理预测
        self.kinematic_model = KinematicModel(wheelbase)
        
        # 预测缓存机制
        self.prediction_cache: Dict[str, Tuple[float, List[VehicleState]]] = {}
        self.cache_validity_time = 0.3  # 缓存有效期(秒)
        self.max_cache_size = 100  # 最大缓存条目数
        
        # 预测策略配置
        self.strategy_config = {
            'prefer_planned_trajectory': True,
            'fallback_to_physics': True,
            'use_motion_continuity': True,
            'consider_acceleration_decay': True
        }
        
        # 性能统计
        self.stats = {
            'total_predictions': 0,
            'cache_hits': 0,
            'planned_path_predictions': 0,
            'physics_model_predictions': 0,
            'prediction_times': []
        }
    
    def predict_trajectory(self, vehicle_agent, current_time: float, 
                          strategy: str = 'adaptive') -> List[VehicleState]:
        """
        主要预测接口 - 根据可用信息选择最佳预测策略
        
        Args:
            vehicle_agent: 目标车辆智能体
            current_time: 当前仿真时间
            strategy: 预测策略 ('adaptive', 'planned_only', 'physics_only')
        
        Returns:
            预测的未来轨迹状态列表
        """
        prediction_start_time = time.time()
        
        # 更新统计
        self.stats['total_predictions'] += 1
        
        # 检查缓存
        cache_key = f"{vehicle_agent.id}_{current_time:.1f}"
        if cache_key in self.prediction_cache:
            cached_time, cached_trajectory = self.prediction_cache[cache_key]
            if current_time - cached_time < self.cache_validity_time:
                self.stats['cache_hits'] += 1
                return cached_trajectory
        
        # 根据策略选择预测方法
        predicted_trajectory = []
        
        if strategy == 'adaptive':
            # 自适应策略：优先使用规划路径，回退到物理模型
            predicted_trajectory = self._adaptive_prediction(vehicle_agent, current_time)
        elif strategy == 'planned_only':
            # 仅使用规划路径预测
            predicted_trajectory = self._predict_from_planned_path(vehicle_agent, current_time)
        elif strategy == 'physics_only':
            # 仅使用物理模型预测
            predicted_trajectory = self._predict_with_physics_model(vehicle_agent.current_state, current_time)
        else:
            # 默认使用自适应策略
            predicted_trajectory = self._adaptive_prediction(vehicle_agent, current_time)
        
        # 后处理：平滑和验证
        if predicted_trajectory:
            predicted_trajectory = self._post_process_trajectory(predicted_trajectory)
        
        # 缓存结果
        self._update_cache(cache_key, current_time, predicted_trajectory)
        
        # 更新性能统计
        prediction_time = time.time() - prediction_start_time
        self.stats['prediction_times'].append(prediction_time)
        
        return predicted_trajectory
    
    def _adaptive_prediction(self, vehicle_agent, current_time: float) -> List[VehicleState]:
        """
        自适应预测策略 - 智能选择最佳方法
        """
        # 方法1：基于规划路径的精准预测
        planned_prediction = self._predict_from_planned_path(vehicle_agent, current_time)
        
        if planned_prediction and len(planned_prediction) >= self.num_steps // 2:
            # 规划路径足够长，使用精准预测
            self.stats['planned_path_predictions'] += 1
            return planned_prediction
        
        # 方法2：部分规划路径 + 物理模型补充
        if planned_prediction and len(planned_prediction) > 0:
            last_planned_state = planned_prediction[-1]
            remaining_time = self.horizon - (last_planned_state.t - current_time)
            
            if remaining_time > 0:
                # 用物理模型延续预测
                physics_extension = self._predict_with_physics_model(
                    last_planned_state, last_planned_state.t, remaining_time)
                
                combined_prediction = planned_prediction + physics_extension[1:]  # 避免重复第一个点
                self.stats['planned_path_predictions'] += 1
                return combined_prediction
        
        # 方法3：纯物理模型预测（回退方案）
        physics_prediction = self._predict_with_physics_model(vehicle_agent.current_state, current_time)
        self.stats['physics_model_predictions'] += 1
        return physics_prediction
    
    def _predict_from_planned_path(self, vehicle_agent, current_time: float) -> List[VehicleState]:
        """
        基于已知规划路径的精准预测 - 最准确的预测方式
        """
        if not vehicle_agent or not hasattr(vehicle_agent, 'trajectory') or not vehicle_agent.trajectory:
            return []
        
        planned_trajectory = vehicle_agent.trajectory
        
        # 找到当前时间在规划轨迹中的位置
        start_index = -1
        for i, state in enumerate(planned_trajectory):
            if state.t >= current_time:
                start_index = i
                break
        
        if start_index == -1:
            # 当前时间超出了规划轨迹的范围
            return []
        
        # 提取未来时间窗口内的轨迹片段
        future_trajectory = []
        end_time = current_time + self.horizon
        
        for state in planned_trajectory[start_index:]:
            if state.t <= end_time:
                future_trajectory.append(state.copy())
            else:
                break
        
        return future_trajectory
    
    def _predict_with_physics_model(self, start_state: VehicleState, current_time: float, 
                                   custom_horizon: float = None) -> List[VehicleState]:
        """
        基于物理模型的轨迹外推
        
        Args:
            start_state: 起始状态
            current_time: 当前时间
            custom_horizon: 自定义预测时间范围
        """
        if not start_state:
            return []
        
        horizon = custom_horizon if custom_horizon is not None else self.horizon
        num_steps = int(horizon / self.dt)
        
        trajectory = []
        current_state = start_state.copy()
        current_state.t = current_time  # 确保时间同步
        
        # 选择物理模型类型
        model_type = self._select_physics_model(start_state)
        
        for step in range(num_steps):
            next_time = current_time + (step + 1) * self.dt
            
            # 根据模型类型决定控制输入
            if model_type == 'CV':  # 恒速模型
                acceleration = 0.0
                steer_angle = 0.0
                
            elif model_type == 'CA':  # 恒加速模型
                acceleration = getattr(start_state, 'acceleration', 0.0)
                steer_angle = getattr(start_state, 'steer', 0.0)
                
                # 加速度衰减（更realistic）
                if self.strategy_config['consider_acceleration_decay']:
                    decay_factor = max(0.1, 1.0 - step * 0.1)  # 逐步衰减
                    acceleration *= decay_factor
                    
            elif model_type == 'CTRV':  # 恒转向率和速度模型
                acceleration = 0.0
                steer_angle = getattr(start_state, 'steer', 0.0)
                # 转向角也可以考虑衰减
                if step > 5:  # 5步后开始衰减转向
                    steer_angle *= max(0.5, 1.0 - (step - 5) * 0.1)
            else:
                # 默认恒速模型
                acceleration = 0.0
                steer_angle = 0.0
            
            # 应用运动学模型更新状态
            next_state = self.kinematic_model.update_state(
                current_state, acceleration, steer_angle, self.dt)
            next_state.t = next_time
            
            trajectory.append(next_state)
            current_state = next_state
        
        return trajectory
    
    def _select_physics_model(self, start_state: VehicleState) -> str:
        """
        根据车辆状态智能选择物理模型
        """
        if not hasattr(start_state, 'acceleration') or not hasattr(start_state, 'steer'):
            return 'CV'  # 缺少控制信息，使用恒速模型
        
        acceleration = getattr(start_state, 'acceleration', 0.0)
        steer_angle = getattr(start_state, 'steer', 0.0)
        
        if abs(acceleration) > 0.5:
            return 'CA'  # 有显著加速度，使用恒加速模型
        elif abs(steer_angle) > 0.1:
            return 'CTRV'  # 有转向，使用恒转向率模型
        else:
            return 'CV'  # 默认恒速模型
    
    def _post_process_trajectory(self, trajectory: List[VehicleState]) -> List[VehicleState]:
        """
        轨迹后处理：平滑、约束检查、一致性验证
        """
        if len(trajectory) < 3:
            return trajectory
        
        processed_trajectory = []
        
        for i, state in enumerate(trajectory):
            processed_state = state.copy()
            
            # 速度约束
            processed_state.v = max(0.1, min(15.0, processed_state.v))  # 合理的速度范围
            
            # 平滑处理（简单的移动平均）
            if i > 0 and i < len(trajectory) - 1 and self.strategy_config['use_motion_continuity']:
                prev_state = trajectory[i-1]
                next_state = trajectory[i+1]
                
                # 位置平滑
                smooth_factor = 0.2
                processed_state.x = (1-smooth_factor) * state.x + smooth_factor * 0.5 * (prev_state.x + next_state.x)
                processed_state.y = (1-smooth_factor) * state.y + smooth_factor * 0.5 * (prev_state.y + next_state.y)
                
                # 速度平滑
                processed_state.v = (1-smooth_factor) * state.v + smooth_factor * 0.5 * (prev_state.v + next_state.v)
            
            processed_trajectory.append(processed_state)
        
        return processed_trajectory
    
    def _update_cache(self, cache_key: str, current_time: float, trajectory: List[VehicleState]):
        """
        更新预测缓存
        """
        # 缓存大小管理
        if len(self.prediction_cache) >= self.max_cache_size:
            # 删除最旧的缓存条目
            oldest_key = min(self.prediction_cache.keys(), 
                           key=lambda k: self.prediction_cache[k][0])
            del self.prediction_cache[oldest_key]
        
        self.prediction_cache[cache_key] = (current_time, trajectory)
    
    def predict_multiple_vehicles(self, vehicle_agents: Dict, current_time: float) -> Dict[str, List[VehicleState]]:
        """
        批量预测多个车辆的轨迹
        """
        predictions = {}
        
        for vehicle_id, agent in vehicle_agents.items():
            if agent and agent.current_state:
                predictions[vehicle_id] = self.predict_trajectory(agent, current_time)
        
        return predictions
    
    def get_prediction_quality_score(self, vehicle_agent, predicted_trajectory: List[VehicleState]) -> float:
        """
        评估预测质量得分 (0-1)
        """
        if not predicted_trajectory:
            return 0.0
        
        quality_factors = []
        
        # 因子1：预测长度完整性
        expected_length = self.num_steps
        actual_length = len(predicted_trajectory)
        length_factor = min(1.0, actual_length / expected_length)
        quality_factors.append(length_factor)
        
        # 因子2：基于规划路径的预测更可信
        if hasattr(vehicle_agent, 'trajectory') and vehicle_agent.trajectory:
            quality_factors.append(0.9)  # 高可信度
        else:
            quality_factors.append(0.6)  # 中等可信度
        
        # 因子3：轨迹平滑度
        if len(predicted_trajectory) >= 3:
            smoothness_score = self._calculate_trajectory_smoothness(predicted_trajectory)
            quality_factors.append(smoothness_score)
        
        return np.mean(quality_factors)
    
    def _calculate_trajectory_smoothness(self, trajectory: List[VehicleState]) -> float:
        """
        计算轨迹平滑度得分
        """
        if len(trajectory) < 3:
            return 1.0
        
        curvature_changes = []
        
        for i in range(1, len(trajectory) - 1):
            prev_state = trajectory[i-1]
            curr_state = trajectory[i]
            next_state = trajectory[i+1]
            
            # 计算曲率变化
            angle1 = math.atan2(curr_state.y - prev_state.y, curr_state.x - prev_state.x)
            angle2 = math.atan2(next_state.y - curr_state.y, next_state.x - curr_state.x)
            
            angle_change = abs(angle2 - angle1)
            if angle_change > math.pi:
                angle_change = 2 * math.pi - angle_change
            
            curvature_changes.append(angle_change)
        
        # 平滑度得分：曲率变化越小，得分越高
        if curvature_changes:
            avg_curvature_change = np.mean(curvature_changes)
            smoothness_score = max(0.0, 1.0 - avg_curvature_change / math.pi)
            return smoothness_score
        
        return 1.0
    
    def clear_cache(self):
        """清空预测缓存"""
        self.prediction_cache.clear()
    
    def get_performance_stats(self) -> Dict:
        """
        获取预测器性能统计
        """
        stats = self.stats.copy()
        
        if self.stats['prediction_times']:
            stats['avg_prediction_time'] = np.mean(self.stats['prediction_times'])
            stats['max_prediction_time'] = max(self.stats['prediction_times'])
        else:
            stats['avg_prediction_time'] = 0.0
            stats['max_prediction_time'] = 0.0
        
        if self.stats['total_predictions'] > 0:
            stats['cache_hit_rate'] = self.stats['cache_hits'] / self.stats['total_predictions']
            stats['planned_prediction_rate'] = self.stats['planned_path_predictions'] / self.stats['total_predictions']
        else:
            stats['cache_hit_rate'] = 0.0
            stats['planned_prediction_rate'] = 0.0
        
        return stats
    
    def __repr__(self):
        return f"TrajectoryPredictor(horizon={self.horizon}s, dt={self.dt}s, cache_size={len(self.prediction_cache)})"