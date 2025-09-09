#!/usr/bin/env python3
"""
🔄 Priority Planning Module: Structural Coordination + Priority-based Planning
优先级规划模块 - 可导入到ECBS主程序中进行对比实验

Key Features:
- ✅ 非学习GNN风格结构化协调器
- ✅ Priority模式规划：使用全局预订表的顺序规划
- ✅ 智能规划顺序建议
- ✅ 完整的对比实验支持
"""

import math
import time
from typing import Dict, List, Optional, Any
from enum import Enum

# 从主模块导入必要的数据结构
try:
    from PureECBS import (
        Agent, VehicleState, EfficientSIPPSpaceTimeMap, 
        VHybridSIPPPlanner, PlanningMode
    )
except ImportError:
    # 如果直接运行此模块，提供基本的类型定义
    print("⚠️ 无法从ecbs_main导入，请确保ecbs_main.py在当前目录")
    raise

# ================================ 非学习GNN结构化协调器 ================================

class StructuralCoordinator:
    """
    非学习GNN风格的结构化协调器
    """
    
    def __init__(self, interaction_radius: float = 20.0):
        self.interaction_radius = interaction_radius
        
    def suggest_planning_order(self, agents: List[Agent]) -> List[int]:
        """
        ✅ 修复：返回正确的agent_id序列
        """
        
        # 构建交互图
        interaction_graph = self._build_interaction_graph(agents)
        
        # 计算结构化特征
        node_scores = self._compute_node_importance(interaction_graph, agents)
        
        # 根据重要性排序，返回agent_id而非索引
        agent_score_pairs = [(agents[i].id, node_scores[i]) for i in range(len(agents))]
        sorted_agents = sorted(agent_score_pairs, key=lambda x: x[1], reverse=True)
        
        return [agent_id for agent_id, _ in sorted_agents]
    
    def _build_interaction_graph(self, agents: List[Agent]) -> Dict[int, Dict[int, float]]:
        """构建智能体交互图"""
        n_agents = len(agents)
        graph = {i: {} for i in range(n_agents)}
        
        for i in range(n_agents):
            for j in range(i + 1, n_agents):
                # 计算交互强度
                interaction_strength = self._compute_interaction_strength(agents[i], agents[j])
                
                if interaction_strength > 0.1:  # 交互阈值
                    graph[i][j] = interaction_strength
                    graph[j][i] = interaction_strength
        
        return graph
    
    def _compute_interaction_strength(self, agent1: Agent, agent2: Agent) -> float:
        """计算两个智能体间的交互强度"""
        
        # 起点距离
        start_dist = math.sqrt(
            (agent1.start.x - agent2.start.x)**2 + 
            (agent1.start.y - agent2.start.y)**2
        )
        
        # 目标距离  
        goal_dist = math.sqrt(
            (agent1.goal.x - agent2.goal.x)**2 + 
            (agent1.goal.y - agent2.goal.y)**2
        )
        
        # 路径交叉分析
        path_crossing = self._analyze_path_crossing(agent1, agent2)
        
        # 距离因子
        max_dist = max(start_dist, goal_dist)
        if max_dist > self.interaction_radius:
            return 0.0
        
        distance_factor = 1.0 - (max_dist / self.interaction_radius)
        
        # 综合交互强度
        interaction_strength = (
            distance_factor * 0.4 +
            path_crossing * 0.6
        )
        
        return min(1.0, interaction_strength)
    
    def _analyze_path_crossing(self, agent1: Agent, agent2: Agent) -> float:
        """分析路径交叉概率"""
        
        # 简化的直线路径交叉检查
        def line_intersection(p1, p2, p3, p4):
            """检查两条线段是否相交"""
            x1, y1 = p1.x, p1.y
            x2, y2 = p2.x, p2.y
            x3, y3 = p3.x, p3.y
            x4, y4 = p4.x, p4.y
            
            denom = (x1-x2)*(y3-y4) - (y1-y2)*(x3-x4)
            if abs(denom) < 1e-10:
                return False, None
            
            t = ((x1-x3)*(y3-y4) - (y1-y3)*(x3-x4)) / denom
            u = -((x1-x2)*(y1-y3) - (y1-y2)*(x1-x3)) / denom
            
            if 0 <= t <= 1 and 0 <= u <= 1:
                intersect_x = x1 + t * (x2 - x1)
                intersect_y = y1 + t * (y2 - y1)
                return True, (intersect_x, intersect_y)
            
            return False, None
        
        intersects, intersection = line_intersection(
            agent1.start, agent1.goal,
            agent2.start, agent2.goal
        )
        
        if intersects:
            return 1.0  # 路径相交
        else:
            # 计算最近距离
            min_dist = self._min_distance_between_paths(agent1, agent2)
            if min_dist < 5.0:  # 阈值
                return 1.0 - (min_dist / 5.0)
            else:
                return 0.0
    
    def _min_distance_between_paths(self, agent1: Agent, agent2: Agent) -> float:
        """计算两条路径的最小距离"""
        # 简化实现：采样点距离
        n_samples = 10
        min_dist = float('inf')
        
        for i in range(n_samples + 1):
            t = i / n_samples
            
            # agent1上的点
            p1_x = agent1.start.x + t * (agent1.goal.x - agent1.start.x)
            p1_y = agent1.start.y + t * (agent1.goal.y - agent1.start.y)
            
            for j in range(n_samples + 1):
                s = j / n_samples
                
                # agent2上的点
                p2_x = agent2.start.x + s * (agent2.goal.x - agent2.start.x)
                p2_y = agent2.start.y + s * (agent2.goal.y - agent2.start.y)
                
                dist = math.sqrt((p1_x - p2_x)**2 + (p1_y - p2_y)**2)
                min_dist = min(min_dist, dist)
        
        return min_dist
    
    def _compute_node_importance(self, graph: Dict[int, Dict[int, float]], 
                                agents: List[Agent]) -> List[float]:
        """计算节点重要性评分"""
        n_agents = len(agents)
        scores = [0.0] * n_agents
        
        for i in range(n_agents):
            # 度中心性
            degree = len(graph[i])
            degree_centrality = degree / max(1, n_agents - 1)
            
            # 加权度中心性
            weighted_degree = sum(graph[i].values())
            
            # 路径长度 (更长的路径优先规划)
            path_length = math.sqrt(
                (agents[i].goal.x - agents[i].start.x)**2 + 
                (agents[i].goal.y - agents[i].start.y)**2
            )
            
            # 综合评分
            scores[i] = (
                degree_centrality * 0.4 +
                weighted_degree * 0.4 +
                path_length * 0.01 * 0.2  # 归一化路径长度
            )
        
        return scores

# ================================ Priority模式规划引擎 ================================

class PriorityPlanningEngine:
    """
    Priority模式规划引擎：使用全局预订表的顺序规划
    """
    
    def __init__(self, space_time_map: EfficientSIPPSpaceTimeMap):
        self.st_map = space_time_map
        
        # 创建Priority模式的规划器
        self.priority_planner = VHybridSIPPPlanner(
            space_time_map, 
            planning_mode=PlanningMode.ECBS  # 注意：这里实际上不使用全局预订表，而是在计划函数中控制
        )
        
        # 结构化协调器
        self.coordinator = StructuralCoordinator()
    
    def plan_multi_agent_priority(self, agents: List[Agent]) -> Optional[Dict[str, Any]]:
        """Priority模式：优先级顺序规划（对照实验用）"""
        print("🔄 执行优先级顺序规划...")
        
        # 按启发式排序
        planning_order = self.coordinator.suggest_planning_order(agents)
        print(f"📋 规划顺序: {planning_order}")
        
        # 创建agent_id到agent对象的映射
        agent_map = {agent.id: agent for agent in agents}
        
        solution = {}
        total_cost = 0.0
        
        for agent_id in planning_order:
            if agent_id not in agent_map:
                print(f"⚠️ 智能体ID {agent_id} 不存在，跳过")
                continue
                
            agent = agent_map[agent_id]
            
            # ✅ 临时切换到Priority模式使用全局预订表
            original_mode = self.priority_planner.planning_mode
            self.priority_planner.planning_mode = PlanningMode.ECBS  # 保持ECBS模式，通过其他方式实现Priority
            
            result = self._plan_with_global_reservation(agent)
            
            # 恢复原模式
            self.priority_planner.planning_mode = original_mode
            
            if result is None or not result['success']:
                print(f"   ✗ Agent {agent_id} 规划失败")
                return None
            
            trajectory = result['trajectory']
            solution[agent_id] = trajectory
            total_cost += result['upper_bound']  # ✅ 使用上界
            
            # 更新全局预订表
            self.st_map.add_agent_trajectory(agent_id, trajectory)
            
            print(f"   ✅ Agent {agent_id} 完成")
        
        return {
            'solution': solution,
            'cost': total_cost,
            'success': True,
            'mode': 'priority'
        }
    
    def _plan_with_global_reservation(self, agent: Agent) -> Optional[Dict[str, Any]]:
        """使用全局预订表进行规划（Priority模式的核心）"""
        # 这里我们通过修改检查函数来实现全局预订表的使用
        # 在实际的Priority模式中，低层规划器会考虑所有已规划的轨迹
        
        # 临时保存原始的约束检查函数
        original_check_function = self.priority_planner._check_trajectory_segment_safe
        
        # 定义使用全局预订表的检查函数
        def priority_check_function(start_state, end_state, forbidden_intervals, use_global_reservation=True):
            # 强制使用全局预订表
            return original_check_function(start_state, end_state, forbidden_intervals, True)
        
        # 临时替换检查函数
        self.priority_planner._check_trajectory_segment_safe = priority_check_function
        
        try:
            # 执行规划（无额外约束，依赖全局预订表）
            result = self.priority_planner.plan(agent, constraints=[])
            return result
        finally:
            # 恢复原始检查函数
            self.priority_planner._check_trajectory_segment_safe = original_check_function
    
    def _compute_priority(self, agent: Agent) -> float:
        """计算智能体优先级"""
        path_length = math.sqrt(
            (agent.goal.x - agent.start.x)**2 + 
            (agent.goal.y - agent.start.y)**2
        )
        return path_length  # 路径越长优先级越高

# ================================ 统一接口类 ================================

class PriorityPlannerInterface:
    """
    Priority规划器的统一接口，可以被主程序导入使用
    """
    
    def __init__(self, space_time_map: EfficientSIPPSpaceTimeMap):
        self.engine = PriorityPlanningEngine(space_time_map)
        
    def plan_multi_agent(self, agents: List[Agent], 
                        mode: str = "priority") -> Optional[Dict[str, Any]]:
        """
        统一的多智能体规划接口
        
        Args:
            agents: 智能体列表
            mode: 规划模式，目前只支持"priority"
            
        Returns:
            规划结果字典，包含solution, cost, success等字段
        """
        if mode == "priority":
            return self.engine.plan_multi_agent_priority(agents)
        else:
            raise ValueError(f"不支持的规划模式: {mode}")
    
    def get_suggested_order(self, agents: List[Agent]) -> List[int]:
        """获取建议的规划顺序"""
        return self.engine.coordinator.suggest_planning_order(agents)

# ================================ 对比实验工具 ================================

class ComparisonExperiment:
    """
    ECBS vs Priority 对比实验工具
    """
    
    def __init__(self, space_time_map: EfficientSIPPSpaceTimeMap):
        self.st_map = space_time_map
        self.priority_interface = PriorityPlannerInterface(space_time_map)
    
    def run_priority_experiment(self, agents: List[Agent]) -> Dict[str, Any]:
        """
        运行Priority实验，返回详细结果
        """
        print(f"\n🔄 运行Priority对比实验...")
        priority_start = time.time()
        
        # 清空时空地图，确保公平比较
        self._reset_space_time_map()
        
        priority_result = self.priority_interface.plan_multi_agent(
            agents=agents,
            mode="priority"
        )
        
        priority_time = time.time() - priority_start
        
        if priority_result and priority_result['success']:
            priority_result['time'] = priority_time  # 添加时间记录
            priority_result['algorithm'] = 'Priority'
            
            print(f"   Priority模式代价: {priority_result['cost']:.3f}")
            print(f"   Priority时间: {priority_time:.3f}s")
            
            return priority_result
        else:
            print(f"   ✗ Priority规划失败")
            return {
                'success': False,
                'time': priority_time,
                'algorithm': 'Priority',
                'error': 'Planning failed'
            }
    
    def compare_with_ecbs(self, ecbs_result: Dict[str, Any], 
                         priority_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        比较ECBS和Priority结果
        """
        if not (ecbs_result.get('success') and priority_result.get('success')):
            return {
                'comparison_valid': False,
                'reason': 'One or both algorithms failed'
            }
        
        ecbs_cost = ecbs_result['cost']
        priority_cost = priority_result['cost']
        ecbs_time = ecbs_result.get('time', 0)
        priority_time = priority_result.get('time', 0)
        
        cost_improvement = (priority_cost - ecbs_cost) / priority_cost * 100
        time_ratio = ecbs_time / priority_time if priority_time > 0 else float('inf')
        
        comparison = {
            'comparison_valid': True,
            'ecbs_cost': ecbs_cost,
            'priority_cost': priority_cost,
            'ecbs_time': ecbs_time,
            'priority_time': priority_time,
            'cost_improvement_percent': cost_improvement,
            'time_ratio': time_ratio,
            'winner_cost': 'ECBS' if ecbs_cost < priority_cost else 'Priority',
            'winner_time': 'ECBS' if ecbs_time < priority_time else 'Priority'
        }
        
        return comparison
    
    def _reset_space_time_map(self):
        """重置时空地图，清除所有动态占用"""
        # 清空动态占用，但保留静态障碍物
        self.st_map.dynamic_occupancy.clear()
        self.st_map.agent_intervals.clear()

# ================================ 性能分析工具 ================================

class PerformanceAnalyzer:
    """
    性能分析工具
    """
    
    @staticmethod
    def analyze_solution_quality(solution: Dict[int, List[VehicleState]]) -> Dict[str, float]:
        """分析解的质量指标"""
        if not solution:
            return {}
        
        # 计算各种质量指标
        total_time = max(traj[-1].t for traj in solution.values() if traj)
        total_distance = sum(
            PerformanceAnalyzer._calculate_trajectory_distance(traj) 
            for traj in solution.values()
        )
        makespan = total_time
        flowtime = sum(traj[-1].t for traj in solution.values() if traj)
        
        # 平滑度分析
        smoothness_scores = [
            PerformanceAnalyzer._calculate_smoothness(traj) 
            for traj in solution.values()
        ]
        avg_smoothness = sum(smoothness_scores) / len(smoothness_scores) if smoothness_scores else 0
        
        return {
            'makespan': makespan,
            'flowtime': flowtime,
            'total_distance': total_distance,
            'avg_smoothness': avg_smoothness,
            'num_agents': len(solution)
        }
    
    @staticmethod
    def _calculate_trajectory_distance(trajectory: List[VehicleState]) -> float:
        """计算轨迹总距离"""
        total_dist = 0.0
        for i in range(1, len(trajectory)):
            dx = trajectory[i].x - trajectory[i-1].x
            dy = trajectory[i].y - trajectory[i-1].y
            total_dist += math.sqrt(dx*dx + dy*dy)
        return total_dist
    
    @staticmethod
    def _calculate_smoothness(trajectory: List[VehicleState]) -> float:
        """计算轨迹平滑度（越小越平滑）"""
        if len(trajectory) < 3:
            return 0.0
        
        curvature_sum = 0.0
        for i in range(1, len(trajectory) - 1):
            # 计算曲率（角度变化）
            v1_x = trajectory[i].x - trajectory[i-1].x
            v1_y = trajectory[i].y - trajectory[i-1].y
            v2_x = trajectory[i+1].x - trajectory[i].x
            v2_y = trajectory[i+1].y - trajectory[i].y
            
            # 角度变化
            angle1 = math.atan2(v1_y, v1_x)
            angle2 = math.atan2(v2_y, v2_x)
            angle_diff = abs(angle2 - angle1)
            if angle_diff > math.pi:
                angle_diff = 2 * math.pi - angle_diff
            
            curvature_sum += angle_diff
        
        return curvature_sum / (len(trajectory) - 2)

# ================================ 导出接口 ================================

def create_priority_planner(space_time_map: EfficientSIPPSpaceTimeMap) -> PriorityPlannerInterface:
    """
    创建Priority规划器的工厂函数
    """
    return PriorityPlannerInterface(space_time_map)

def create_comparison_experiment(space_time_map: EfficientSIPPSpaceTimeMap) -> ComparisonExperiment:
    """
    创建对比实验的工厂函数
    """
    return ComparisonExperiment(space_time_map)

# ================================ 测试代码（可选） ================================

def test_priority_planner():
    """
    测试Priority规划器的基本功能
    """
    print("🧪 测试Priority规划器...")
    
    try:
        from ecbs_main import EfficientSIPPSpaceTimeMap, Agent, Node
        
        # 创建测试环境
        st_map = EfficientSIPPSpaceTimeMap(30, 30, resolution=1.0)
        
        # 创建测试智能体
        agents = [
            Agent(start=Node(5, 5), goal=Node(25, 25), id=0),
            Agent(start=Node(5, 25), goal=Node(25, 5), id=1),
        ]
        
        # 测试Priority规划
        priority_planner = create_priority_planner(st_map)
        result = priority_planner.plan_multi_agent(agents)
        
        if result and result['success']:
            print(f"✅ Priority测试成功: 代价={result['cost']:.3f}")
        else:
            print("✗ Priority测试失败")
            
    except ImportError as e:
        print(f"⚠️ 测试需要ecbs_main模块: {e}")

if __name__ == "__main__":
    """
    直接运行此模块时的测试代码
    """
    test_priority_planner()