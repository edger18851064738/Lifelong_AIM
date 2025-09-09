import math, heapq, time, json, os, bisect
from dataclasses import dataclass, field
from typing import Dict, Tuple, List, Optional, Set, Any, Union
from enum import Enum
import numpy as np


# 可视化依赖
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import matplotlib.animation as animation
    from matplotlib.colors import LinearSegmentedColormap
    HAS_VIZ = True
except ImportError:
    HAS_VIZ = False
    print("⚠️ matplotlib 不可用，可视化功能将被禁用")

# QP优化依赖 (可选)
try:
    import cvxpy as cp
    HAS_CVXPY = True
except ImportError:
    HAS_CVXPY = False
    print("⚠️ CVXPY 不可用，QP优化功能将被禁用")

# 设置中文字体

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False


class AdvancedVisualizer:
    """
    🎬 高级可视化器 - 支持ECBS结果分析和对比
    """
    
    def __init__(self, figsize: Tuple[int, int] = (15, 10)):
        self.figsize = figsize
        self.has_viz = True
        
        # 颜色配置
        self.agent_colors = plt.cm.Set3(np.linspace(0, 1, 20))  # 支持最多20个智能体
        self.obstacle_color = 'gray'
        self.background_color = 'white'
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
        plt.rcParams['axes.unicode_minus'] = False
        
        print("🎬 可视化器初始化完成")
    
    def visualize_solution(self, solution: Dict[int, List], 
                          space_time_map, 
                          title: str = "ECBS解可视化",
                          save_path: Optional[str] = None,
                          show_conflicts: bool = True) -> None:
        """
        静态解可视化 - 显示完整轨迹
        """
        print(f"🖼️ 生成静态可视化: {title}")
        
        fig, ax = plt.subplots(figsize=self.figsize)
        
        # 绘制地图背景
        self._draw_map_background(ax, space_time_map)
        
        # 绘制所有智能体轨迹
        for i, (agent_id, trajectory) in enumerate(solution.items()):
            if not trajectory:
                continue
                
            color = self.agent_colors[i % len(self.agent_colors)]
            
            # 绘制轨迹线
            self._draw_trajectory_line(ax, trajectory, color, agent_id)
            
            # 绘制起点和终点
            self._draw_start_goal(ax, trajectory, color, agent_id)
        
        # 可选：显示冲突检测结果
        if show_conflicts:
            conflicts = self._detect_display_conflicts(solution)
            self._draw_conflicts(ax, conflicts)
        
        # 设置图表
        ax.set_xlim(0, space_time_map.width)
        ax.set_ylim(0, space_time_map.height)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(title, fontsize=16, fontweight='bold')
        ax.set_xlabel('X坐标', fontsize=12)
        ax.set_ylabel('Y坐标', fontsize=12)
        
        # 添加图例
        self._add_legend(ax, solution)
        
        plt.tight_layout()
        
        # 保存图片
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ 静态图已保存: {save_path}")
        
        plt.show()
    

    

    def animate_solution(self,
                        solution: Dict[int, List],
                        space_time_map,
                        title: str = "ECBS动画",
                        save_path: str = "ecbs_animation.mp4",
                        fps: int = 10,
                        show_history: bool = True) -> None:
        """
        动态动画可视化
        - 兼容 R2_demo 的调用：animate_solution(solution, map, title=..., save_path=..., fps=..., show_history=True)
        - 修复：先按时间升序排序所有轨迹；用“每条轨迹的最大 t”取全局 max_time，避免只播完第一批就停
        - 修复：根据保存后缀自动选择 writer（.mp4 -> ffmpeg；.gif -> pillow），失败自动回退 GIF
        """

        import os
        import numpy as np
        import matplotlib.animation as animation

        print(f"🎬 创建动画: {title}")

        # --- 修复点①：轨迹排序 + 正确计算 max_time ---
        solution_sorted = {
            aid: sorted(traj, key=lambda s: getattr(s, "t", 0.0))
            for aid, traj in solution.items() if traj
        }

        def _traj_end_time(traj):
            return max((getattr(st, "t", 0.0) for st in traj), default=0.0)

        max_time = 0.0
        for traj in solution_sorted.values():
            max_time = max(max_time, _traj_end_time(traj))

        if max_time <= 0.0:
            print("⚠️ 没有有效轨迹数据")
            return

        # 以 fps 为基准生成帧时间（首尾都包含）
        n_frames = max(1, int(max_time * fps) + 1)
        time_steps = np.linspace(0.0, max_time, n_frames)
        print(f"   动画帧数: {len(time_steps)}")

        # --- 画布 ---
        fig, ax = plt.subplots(figsize=self.figsize)

        def animate_frame(frame_idx: int):
            ax.clear()

            # 地图背景
            self._draw_map_background(ax, space_time_map)

            current_time = float(time_steps[frame_idx])

            # 每个智能体绘制
            for i, (agent_id, trajectory) in enumerate(solution_sorted.items()):
                if not trajectory:
                    continue

                # 颜色
                color = self.agent_colors[i % len(self.agent_colors)] if hasattr(self, "agent_colors") else "C0"

                # 插值当前位置（返回 x, y, theta）
                pos = self._interpolate_position(trajectory, current_time)
                if pos is not None:
                    x, y, theta = pos
                    # 车辆
                    self._draw_vehicle(ax, x, y, theta, color, agent_id)
                    # 可选历史
                    if show_history:
                        self._draw_trajectory_history(ax, trajectory, current_time, color)

            # 轴与标题
            ax.set_xlim(0, space_time_map.width)
            ax.set_ylim(0, space_time_map.height)
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)
            ax.set_title(f"{title} (t={current_time:.1f}s)", fontsize=14)

            return []

        # --- 动画对象 ---
        anim = animation.FuncAnimation(
            fig, animate_frame, frames=len(time_steps),
            interval=int(1000 / max(1, fps)), blit=False, repeat=False
        )

        # --- 保存：按扩展名选择 writer，失败自动回退为 GIF ---
        if save_path:
            ext = os.path.splitext(str(save_path))[1].lower()
            try:
                if ext == ".mp4":
                    anim.save(save_path, writer="ffmpeg", fps=fps)
                elif ext == ".gif":
                    anim.save(save_path, writer="pillow", fps=fps)
                else:
                    # 不识别的后缀，默认 mp4
                    anim.save(save_path, writer="ffmpeg", fps=fps)
                print(f"✅ 动画已保存: {save_path}")
            except Exception as e:
                # 回退到 GIF
                fallback = os.path.splitext(str(save_path))[0] + ".gif"
                print(f"❌ 动画保存失败（{e}），尝试回退为 GIF: {fallback}")
                try:
                    anim.save(fallback, writer="pillow", fps=fps)
                    print(f"✅ 回退 GIF 已保存: {fallback}")
                except Exception as e2:
                    print(f"❌ GIF 回退也失败: {e2}")

        plt.close(fig)


        
        def compare_solutions(self, solutions: Dict[str, Dict], 
                            space_time_map,
                            save_path: Optional[str] = None) -> None:
            """
            对比多个算法的解
            """
            print(f"📊 生成算法对比图")
            
            n_solutions = len(solutions)
            fig, axes = plt.subplots(1, n_solutions, figsize=(6*n_solutions, 8))
            
            if n_solutions == 1:
                axes = [axes]
            
            for idx, (method_name, solution_data) in enumerate(solutions.items()):
                ax = axes[idx]
                solution = solution_data['solution']
                cost = solution_data.get('cost', 0)
                time_taken = solution_data.get('time', 0)
                
                # 绘制地图背景
                self._draw_map_background(ax, space_time_map)
                
                # 绘制轨迹
                for i, (agent_id, trajectory) in enumerate(solution.items()):
                    if not trajectory:
                        continue
                        
                    color = self.agent_colors[i % len(self.agent_colors)]
                    self._draw_trajectory_line(ax, trajectory, color, agent_id)
                    self._draw_start_goal(ax, trajectory, color, agent_id)
                
                # 设置子图
                ax.set_xlim(0, space_time_map.width)
                ax.set_ylim(0, space_time_map.height)
                ax.set_aspect('equal')
                ax.grid(True, alpha=0.3)
                ax.set_title(f'{method_name}\n代价: {cost:.2f}, 时间: {time_taken:.2f}s', 
                            fontsize=12, fontweight='bold')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"✅ 对比图已保存: {save_path}")
            
            plt.show()
        
        def visualize_conflicts(self, solution: Dict[int, List], 
                            conflicts: List,
                            space_time_map,
                            title: str = "冲突检测结果") -> None:
            """
            专门可视化冲突
            """
            print(f"⚡ 可视化冲突: {len(conflicts)}个冲突")
            
            fig, ax = plt.subplots(figsize=self.figsize)
            
            # 绘制地图和轨迹
            self._draw_map_background(ax, space_time_map)
            
            for i, (agent_id, trajectory) in enumerate(solution.items()):
                if trajectory:
                    color = self.agent_colors[i % len(self.agent_colors)]
                    self._draw_trajectory_line(ax, trajectory, color, agent_id, alpha=0.6)
            
            # 突出显示冲突
            self._draw_conflicts(ax, conflicts, highlight=True)
            
            ax.set_xlim(0, space_time_map.width)
            ax.set_ylim(0, space_time_map.height)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            ax.set_title(f'{title} - {len(conflicts)}个冲突', fontsize=16, fontweight='bold')
            
            plt.tight_layout()
            plt.show()
        
        def plot_performance_metrics(self, results: Dict[str, Dict],
                                    save_path: Optional[str] = None) -> None:
            """
            绘制性能指标对比
            """
            print("📈 生成性能指标图")
            
            methods = list(results.keys())
            costs = [results[m].get('cost', 0) for m in methods]
            times = [results[m].get('time', 0) for m in methods]
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
            
            # 代价对比
            bars1 = ax1.bar(methods, costs, color=['skyblue', 'lightcoral', 'lightgreen'][:len(methods)])
            ax1.set_title('代价对比', fontsize=14, fontweight='bold')
            ax1.set_ylabel('总代价')
            ax1.grid(True, alpha=0.3)
            
            # 添加数值标签
            for bar, cost in zip(bars1, costs):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(costs)*0.01,
                        f'{cost:.2f}', ha='center', va='bottom')
            
            # 时间对比
            bars2 = ax2.bar(methods, times, color=['skyblue', 'lightcoral', 'lightgreen'][:len(methods)])
            ax2.set_title('计算时间对比', fontsize=14, fontweight='bold')
            ax2.set_ylabel('时间 (秒)')
            ax2.grid(True, alpha=0.3)
            
            # 添加数值标签
            for bar, time_val in zip(bars2, times):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(times)*0.01,
                        f'{time_val:.3f}s', ha='center', va='bottom')
            
            plt.tight_layout()
            
            if save_path:
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"✅ 性能图已保存: {save_path}")
            
            plt.show()
    
    # ================================ 内部绘制方法 ================================
    
    def _draw_map_background(self, ax, space_time_map) -> None:
        """绘制地图背景和障碍物"""
        # 设置背景色
        ax.set_facecolor(self.background_color)
        
        # 绘制静态障碍物
        for (gx, gy) in space_time_map.static_obstacles:
            x = gx * space_time_map.resolution
            y = gy * space_time_map.resolution
            
            rect = patches.Rectangle(
                (x, y), space_time_map.resolution, space_time_map.resolution,
                linewidth=1, edgecolor='black', facecolor=self.obstacle_color, alpha=0.8
            )
            ax.add_patch(rect)
    
    def _draw_trajectory_line(self, ax, trajectory: List, color, agent_id: int, alpha: float = 0.8) -> None:
        """绘制轨迹线"""
        if len(trajectory) < 2:
            return
        
        x_coords = [state.x for state in trajectory]
        y_coords = [state.y for state in trajectory]
        
        ax.plot(x_coords, y_coords, color=color, linewidth=2.5, alpha=alpha, 
               label=f'Agent {agent_id}', marker='o', markersize=3, markevery=5)
    
    def _draw_start_goal(self, ax, trajectory: List, color, agent_id: int) -> None:
        """绘制起点和终点"""
        if not trajectory:
            return
        
        start = trajectory[0]
        goal = trajectory[-1]
        
        # 起点 - 圆形
        ax.scatter(start.x, start.y, c=color, s=150, marker='o', 
                  edgecolors='black', linewidth=2, label=f'起点 {agent_id}', zorder=5)
        
        # 终点 - 星形
        ax.scatter(goal.x, goal.y, c=color, s=200, marker='*', 
                  edgecolors='black', linewidth=2, label=f'终点 {agent_id}', zorder=5)
        
        # 添加文本标签
        ax.text(start.x, start.y + 1, f'S{agent_id}', ha='center', va='bottom', 
               fontweight='bold', fontsize=10, color='black')
        ax.text(goal.x, goal.y + 1, f'G{agent_id}', ha='center', va='bottom', 
               fontweight='bold', fontsize=10, color='black')
    
    def _draw_vehicle(self, ax, x: float, y: float, theta: float, color, agent_id: int) -> None:
        """绘制车辆（当前位置）"""
        # 车辆尺寸
        length, width = 2.0, 1.0
        
        # 车辆轮廓
        corners = np.array([
            [-length/2, -width/2],
            [length/2, -width/2],
            [length/2, width/2],
            [-length/2, width/2],
            [-length/2, -width/2]
        ])
        
        # 旋转矩阵
        rotation_matrix = np.array([
            [math.cos(theta), -math.sin(theta)],
            [math.sin(theta), math.cos(theta)]
        ])
        
        # 旋转并平移
        rotated_corners = corners @ rotation_matrix.T
        vehicle_x = rotated_corners[:, 0] + x
        vehicle_y = rotated_corners[:, 1] + y
        
        # 绘制车辆主体
        ax.plot(vehicle_x, vehicle_y, color=color, linewidth=2)
        ax.fill(vehicle_x, vehicle_y, color=color, alpha=0.6)
        
        # 绘制朝向箭头
        arrow_length = 2.0
        arrow_x = x + arrow_length * math.cos(theta)
        arrow_y = y + arrow_length * math.sin(theta)
        
        ax.arrow(x, y, arrow_x - x, arrow_y - y, 
                head_width=0.5, head_length=0.5, fc=color, ec=color, alpha=0.8)
        
        # 添加智能体ID标签
        ax.text(x, y, str(agent_id), ha='center', va='center', 
               fontweight='bold', color='white', fontsize=12)
    
    def _draw_trajectory_history(self, ax, trajectory: List, current_time: float, color) -> None:
        """绘制轨迹历史（已走过的路径）"""
        history_x, history_y = [], []
        
        for state in trajectory:
            if state.t <= current_time:
                history_x.append(state.x)
                history_y.append(state.y)
            else:
                break
        
        if len(history_x) > 1:
            ax.plot(history_x, history_y, color=color, alpha=0.5, 
                   linewidth=3, linestyle='--', zorder=2)
    
    def _draw_conflicts(self, ax, conflicts: List, highlight: bool = False) -> None:
        """绘制冲突位置"""
        for i, conflict in enumerate(conflicts):
            if hasattr(conflict, 'location'):
                x, y = conflict.location[0], conflict.location[1]
                
                if highlight:
                    # 突出显示冲突
                    circle = patches.Circle((x, y), 2.0, color='red', alpha=0.7, zorder=10)
                    ax.add_patch(circle)
                    ax.text(x, y + 2.5, f'冲突{i+1}', ha='center', va='bottom', 
                           fontweight='bold', color='red')
                else:
                    # 普通冲突标记
                    ax.scatter(x, y, c='red', s=100, marker='x', linewidth=3, zorder=10)
    
    def _add_legend(self, ax, solution: Dict) -> None:
        """添加图例"""
        # 收集所有智能体
        legend_elements = []
        for i, agent_id in enumerate(solution.keys()):
            color = self.agent_colors[i % len(self.agent_colors)]
            legend_elements.append(plt.Line2D([0], [0], color=color, linewidth=2, 
                                            label=f'Agent {agent_id}'))
        
        # 添加特殊标记
        legend_elements.append(plt.Line2D([0], [0], marker='o', color='w', 
                                        markerfacecolor='gray', markersize=10, 
                                        label='起点', linestyle='None'))
        legend_elements.append(plt.Line2D([0], [0], marker='*', color='w', 
                                        markerfacecolor='gray', markersize=12, 
                                        label='终点', linestyle='None'))
        
        ax.legend(handles=legend_elements, loc='upper right', bbox_to_anchor=(1.15, 1))
    
    def _interpolate_position(self, trajectory: List, t: float) -> Optional[Tuple[float, float, float]]:
        """位置插值（包含朝向）"""
        if not trajectory:
            return None
        
        if t <= trajectory[0].t:
            state = trajectory[0]
            return (state.x, state.y, state.theta)
        
        if t >= trajectory[-1].t:
            state = trajectory[-1]
            return (state.x, state.y, state.theta)
        
        for i in range(len(trajectory) - 1):
            if trajectory[i].t <= t <= trajectory[i + 1].t:
                dt_total = trajectory[i + 1].t - trajectory[i].t
                if abs(dt_total) < 1e-6:
                    alpha = 0
                else:
                    alpha = (t - trajectory[i].t) / dt_total
                
                x = trajectory[i].x + alpha * (trajectory[i + 1].x - trajectory[i].x)
                y = trajectory[i].y + alpha * (trajectory[i + 1].y - trajectory[i].y)
                theta = trajectory[i].theta + alpha * (trajectory[i + 1].theta - trajectory[i].theta)
                
                return (x, y, theta)
        
        return None
    
    def _detect_display_conflicts(self, solution: Dict) -> List:
        """简化的冲突检测（仅用于显示）"""
        conflicts = []
        agents = list(solution.keys())
        
        for i in range(len(agents)):
            for j in range(i + 1, len(agents)):
                agent1_id, agent2_id = agents[i], agents[j]
                traj1, traj2 = solution[agent1_id], solution[agent2_id]
                
                # 简单的距离冲突检测
                conflict_detected = self._simple_conflict_check(traj1, traj2)
                if conflict_detected:
                    conflicts.append(type('Conflict', (), {
                        'location': conflict_detected,
                        'agent1': agent1_id,
                        'agent2': agent2_id
                    }))
        
        return conflicts
    
    def _simple_conflict_check(self, traj1: List, traj2: List) -> Optional[Tuple[float, float]]:
        """简单冲突检测"""
        if not traj1 or not traj2:
            return None
        
        safety_distance = 2.0
        
        for state1 in traj1:
            for state2 in traj2:
                if abs(state1.t - state2.t) < 1.0:  # 时间接近
                    distance = math.sqrt((state1.x - state2.x)**2 + (state1.y - state2.y)**2)
                    if distance < safety_distance:
                        return (state1.x, state1.y)
        
        return None