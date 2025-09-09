#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
show_traj.py - 轨迹可视化工具
从distri保存的JSON文件读取轨迹数据并生成动画
"""

import json
import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle, Circle, Arrow
from typing import Dict, List, Tuple, Optional
import math

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class TrajectoryPoint:
    """轨迹点数据结构"""
    def __init__(self, data: Dict):
        self.x = float(data['x'])
        self.y = float(data['y'])
        self.theta = float(data['theta'])
        self.v = float(data['v'])
        self.t = float(data['t'])
        self.steer = float(data.get('steer', 0.0))
        self.acceleration = float(data.get('acceleration', 0.0))

class TrajectoryVisualizer:
    """轨迹可视化器"""
    
    def __init__(self, figsize=(12, 8)):
        self.fig, self.ax = plt.subplots(figsize=figsize)
        self.trajectories = {}
        self.colors = plt.cm.tab20(np.linspace(0, 1, 20))
        self.current_time = 0.0
        
        # 可视化选项
        self.show_history = True
        self.show_velocity = True
        self.show_heading = True
        self.history_length = 50  # 历史轨迹长度
        
    def load_trajectories(self, json_file: str):
        """从JSON文件加载轨迹数据"""
        print(f"正在加载轨迹文件: {json_file}")
        
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 解析轨迹数据
        if 'actual_trajectories' in data:
            traj_data = data['actual_trajectories']
        elif 'trajectories' in data:
            traj_data = data['trajectories']
        else:
            raise ValueError("JSON文件中未找到轨迹数据")
        
        for agent_key, traj_points in traj_data.items():
            agent_id = int(agent_key.replace('agent_', ''))
            trajectory = [TrajectoryPoint(point) for point in traj_points]
            self.trajectories[agent_id] = trajectory
        
        print(f"已加载 {len(self.trajectories)} 个智能体的轨迹")
        
        # 打印轨迹统计信息
        for aid, traj in self.trajectories.items():
            if traj:
                print(f"  Agent {aid}: {len(traj)} 点, 时间 [{traj[0].t:.2f}, {traj[-1].t:.2f}]")
    
    def setup_plot(self, map_bounds=None):
        """设置绘图区域"""
        if not self.trajectories:
            print("警告：没有轨迹数据")
            return
        
        # 计算轨迹边界
        all_x = []
        all_y = []
        for traj in self.trajectories.values():
            for point in traj:
                all_x.append(point.x)
                all_y.append(point.y)
        
        if not all_x:
            print("错误：轨迹数据为空")
            return
        
        if map_bounds:
            x_min, x_max, y_min, y_max = map_bounds
        else:
            margin = 5
            x_min, x_max = min(all_x) - margin, max(all_x) + margin
            y_min, y_max = min(all_y) - margin, max(all_y) + margin
        
        self.ax.set_xlim(x_min, x_max)
        self.ax.set_ylim(y_min, y_max)
        self.ax.set_aspect('equal')
        self.ax.grid(True, alpha=0.3)
        self.ax.set_xlabel('X (m)')
        self.ax.set_ylabel('Y (m)')
        
        # 计算时间范围
        all_times = []
        for traj in self.trajectories.values():
            for point in traj:
                all_times.append(point.t)
        
        if all_times:
            self.time_start = min(all_times)
            self.time_end = max(all_times)
            print(f"时间范围: [{self.time_start:.2f}, {self.time_end:.2f}] 秒")
        
    def get_state_at_time(self, trajectory: List[TrajectoryPoint], t: float) -> Optional[TrajectoryPoint]:
        """获取指定时间的轨迹状态（线性插值）"""
        if not trajectory:
            return None
        
        # 检查时间边界
        if t < trajectory[0].t:
            return trajectory[0]
        if t > trajectory[-1].t:
            return None  # 轨迹结束后不显示
        
        # 查找时间区间并插值
        for i in range(len(trajectory) - 1):
            if trajectory[i].t <= t <= trajectory[i + 1].t:
                # 线性插值
                dt = trajectory[i + 1].t - trajectory[i].t
                if abs(dt) < 1e-6:
                    alpha = 0
                else:
                    alpha = (t - trajectory[i].t) / dt
                
                # 创建插值点
                interp_data = {
                    'x': trajectory[i].x + alpha * (trajectory[i + 1].x - trajectory[i].x),
                    'y': trajectory[i].y + alpha * (trajectory[i + 1].y - trajectory[i].y),
                    'theta': trajectory[i].theta + alpha * (trajectory[i + 1].theta - trajectory[i].theta),
                    'v': trajectory[i].v + alpha * (trajectory[i + 1].v - trajectory[i].v),
                    't': t,
                    'steer': trajectory[i].steer + alpha * (trajectory[i + 1].steer - trajectory[i].steer),
                    'acceleration': trajectory[i].acceleration + alpha * (trajectory[i + 1].acceleration - trajectory[i].acceleration)
                }
                return TrajectoryPoint(interp_data)
        
        return None
    
    def animate_frame(self, frame):
        """动画帧更新函数"""
        self.ax.clear()
        self.setup_plot()
        
        # 计算当前时间
        dt = 0.1  # 时间步长
        current_time = self.time_start + frame * dt
        
        if current_time > self.time_end:
            current_time = self.time_end
        
        # 存储图例标签（确保每个智能体都有标签）
        legend_elements = []
        
        # 绘制每个智能体
        for agent_id, trajectory in self.trajectories.items():
            color = self.colors[agent_id % len(self.colors)]
            
            # 获取当前状态
            current_state = self.get_state_at_time(trajectory, current_time)
            
            # 始终为每个智能体创建图例元素
            legend_elements.append(plt.Line2D([0], [0], color=color, lw=2, label=f'Agent {agent_id}'))
            
            if current_state is None:
                continue
            
            # 绘制历史轨迹
            if self.show_history:
                history_points = []
                for i, point in enumerate(trajectory):
                    if point.t <= current_time:
                        history_points.append((point.x, point.y))
                    else:
                        break
                
                if len(history_points) > 1:
                    history_points = history_points[-self.history_length:]
                    hx, hy = zip(*history_points)
                    self.ax.plot(hx, hy, color=color, alpha=0.6, linewidth=2)
            
            # 绘制当前位置
            self.ax.scatter(current_state.x, current_state.y, color=color, s=100, zorder=10)
            
            # 绘制车辆朝向箭头
            if self.show_heading:
                arrow_length = 2.0
                dx = arrow_length * math.cos(current_state.theta)
                dy = arrow_length * math.sin(current_state.theta)
                self.ax.arrow(current_state.x, current_state.y, dx, dy, 
                             head_width=0.8, head_length=0.5, fc=color, ec=color, alpha=0.8)
            
            # 添加智能体标签
            self.ax.text(current_state.x + 1, current_state.y + 1, f'A{agent_id}', 
                        fontsize=10, color=color, weight='bold')
            
            # 显示速度信息
            if self.show_velocity:
                self.ax.text(current_state.x + 1, current_state.y - 1, f'v={current_state.v:.1f}m/s', 
                           fontsize=8, color=color)
        
        # 添加时间信息
        self.ax.text(0.02, 0.98, f'时间: {current_time:.2f}s', transform=self.ax.transAxes, 
                    fontsize=12, verticalalignment='top', 
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # 添加图例（修复版本）
        if legend_elements:
            self.ax.legend(handles=legend_elements, loc='upper right', fontsize=8, framealpha=0.8)
        
        self.ax.set_title('智能体轨迹可视化', fontsize=14, weight='bold')
    
    def create_animation(self, fps=10, save_path=None):
        """创建动画"""
        if not self.trajectories:
            print("错误：没有轨迹数据可用于动画")
            return
        
        # 计算总帧数
        dt = 0.1
        total_frames = int((self.time_end - self.time_start) / dt) + 1
        print(f"创建动画: {total_frames} 帧, {fps} FPS")
        
        # 创建动画
        anim = animation.FuncAnimation(
            self.fig, self.animate_frame, frames=total_frames,
            interval=1000/fps, repeat=True, blit=False
        )
        
        # 保存或显示
        if save_path:
            print(f"正在保存动画到: {save_path}")
            if save_path.endswith('.gif'):
                anim.save(save_path, writer='pillow', fps=fps)
            elif save_path.endswith('.mp4'):
                anim.save(save_path, writer='ffmpeg', fps=fps)
            else:
                print("警告：未知的文件格式，保存为GIF")
                anim.save(save_path + '.gif', writer='pillow', fps=fps)
            print(f"动画已保存: {save_path}")
        else:
            plt.show()
        
        return anim

def print_trajectory_info(json_file: str):
    """打印轨迹信息"""
    print(f"分析轨迹文件: {json_file}")
    print("-" * 50)
    
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 获取轨迹数据
    if 'actual_trajectories' in data:
        traj_data = data['actual_trajectories']
        print("数据类型: 实际执行轨迹")
    elif 'trajectories' in data:
        traj_data = data['trajectories']
        print("数据类型: 通用轨迹")
    else:
        print("错误: 未找到轨迹数据")
        return
    
    print(f"智能体数量: {len(traj_data)}")
    
    # 分析每个智能体
    total_points = 0
    time_ranges = []
    
    for agent_key, traj_points in traj_data.items():
        agent_id = agent_key.replace('agent_', '')
        points = [TrajectoryPoint(p) for p in traj_points]
        
        if points:
            start_time = points[0].t
            end_time = points[-1].t
            duration = end_time - start_time
            
            start_pos = (points[0].x, points[0].y)
            end_pos = (points[-1].x, points[-1].y)
            distance = math.sqrt((end_pos[0] - start_pos[0])**2 + (end_pos[1] - start_pos[1])**2)
            
            avg_speed = distance / duration if duration > 0 else 0
            
            print(f"  Agent {agent_id}:")
            print(f"    轨迹点数: {len(points)}")
            print(f"    时间范围: [{start_time:.2f}, {end_time:.2f}] ({duration:.2f}s)")
            print(f"    起点: ({start_pos[0]:.1f}, {start_pos[1]:.1f})")
            print(f"    终点: ({end_pos[0]:.1f}, {end_pos[1]:.1f})")
            print(f"    行驶距离: {distance:.1f}m")
            print(f"    平均速度: {avg_speed:.1f}m/s")
            
            total_points += len(points)
            time_ranges.append((start_time, end_time))
    
    print(f"\n总轨迹点数: {total_points}")
    
    if time_ranges:
        global_start = min(t[0] for t in time_ranges)
        global_end = max(t[1] for t in time_ranges)
        print(f"全局时间范围: [{global_start:.2f}, {global_end:.2f}] ({global_end - global_start:.2f}s)")

def main():
    parser = argparse.ArgumentParser(description="轨迹可视化工具")
    parser.add_argument("json_file", help="轨迹JSON文件路径")
    parser.add_argument("--info", action="store_true", help="仅显示轨迹信息")
    parser.add_argument("--save", type=str, help="保存动画文件路径 (支持 .gif, .mp4)")
    parser.add_argument("--fps", type=int, default=10, help="动画帧率 (默认: 10)")
    parser.add_argument("--no-history", action="store_true", help="不显示历史轨迹")
    parser.add_argument("--no-velocity", action="store_true", help="不显示速度信息")
    parser.add_argument("--no-heading", action="store_true", help="不显示朝向箭头")
    
    args = parser.parse_args()
    
    # 检查文件存在性
    if not os.path.exists(args.json_file):
        print(f"错误: 文件不存在 {args.json_file}")
        return
    
    # 仅显示信息模式
    if args.info:
        print_trajectory_info(args.json_file)
        return
    
    # 创建可视化器
    visualizer = TrajectoryVisualizer()
    
    # 设置可视化选项
    visualizer.show_history = not args.no_history
    visualizer.show_velocity = not args.no_velocity
    visualizer.show_heading = not args.no_heading
    
    try:
        # 加载轨迹数据
        visualizer.load_trajectories(args.json_file)
        
        # 设置绘图
        visualizer.setup_plot()
        
        # 创建并显示动画
        anim = visualizer.create_animation(fps=args.fps, save_path=args.save)
        
        # 如果没有保存，显示交互窗口
        if not args.save:
            input("按Enter键退出...")
            
    except Exception as e:
        print(f"错误: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()