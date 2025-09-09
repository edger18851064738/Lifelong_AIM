import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from matplotlib.patches import FancyBboxPatch, Circle, Arrow, ConnectionPatch
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation
import matplotlib.gridspec as gridspec

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class VehicleTimelineVisualizer:
    def __init__(self):
        # 按正确时间顺序重建状态机变化
        self.timeline_states = [
            {
                'time': 'T1: 初始状态',
                'timestamp': '01:02:23.089',
                'passingTrucks': ['1010'],
                'waitingTrucks': ['1009'],
                'noRouteTrucks': ['watering_1', '1005', '1003', '1008', '1001'],
                'description': '1001在无路径列表，1010正常通行'
            },
            {
                'time': 'T2: 路径规划',
                'timestamp': '01:02:23.088',
                'vehicle_1001': {
                    'route_points': 34,
                    'route_start': (45.79, -43.78),
                    'route_end': (67.00, -20.62),
                    'sample_points': [(45.79, -43.78), (58.22, -30.16)]
                },
                'vehicle_1010': {
                    'route_points': 102,
                    'route_start': (67.00, -20.62),
                    'route_end': (1.74, 22.87),
                    'sample_points': [(67.00, -20.62), (52.68, -33.19), (35.88, -25.43), 
                                    (23.17, -10.34), (13.57, 6.68), (2.33, 22.08)]
                },
                'description': '路径规划完成，发现路径交汇点(67.00, -20.62)'
            },
            {
                'time': 'T3: 当前位置',
                'timestamp': '01:02:23.089',
                'vehicle_positions': {
                    '1001': {'pos': (45.98, -43.72), 'yaw': 227.75, 'status': 2},
                    '1010': {'pos': (47.71, -33.23), 'yaw': 169.56, 'status': 0}
                },
                'description': '1001停车中，1010行驶中'
            },
            {
                'time': 'T4: 轨迹分析',
                'timestamp': '01:02:23.090',
                'trajectory_analysis': {
                    '1001': {'future_points': 33, 'distance_to_trajectory': 0.141, 'has_route': True},
                    '1010': {'future_points': 77, 'distance_to_trajectory': 0.187, 'has_route': True}
                },
                'description': '两车都被识别为有未来轨迹'
            },
            {
                'time': 'T5: 冲突检测',
                'timestamp': '01:02:23.091',
                'conflict_result': '1001与其他车辆无冲突',
                'description': '冲突检测完成，1001安全'
            },
            {
                'time': 'T6: 最终决策',
                'timestamp': '01:02:23.092-093',
                'passingTrucks': ['1010', '1001'],
                'decision': '1001需要恢复行驶',
                'description': '1001获得通行权，加入通行列表'
            }
        ]
        
        # 关键汇合点
        self.convergence_point = (67.00, -20.62)
        
        self.colors = {
            '1001': '#FF4444',  # 红色
            '1010': '#4444FF',  # 蓝色
            'convergence': '#FFD700'  # 金色
        }
    
    def create_comprehensive_visualization(self):
        """创建完整的时序可视化"""
        fig = plt.figure(figsize=(24, 16))
        gs = gridspec.GridSpec(3, 4, height_ratios=[2, 1, 1], width_ratios=[2, 1, 1, 1])
        
        # 主轨迹图 - 占据最大区域
        ax_main = fig.add_subplot(gs[0, :2])
        self._plot_trajectory_evolution(ax_main)
        
        # 状态机时序图
        ax_timeline = fig.add_subplot(gs[0, 2:])
        self._plot_state_machine_timeline(ax_timeline)
        
        # 路径汇合分析
        ax_convergence = fig.add_subplot(gs[1, :2])
        self._plot_convergence_analysis(ax_convergence)
        
        # 状态变化对比
        ax_status = fig.add_subplot(gs[1, 2:])
        self._plot_status_comparison(ax_status)
        
        # 关键事件时间线
        ax_events = fig.add_subplot(gs[2, :])
        self._plot_event_timeline(ax_events)
        
        plt.suptitle('矿卡1001和1010历史轨迹与状态机演进分析', fontsize=20, fontweight='bold', y=0.98)
        plt.tight_layout()
        return fig
    
    def _plot_trajectory_evolution(self, ax):
        """绘制轨迹演进过程"""
        ax.set_title('轨迹演进和路径汇合分析', fontsize=16, fontweight='bold')
        
        # 1001的轨迹 - 从无路径到有路径
        # 最终位置
        pos_1001 = (45.98, -43.72)
        ax.scatter(*pos_1001, s=200, c=self.colors['1001'], marker='s', 
                  edgecolors='black', linewidth=2, label='1001当前位置(停车)', zorder=5)
        
        # 1001的规划路径
        route_1001 = [(45.79, -43.78), (58.22, -30.16), (67.00, -20.62)]
        x_1001 = [p[0] for p in route_1001]
        y_1001 = [p[1] for p in route_1001]
        ax.plot(x_1001, y_1001, color=self.colors['1001'], linewidth=3, 
               marker='o', markersize=8, alpha=0.8, label='1001规划路径')
        
        # 1010的轨迹
        pos_1010 = (47.71, -33.23)
        ax.scatter(*pos_1010, s=200, c=self.colors['1010'], marker='o', 
                  edgecolors='black', linewidth=2, label='1010当前位置(行驶)', zorder=5)
        
        # 1010的规划路径
        route_1010 = [(67.00, -20.62), (52.68, -33.19), (35.88, -25.43), 
                      (23.17, -10.34), (13.57, 6.68), (2.33, 22.08)]
        x_1010 = [p[0] for p in route_1010]
        y_1010 = [p[1] for p in route_1010]
        ax.plot(x_1010, y_1010, color=self.colors['1010'], linewidth=3, 
               marker='o', markersize=8, alpha=0.8, label='1010规划路径')
        
        # 关键汇合点
        ax.scatter(*self.convergence_point, s=300, c=self.colors['convergence'], 
                  marker='*', edgecolors='red', linewidth=3, 
                  label='关键汇合点', zorder=10)
        ax.annotate('路径汇合点\n(67.00, -20.62)', 
                   self.convergence_point, xytext=(10, 10), 
                   textcoords='offset points', fontsize=12, fontweight='bold',
                   bbox=dict(boxstyle="round,pad=0.5", facecolor='yellow', alpha=0.8),
                   arrowprops=dict(arrowstyle='->', color='red', lw=2))
        
        # 车辆朝向箭头
        # 1001朝向
        yaw_1001 = np.radians(227.75)
        dx_1001 = 5 * np.cos(yaw_1001)
        dy_1001 = 5 * np.sin(yaw_1001)
        ax.arrow(pos_1001[0], pos_1001[1], dx_1001, dy_1001, 
                head_width=2, head_length=2, fc=self.colors['1001'], 
                ec=self.colors['1001'], alpha=0.8, linewidth=2)
        
        # 1010朝向
        yaw_1010 = np.radians(169.56)
        dx_1010 = 5 * np.cos(yaw_1010)
        dy_1010 = 5 * np.sin(yaw_1010)
        ax.arrow(pos_1010[0], pos_1010[1], dx_1010, dy_1010, 
                head_width=2, head_length=2, fc=self.colors['1010'], 
                ec=self.colors['1010'], alpha=0.8, linewidth=2)
        
        # 路口9区域
        intersection = Circle((0, 0), 20, fill=False, edgecolor='orange', 
                            linewidth=3, linestyle='--', alpha=0.7)
        ax.add_patch(intersection)
        ax.text(0, -25, '路口9区域', fontsize=14, ha='center', va='center',
                bbox=dict(boxstyle="round,pad=0.5", facecolor='orange', alpha=0.7))
        
        ax.set_xlabel('X坐标 (米)', fontsize=12)
        ax.set_ylabel('Y坐标 (米)', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left')
        ax.set_aspect('equal')
    
    def _plot_state_machine_timeline(self, ax):
        """绘制状态机时序变化"""
        ax.set_title('状态机演进时间线', fontsize=14, fontweight='bold')
        
        timeline = [
            ('T1', '1001无路径\n1010通行', 'lightcoral'),
            ('T2', '路径规划\n发现汇合点', 'lightblue'),
            ('T3', '位置确认\n1001停车', 'lightyellow'),
            ('T4', '轨迹分析\n两车有效路径', 'lightgreen'),
            ('T5', '冲突检测\n1001安全', 'lightcyan'),
            ('T6', '决策结果\n1001获得通行权', 'lightpink')
        ]
        
        y_positions = np.arange(len(timeline))
        
        for i, (time, description, color) in enumerate(timeline):
            ax.barh(i, 1, color=color, alpha=0.8, edgecolor='black')
            ax.text(0.5, i, f'{time}\n{description}', ha='center', va='center', 
                   fontsize=10, fontweight='bold')
        
        # 添加时间流向箭头
        for i in range(len(timeline) - 1):
            ax.annotate('', xy=(1.1, i + 1), xytext=(1.1, i),
                       arrowprops=dict(arrowstyle='->', lw=2, color='black'))
        
        ax.set_xlim(0, 1.2)
        ax.set_ylim(-0.5, len(timeline) - 0.5)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.text(1.15, len(timeline)/2, '时间\n流向', ha='center', va='center', 
               fontsize=12, fontweight='bold', rotation=90)
    
    def _plot_convergence_analysis(self, ax):
        """分析路径汇合情况"""
        ax.set_title('路径汇合点详细分析', fontsize=14, fontweight='bold')
        
        # 汇合点周围的详细视图
        center_x, center_y = self.convergence_point
        zoom_range = 15
        
        # 1001到汇合点的路径段
        ax.plot([45.79, 58.22, 67.00], [-43.78, -30.16, -20.62], 
               color=self.colors['1001'], linewidth=4, marker='o', 
               markersize=10, label='1001→汇合点')
        
        # 1010从汇合点的路径段
        ax.plot([67.00, 52.68, 35.88], [-20.62, -33.19, -25.43], 
               color=self.colors['1010'], linewidth=4, marker='o', 
               markersize=10, label='1010汇合点→')
        
        # 汇合点特殊标记
        ax.scatter(center_x, center_y, s=500, c=self.colors['convergence'], 
                  marker='*', edgecolors='red', linewidth=3, zorder=10)
        
        # 当前车辆位置
        ax.scatter(45.98, -43.72, s=150, c=self.colors['1001'], 
                  marker='s', label='1001当前位置')
        ax.scatter(47.71, -33.23, s=150, c=self.colors['1010'], 
                  marker='o', label='1010当前位置')
        
        # 距离标注
        dist_1001_to_convergence = np.sqrt((67.00-45.98)**2 + (-20.62-(-43.72))**2)
        dist_1010_to_convergence = np.sqrt((67.00-47.71)**2 + (-20.62-(-33.23))**2)
        
        ax.text(56, -35, f'1001距汇合点\n{dist_1001_to_convergence:.1f}米', 
               bbox=dict(boxstyle="round,pad=0.3", facecolor='lightcoral', alpha=0.8))
        ax.text(57, -27, f'1010距汇合点\n{dist_1010_to_convergence:.1f}米', 
               bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.8))
        
        ax.set_xlim(center_x - zoom_range, center_x + zoom_range)
        ax.set_ylim(center_y - zoom_range, center_y + zoom_range)
        ax.grid(True, alpha=0.3)
        ax.legend()
        ax.set_aspect('equal')
    
    def _plot_status_comparison(self, ax):
        """对比两车状态变化"""
        ax.set_title('车辆状态对比', fontsize=14, fontweight='bold')
        
        categories = ['轨迹点数', '距轨迹偏差(×10)', '通行状态', '路径长度(相对)']
        
        # T2时刻的数据
        values_1001 = [33, 1.41, 0, 34]  # 停车=0
        values_1010 = [77, 1.87, 1, 102]  # 行驶=1
        
        # T6时刻的数据（最终状态）
        final_1001 = [33, 1.41, 1, 34]  # 获得通行权=1
        final_1010 = [77, 1.87, 1, 102]  # 保持行驶=1
        
        x = np.arange(len(categories))
        width = 0.2
        
        bars1 = ax.bar(x - width*1.5, values_1001, width, label='1001(T2初状态)', 
                      color=self.colors['1001'], alpha=0.6)
        bars2 = ax.bar(x - width*0.5, final_1001, width, label='1001(T6最终)', 
                      color=self.colors['1001'], alpha=1.0)
        bars3 = ax.bar(x + width*0.5, values_1010, width, label='1010(T2初状态)', 
                      color=self.colors['1010'], alpha=0.6)
        bars4 = ax.bar(x + width*1.5, final_1010, width, label='1010(T6最终)', 
                      color=self.colors['1010'], alpha=1.0)
        
        ax.set_xlabel('状态指标', fontsize=12)
        ax.set_ylabel('数值', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(categories, rotation=15)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    def _plot_event_timeline(self, ax):
        """绘制关键事件时间线"""
        ax.set_title('关键事件时间线详解', fontsize=14, fontweight='bold')
        
        events = [
            ('01:02:23.089', 'T1: 1001在noRouteTrucks', 'red'),
            ('01:02:23.088', 'T2: 路径规划完成', 'blue'),
            ('01:02:23.089', 'T3: 车辆位置确认', 'green'),
            ('01:02:23.090', 'T4: 轨迹分析', 'orange'),
            ('01:02:23.091', 'T5: 冲突检测通过', 'purple'),
            ('01:02:23.092', 'T6: 1001获得通行权', 'gold')
        ]
        
        y_pos = 0
        x_positions = np.arange(len(events))
        
        for i, (timestamp, event, color) in enumerate(events):
            ax.scatter(i, y_pos, s=200, c=color, alpha=0.8, edgecolors='black')
            ax.text(i, y_pos + 0.1, event, ha='center', va='bottom', 
                   fontsize=10, fontweight='bold', rotation=45)
            ax.text(i, y_pos - 0.1, timestamp, ha='center', va='top', 
                   fontsize=9, rotation=45)
        
        # 连接线
        ax.plot(x_positions, [y_pos] * len(events), 'k-', alpha=0.5, linewidth=2)
        
        ax.set_xlim(-0.5, len(events) - 0.5)
        ax.set_ylim(-0.3, 0.3)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.grid(True, alpha=0.3)
        
        # 添加总结信息
        summary_text = """状态机演进总结:
• 1001: 无路径 → 停车 → 路径规划 → 通行权获得
• 1010: 持续保持行驶状态和通行权
• 关键协调: 路径汇合点(67.00, -20.62)处的通行控制"""
        
        ax.text(len(events), 0, summary_text, ha='left', va='center', 
               fontsize=11, bbox=dict(boxstyle="round,pad=0.5", 
                                     facecolor='lightgray', alpha=0.8))
    
    def generate_detailed_report(self):
        """生成详细分析报告"""
        report = f"""
=== 矿卡1001和1010历史轨迹与状态机演进分析报告 ===

【时间线分析】
T1 (01:02:23.089): 算法初始状态
  - passingTrucks: [1010] (1010拥有通行权)
  - noRouteTrucks: [..., 1001] (1001无有效路径)
  - 1010正常行驶，1001处于无路径状态

T2 (01:02:23.088): 路径规划阶段
  - 1001路径: 34点，(45.79,-43.78) → (67.00,-20.62)
  - 1010路径: 102点，(67.00,-20.62) → (1.74,22.87)  
  - 关键发现: 两车路径在(67.00,-20.62)汇合！

T3 (01:02:23.089): 车辆状态确认
  - 1001: 位置(45.98,-43.72)，朝向227.75°，停车中
  - 1010: 位置(47.71,-33.23)，朝向169.56°，行驶中

T4 (01:02:23.090): 轨迹有效性分析
  - 1001: 33个未来轨迹点，距轨迹0.141米
  - 1010: 77个未来轨迹点，距轨迹0.187米
  - 两车都被识别为有未来轨迹

T5 (01:02:23.091): 冲突检测
  - 结果: 1001与其他车辆无冲突
  - 安全条件满足

T6 (01:02:23.092-093): 最终决策
  - 1001需要恢复行驶
  - passingTrucks更新为: [1010, 1001]
  - 1001获得通行权

【关键发现】
1. 路径汇合协调: 两车在点(67.00,-20.62)汇合，系统成功协调
2. 状态机演进: 1001从无路径状态完整演进到获得通行权
3. 安全保障: 严格的冲突检测确保安全通行
4. 算法效率: 在毫秒级别完成复杂的多车协调决策

【系统决策逻辑】
- 优先保障1010的持续通行（已在运行中）
- 为1001规划路径并检测安全性
- 在确认无冲突后，授予1001通行权
- 实现了高效的路径汇合点协调管理
        """
        return report

def main():
    """主函数"""
    print("正在生成矿卡1001和1010历史轨迹与状态机可视化...")
    
    visualizer = VehicleTimelineVisualizer()
    
    # 生成可视化
    fig = visualizer.create_comprehensive_visualization()
    
    # 显示图表
    plt.show()
    
    # 生成报告
    report = visualizer.generate_detailed_report()
    print(report)
    
    # 保存图表
    fig.savefig('vehicle_timeline_analysis.png', dpi=300, bbox_inches='tight')
    print("\n可视化图表已保存为 'vehicle_timeline_analysis.png'")
    
    return visualizer

if __name__ == "__main__":
    main()