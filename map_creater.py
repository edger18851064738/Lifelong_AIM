#!/usr/bin/env python3
"""
修复版 GNN_ECBS 地图编辑器 - 解决载入问题
========================
主要修复：
1. 简化保存格式，确保数据完整性
2. 修复加载逻辑，增加错误处理
3. 添加调试信息
4. 确保格式兼容性
5. ✅ 新增：兼容 distri.py 的数据格式（start_points/end_points/point_pairs + portals）
"""
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import json, os, math
from dataclasses import dataclass
from typing import Optional, Tuple, List, Dict

SCHEMA_VERSION = 2

class CBSMapEditor(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("修复版 GNN_ECBS 地图编辑器")
        self.geometry("1400x900")

        # 地图参数
        self.rows = 30
        self.cols = 30
        self.cell_size = 20
        self.min_cell_size = 8
        self.max_cell_size = 40

        # 地图数据
        self.grid = np.zeros((self.rows, self.cols), dtype=np.int8)
        self.start_positions = []
        self.goal_positions = []
        self.vehicle_pairs = {}
        self.next_vehicle_id = 0

        # 状态
        self.current_tool = "obstacle"
        self.brush_size = 1
        self.edit_mode = "auto_pair"
        self.is_drawing = False
        self.last_cell = None
        self.dragging_point = None
        self.drag_offset = (0, 0)

        # UI
        self._create_ui()
        self._init_map()

    # ---------------- UI ----------------
    def _create_ui(self):
        main = tk.Frame(self)
        main.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 左侧控制面板容器
        left_container = tk.Frame(main, width=350, bg='lightgray', relief=tk.SUNKEN, bd=2)
        left_container.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 5))
        left_container.pack_propagate(False)
        
        # 创建带滚动条的控制面板
        self.create_scrollable_controls(left_container)
        
        # 右侧画布区域
        right = tk.Frame(main)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self._create_canvas(right)

    def create_scrollable_controls(self, parent):
        # 创建滚动区域
        canvas = tk.Canvas(parent, bg='#f0f0f0', highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg='#f0f0f0')

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        
        def _bind_to_mousewheel(event):
            canvas.bind_all("<MouseWheel>", _on_mousewheel)

        def _unbind_from_mousewheel(event):
            canvas.unbind_all("<MouseWheel>")

        canvas.bind('<Enter>', _bind_to_mousewheel)
        canvas.bind('<Leave>', _unbind_from_mousewheel)

        self._create_controls(scrollable_frame)
        
        self.control_canvas = canvas
        self.scrollable_frame = scrollable_frame

    def _create_controls(self, parent):
        # 地图设置
        map_frame = tk.LabelFrame(parent, text="地图设置", padx=6, pady=6)
        map_frame.pack(fill=tk.X, padx=4, pady=6)
        
        tk.Label(map_frame, text="宽度:").grid(row=0, column=0, sticky=tk.W)
        self.width_entry = tk.Entry(map_frame, width=8)
        self.width_entry.insert(0, str(self.cols))
        self.width_entry.grid(row=0, column=1, padx=2)
        
        tk.Label(map_frame, text="高度:").grid(row=1, column=0, sticky=tk.W)
        self.height_entry = tk.Entry(map_frame, width=8)
        self.height_entry.insert(0, str(self.rows))
        self.height_entry.grid(row=1, column=1, padx=2)
        
        tk.Button(map_frame, text="调整大小", command=self.resize_map).grid(row=2, column=0, columnspan=2, pady=4)

        # 视图控制
        view_frame = tk.LabelFrame(parent, text="视图控制", padx=6, pady=6)
        view_frame.pack(fill=tk.X, padx=4, pady=6)
        
        zoom_frame = tk.Frame(view_frame)
        zoom_frame.pack(fill=tk.X, pady=2)
        tk.Button(zoom_frame, text="放大", command=self.zoom_in).pack(side=tk.LEFT, padx=2)
        tk.Button(zoom_frame, text="缩小", command=self.zoom_out).pack(side=tk.LEFT, padx=2)
        tk.Button(zoom_frame, text="重置", command=self.zoom_reset).pack(side=tk.LEFT, padx=2)
        
        self.zoom_label = tk.Label(view_frame, text=f"缩放: {self.cell_size}px")
        self.zoom_label.pack()

        # 工具
        tool_frame = tk.LabelFrame(parent, text="绘图工具", padx=6, pady=6)
        tool_frame.pack(fill=tk.X, padx=4, pady=6)
        
        self.tool_var = tk.StringVar(value="obstacle")
        tools = [
            ("绘制障碍物", "obstacle"),
            ("擦除障碍物", "erase"),
            ("放置起点", "start"),
            ("放置终点", "goal"),
            ("删除点位", "delete"),
            ("拖拽移动", "drag")
        ]
        
        for text, val in tools:
            tk.Radiobutton(tool_frame, text=text, value=val, 
                          variable=self.tool_var, command=self.update_tool).pack(anchor=tk.W)
        
        # 画笔大小
        brush_frame = tk.Frame(tool_frame)
        brush_frame.pack(fill=tk.X, pady=8)
        tk.Label(brush_frame, text="画笔大小:").pack(side=tk.LEFT)
        self.brush_scale = tk.Scale(brush_frame, from_=1, to=5, orient=tk.HORIZONTAL, 
                                   command=lambda v: setattr(self, 'brush_size', int(v)))
        self.brush_scale.set(1)
        self.brush_scale.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # 批量操作
        batch_frame = tk.LabelFrame(parent, text="批量操作", padx=6, pady=6)
        batch_frame.pack(fill=tk.X, padx=4, pady=6)
        
        tk.Button(batch_frame, text="全部设为障碍物", command=self.fill_all_obstacles,
                 bg="#994444", fg="white").pack(fill=tk.X, pady=2)
        tk.Button(batch_frame, text="清除全部障碍物", command=self.clear_all_obstacles,
                 bg="#449944", fg="white").pack(fill=tk.X, pady=2)
        tk.Button(batch_frame, text="随机障碍 (稀)", command=self.generate_random_obstacles).pack(fill=tk.X, pady=2)
        tk.Button(batch_frame, text="简单迷宫", command=self.generate_maze).pack(fill=tk.X, pady=2)

        # 车辆管理
        vehicle_frame = tk.LabelFrame(parent, text="车辆管理", padx=6, pady=6)
        vehicle_frame.pack(fill=tk.X, padx=4, pady=6)
        
        # 编辑模式
        mode_frame = tk.Frame(vehicle_frame)
        mode_frame.pack(fill=tk.X, pady=4)
        tk.Label(mode_frame, text="编辑模式:").pack(anchor=tk.W)
        
        self.mode_var = tk.StringVar(value="auto_pair")
        tk.Radiobutton(vehicle_frame, text="自动配对 (推荐)", value="auto_pair",
                      variable=self.mode_var, command=self.update_edit_mode).pack(anchor=tk.W)
        tk.Radiobutton(vehicle_frame, text="手动配对", value="manual_pair",
                      variable=self.mode_var, command=self.update_edit_mode).pack(anchor=tk.W)
        
        # 车辆操作
        tk.Button(vehicle_frame, text="自动配对所有点位", 
                 command=self.auto_pair_all).pack(fill=tk.X, pady=2)
        tk.Button(vehicle_frame, text="清除所有车辆", 
                 command=self.clear_all_vehicles).pack(fill=tk.X, pady=2)
        
        # 车辆列表
        self.vehicle_listbox = tk.Listbox(vehicle_frame, height=6)
        self.vehicle_listbox.pack(fill=tk.X, pady=4)
        self.vehicle_listbox.bind('<Double-Button-1>', self.on_vehicle_double_click)

        # 文件操作 - 简化和突出显示
        file_frame = tk.LabelFrame(parent, text="文件操作", padx=8, pady=8, 
                                  bg="#f8f8f8", relief=tk.GROOVE, bd=2)
        file_frame.pack(fill=tk.X, padx=4, pady=8)
        
        tk.Label(file_frame, text="地图名称:", font=("Arial", 9, "bold")).pack(anchor=tk.W)
        self.name_entry = tk.Entry(file_frame, font=("Arial", 9))
        self.name_entry.insert(0, "test_map")
        self.name_entry.pack(fill=tk.X, pady=4)
        
        # ✅ 新增：输出格式选择
        format_frame = tk.LabelFrame(file_frame, text="输出格式", padx=4, pady=4)
        format_frame.pack(fill=tk.X, pady=4)
        
        self.format_var = tk.StringVar(value="distri_compatible")
        tk.Radiobutton(format_frame, text="distri.py 兼容格式 (推荐)", 
                      value="distri_compatible", variable=self.format_var).pack(anchor=tk.W)
        tk.Radiobutton(format_frame, text="原始 agents 格式", 
                      value="original_agents", variable=self.format_var).pack(anchor=tk.W)
        tk.Radiobutton(format_frame, text="同时保存两种格式", 
                      value="both_formats", variable=self.format_var).pack(anchor=tk.W)
        
        # 调试按钮
        tk.Button(file_frame, text="调试保存格式", command=self.debug_save_format,
                 bg="#ff9900", fg="white", font=("Arial", 9)).pack(fill=tk.X, pady=2)
        
        tk.Button(file_frame, text="保存地图 (JSON)", command=self.save_map, 
                 bg="#22aa22", fg="white", font=("Arial", 9, "bold"),
                 relief=tk.RAISED, bd=2).pack(fill=tk.X, pady=3)
        tk.Button(file_frame, text="加载地图 (JSON)", command=self.load_map, 
                 bg="#2277ee", fg="white", font=("Arial", 9, "bold"),
                 relief=tk.RAISED, bd=2).pack(fill=tk.X, pady=3)
        tk.Button(file_frame, text="清空地图", command=self.clear_map, 
                 bg="#cc4444", fg="white", font=("Arial", 9, "bold"),
                 relief=tk.RAISED, bd=2).pack(fill=tk.X, pady=3)

        # 状态栏
        status_frame = tk.Frame(parent, bg="#e0e0e0", relief=tk.SUNKEN, bd=1)
        status_frame.pack(fill=tk.X, padx=4, pady=(10, 4))
        
        self.status_label = tk.Label(status_frame, text="就绪", bg="#e0e0e0", 
                                    anchor=tk.W, font=("Arial", 8))
        self.status_label.pack(fill=tk.X, padx=5, pady=2)

    def _create_canvas(self, parent):
        canvas_frame = tk.Frame(parent)
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        self.canvas = tk.Canvas(canvas_frame, bg="white")
        
        h_scrollbar = ttk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL, command=self.canvas.xview)
        v_scrollbar = ttk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=self.canvas.yview)
        
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.canvas.configure(xscrollcommand=h_scrollbar.set, yscrollcommand=v_scrollbar.set)
        
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
        self.canvas.bind("<Button-3>", self.on_canvas_right_click)
        self.canvas.bind("<MouseWheel>", self.on_mouse_wheel)
        self.canvas.bind("<Control-MouseWheel>", self.on_ctrl_mouse_wheel)

    # ---------------- 核心功能方法 ----------------
    def zoom_in(self):
        if self.cell_size < self.max_cell_size:
            self.cell_size = min(self.max_cell_size, self.cell_size + 2)
            self.draw_map()
            self.update_zoom_label()

    def zoom_out(self):
        if self.cell_size > self.min_cell_size:
            self.cell_size = max(self.min_cell_size, self.cell_size - 2)
            self.draw_map()
            self.update_zoom_label()

    def zoom_reset(self):
        self.cell_size = 20
        self.draw_map()
        self.update_zoom_label()

    def update_zoom_label(self):
        self.zoom_label.config(text=f"缩放: {self.cell_size}px")

    def on_mouse_wheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def on_ctrl_mouse_wheel(self, event):
        if event.delta > 0:
            self.zoom_in()
        else:
            self.zoom_out()

    def _init_map(self):
        self.draw_map()
        self.update_vehicle_list()
        self.set_status("地图编辑器已就绪")

    def draw_map(self):
        self.canvas.delete("all")
        
        canvas_width = self.cols * self.cell_size
        canvas_height = self.rows * self.cell_size
        self.canvas.configure(scrollregion=(0, 0, canvas_width, canvas_height))
        
        # 绘制网格
        for i in range(self.cols + 1):
            x = i * self.cell_size
            self.canvas.create_line(x, 0, x, canvas_height, fill="lightgray", width=1)
        
        for i in range(self.rows + 1):
            y = i * self.cell_size
            self.canvas.create_line(0, y, canvas_width, y, fill="lightgray", width=1)
        
        # 绘制障碍物
        for r in range(self.rows):
            for c in range(self.cols):
                if self.grid[r, c] == 1:
                    x1 = c * self.cell_size
                    y1 = r * self.cell_size
                    x2 = x1 + self.cell_size
                    y2 = y1 + self.cell_size
                    self.canvas.create_rectangle(x1, y1, x2, y2, fill="black", 
                                               outline="gray", tags=f"obstacle_{r}_{c}")
        
        # 绘制起点和终点
        for start in self.start_positions:
            self.draw_start_point(start)
        
        for goal in self.goal_positions:
            self.draw_goal_point(goal)
        
        # 绘制连接线
        for vid, (start, goal) in self.vehicle_pairs.items():
            if start and goal:
                self.draw_connection(start, goal, vid)

    def draw_start_point(self, start):
        cx = start["x"] * self.cell_size + self.cell_size / 2
        cy = start["y"] * self.cell_size + self.cell_size / 2
        radius = min(self.cell_size * 0.35, 15)
        
        self.canvas.create_oval(cx - radius, cy - radius, cx + radius, cy + radius,
                               fill="green", outline="darkgreen", width=2,
                               tags=f"start_{start['id']}")
        
        font_size = max(8, min(12, self.cell_size // 2))
        self.canvas.create_text(cx, cy, text=f"S{start['id']}", fill="white",
                               font=("Arial", font_size, "bold"),
                               tags=f"start_text_{start['id']}")

    def draw_goal_point(self, goal):
        cx = goal["x"] * self.cell_size + self.cell_size / 2
        cy = goal["y"] * self.cell_size + self.cell_size / 2
        radius = min(self.cell_size * 0.4, 16)
        
        # 绘制星形
        points = []
        for i in range(10):
            angle = math.pi * i / 5
            r = radius if i % 2 == 0 else radius * 0.5
            x = cx + r * math.cos(angle - math.pi / 2)
            y = cy + r * math.sin(angle - math.pi / 2)
            points.extend([x, y])
        
        self.canvas.create_polygon(points, fill="red", outline="darkred", width=2,
                                  tags=f"goal_{goal['id']}")
        
        font_size = max(8, min(12, self.cell_size // 2))
        self.canvas.create_text(cx, cy, text=f"G{goal['id']}", fill="white",
                               font=("Arial", font_size, "bold"),
                               tags=f"goal_text_{goal['id']}")

    def draw_connection(self, start, goal, vid):
        x1 = start["x"] * self.cell_size + self.cell_size / 2
        y1 = start["y"] * self.cell_size + self.cell_size / 2
        x2 = goal["x"] * self.cell_size + self.cell_size / 2
        y2 = goal["y"] * self.cell_size + self.cell_size / 2
        
        self.canvas.create_line(x1, y1, x2, y2, fill="blue", dash=(4, 4), width=2,
                               tags=f"connection_{vid}")

    # ---------------- 调试功能 ----------------
    def debug_save_format(self):
        """调试保存格式 - 显示将要保存的数据结构"""
        name = self.name_entry.get().strip() or "debug_map"
        obstacles = self._collect_obstacles()
        
        # ✅ 新增：根据选择的格式生成不同的调试信息
        format_choice = self.format_var.get()
        
        if format_choice == "distri_compatible":
            start_points, end_points, point_pairs, portals = self._collect_distri_format()
            debug_data = {
                "format": "distri.py 兼容格式",
                "map_info": {
                    "name": name,
                    "width": self.cols,
                    "height": self.rows,
                    "obstacles_count": len(obstacles)
                },
                "start_points": start_points,
                "end_points": end_points, 
                "point_pairs": point_pairs,
                "portals": portals,
                "obstacles_sample": obstacles[:5] if obstacles else []
            }
        elif format_choice == "original_agents":
            agents = self._collect_agents()
            debug_data = {
                "format": "原始 agents 格式",
                "map_info": {
                    "name": name,
                    "width": self.cols,
                    "height": self.rows,
                    "obstacles_count": len(obstacles),
                    "agents_count": len(agents)
                },
                "agents": agents,
                "obstacles_sample": obstacles[:5] if obstacles else []
            }
        else:  # both_formats
            start_points, end_points, point_pairs, portals = self._collect_distri_format()
            agents = self._collect_agents()
            debug_data = {
                "format": "混合格式",
                "map_info": {
                    "name": name,
                    "width": self.cols,
                    "height": self.rows,
                    "obstacles_count": len(obstacles),
                    "agents_count": len(agents)
                },
                "distri_format": {
                    "start_points": start_points,
                    "end_points": end_points,
                    "point_pairs": point_pairs,
                    "portals": portals
                },
                "original_format": {
                    "agents": agents
                }
            }
        
        debug_window = tk.Toplevel(self)
        debug_window.title("调试信息")
        debug_window.geometry("600x400")
        
        text_widget = tk.Text(debug_window, wrap=tk.WORD, font=("Courier", 10))
        scrollbar = tk.Scrollbar(debug_window, orient="vertical", command=text_widget.yview)
        text_widget.configure(yscrollcommand=scrollbar.set)
        
        text_widget.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        
        debug_text = json.dumps(debug_data, indent=2, ensure_ascii=False)
        text_widget.insert(tk.END, debug_text)
        text_widget.config(state=tk.DISABLED)

    # ---------------- ✅ 新增：distri.py 兼容格式数据收集 ----------------
    def _collect_distri_format(self):
        """收集 distri.py 兼容格式的数据"""
        start_points = []
        end_points = []
        point_pairs = []
        portals = []
        
        # 从 vehicle_pairs 提取配对信息
        for vid, (start, goal) in self.vehicle_pairs.items():
            if start and goal:
                # 计算朝向角度
                dx = goal['x'] - start['x']
                dy = goal['y'] - start['y']
                theta = math.atan2(dy, dx) if dx != 0 or dy != 0 else 0.0
                
                # start_points 和 end_points 格式
                start_point = {
                    "id": int(vid),
                    "x": int(start['x']),
                    "y": int(start['y']),
                    "theta": round(theta, 3)
                }
                
                end_point = {
                    "id": int(vid), 
                    "x": int(goal['x']),
                    "y": int(goal['y']),
                    "theta": round(theta, 3)
                }
                
                start_points.append(start_point)
                end_points.append(end_point)
                
                # point_pairs 格式
                point_pairs.append({
                    "start_id": int(vid),
                    "end_id": int(vid)
                })
                
                # portals 格式（同时包含起点和终点作为portals）
                portals.append({
                    "id": int(vid * 2),  # 起点portal
                    "x": int(start['x']),
                    "y": int(start['y']),
                    "theta": round(theta, 3),
                    "type": "start"
                })
                
                portals.append({
                    "id": int(vid * 2 + 1),  # 终点portal  
                    "x": int(goal['x']),
                    "y": int(goal['y']),
                    "theta": round(theta + math.pi, 3),  # 反方向
                    "type": "goal"
                })
        
        return start_points, end_points, point_pairs, portals

    # ---------------- 数据收集 ----------------
    def _collect_obstacles(self):
        """收集障碍物数据"""
        obstacles = []
        for r in range(self.rows):
            for c in range(self.cols):
                if self.grid[r, c] == 1:
                    obstacles.append({"x": c, "y": r})
        return obstacles

    def _collect_agents(self):
        """收集车辆代理数据"""
        agents = []
        
        # 从vehicle_pairs收集完整的车辆信息
        for vid, (start, goal) in self.vehicle_pairs.items():
            if start and goal:
                agents.append({
                    "id": int(vid),
                    "start": {"x": int(start['x']), "y": int(start['y'])},
                    "goal": {"x": int(goal['x']), "y": int(goal['y'])}
                })
        
        return agents

    # ---------------- ✅ 修改后的保存和加载 ----------------
    def save_map(self):
        """保存地图 - 支持多种格式，重点确保 distri.py 兼容性"""
        name = self.name_entry.get().strip() or "map"
        format_choice = self.format_var.get()
        
        try:
            obstacles = self._collect_obstacles()
            
            # 基础地图信息
            base_data = {
                "schema_version": SCHEMA_VERSION,
                "map_info": {
                    "name": name,
                    "width": int(self.cols),
                    "height": int(self.rows),
                    "type": "grid",
                    "description": f"Generated by CBSMapEditor, format: {format_choice}"
                },
                "obstacles": obstacles
            }
            
            if format_choice == "distri_compatible":
                # ✅ distri.py 兼容格式 (推荐)
                start_points, end_points, point_pairs, portals = self._collect_distri_format()
                
                base_data.update({
                    "start_points": start_points,
                    "end_points": end_points,
                    "point_pairs": point_pairs,
                    "portals": portals,  # distri.py 优先支持的格式
                    # 保留原格式以备后用
                    "agents": self._collect_agents()
                })
                
                if not start_points:
                    if not messagebox.askyesno("警告", "没有完整的车辆配对，确定要保存吗？"):
                        return
                        
            elif format_choice == "original_agents":
                # 原始 agents 格式
                agents = self._collect_agents()
                base_data["agents"] = agents
                
                if not agents:
                    if not messagebox.askyesno("警告", "没有完整的车辆配对，确定要保存吗？"):
                        return
                        
            else:  # both_formats
                # 同时保存两种格式
                start_points, end_points, point_pairs, portals = self._collect_distri_format()
                agents = self._collect_agents()
                
                base_data.update({
                    "start_points": start_points,
                    "end_points": end_points,
                    "point_pairs": point_pairs,
                    "portals": portals,
                    "agents": agents
                })
                
                if not agents:
                    if not messagebox.askyesno("警告", "没有完整的车辆配对，确定要保存吗？"):
                        return
            
            filename = f"{name}.json"
            
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(base_data, f, indent=2, ensure_ascii=False)
            
            # 验证保存的文件
            self._verify_saved_file(filename)
            
            # 显示保存成功信息
            success_msg = f"地图已保存: {filename}\n障碍物: {len(obstacles)}\n"
            
            if format_choice == "distri_compatible":
                success_msg += f"起点: {len(base_data.get('start_points', []))}\n"
                success_msg += f"终点: {len(base_data.get('end_points', []))}\n"
                success_msg += f"配对: {len(base_data.get('point_pairs', []))}\n"
                success_msg += f"传送点: {len(base_data.get('portals', []))}"
            elif format_choice == "original_agents":
                success_msg += f"车辆: {len(base_data.get('agents', []))}"
            else:
                success_msg += f"车辆: {len(base_data.get('agents', []))}\n"
                success_msg += f"传送点: {len(base_data.get('portals', []))}"
            
            messagebox.showinfo("成功", success_msg)
            self.set_status(f"地图已保存: {filename} ({format_choice})")
            
        except Exception as e:
            messagebox.showerror("保存错误", f"保存失败: {str(e)}")
            self.set_status(f"保存失败: {str(e)}")

    def _verify_saved_file(self, filename):
        """验证保存的文件"""
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            print(f"验证文件 {filename}:")
            print(f"  schema_version: {data.get('schema_version')}")
            print(f"  map_info: {data.get('map_info')}")
            print(f"  obstacles count: {len(data.get('obstacles', []))}")
            
            # ✅ 验证 distri.py 兼容性
            if 'portals' in data:
                print(f"  portals count: {len(data.get('portals', []))}")
            if 'start_points' in data:
                print(f"  start_points count: {len(data.get('start_points', []))}")
            if 'end_points' in data:
                print(f"  end_points count: {len(data.get('end_points', []))}")
            if 'point_pairs' in data:
                print(f"  point_pairs count: {len(data.get('point_pairs', []))}")
            if 'agents' in data:
                print(f"  agents count: {len(data.get('agents', []))}")
            
        except Exception as e:
            print(f"文件验证失败: {e}")

    def load_map(self):
        """加载地图 - 兼容多种格式，包括 distri.py 格式"""
        filename = filedialog.askopenfilename(
            title="选择地图文件",
            filetypes=[("JSON文件", "*.json"), ("所有文件", "*.*")]
        )
        
        if not filename:
            return
        
        try:
            self.set_status("正在加载地图...")
            
            # 读取文件
            with open(filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            print(f"加载文件: {filename}")
            print(f"文件内容键: {list(data.keys())}")
            
            # 获取地图信息
            map_info = data.get('map_info', {})
            print(f"map_info: {map_info}")
            
            # 设置地图尺寸
            new_cols = int(map_info.get('width', data.get('width', 30)))
            new_rows = int(map_info.get('height', data.get('height', 30)))
            
            print(f"地图尺寸: {new_cols} x {new_rows}")
            
            # 更新界面
            self.width_entry.delete(0, tk.END)
            self.width_entry.insert(0, str(new_cols))
            self.height_entry.delete(0, tk.END)
            self.height_entry.insert(0, str(new_rows))
            
            # 重新初始化地图
            self.cols = new_cols
            self.rows = new_rows
            self.grid = np.zeros((self.rows, self.cols), dtype=np.int8)
            
            # 加载障碍物
            obstacles = data.get('obstacles', [])
            print(f"障碍物数量: {len(obstacles)}")
            
            for obstacle in obstacles:
                x, y = int(obstacle['x']), int(obstacle['y'])
                if 0 <= x < self.cols and 0 <= y < self.rows:
                    self.grid[y, x] = 1
            
            # 清空现有车辆数据
            self.start_positions.clear()
            self.goal_positions.clear()
            self.vehicle_pairs.clear()
            
            # ✅ 智能格式检测和加载
            max_id = -1
            
            # 优先加载 portals 格式 (distri.py 偏好)
            if 'portals' in data and data['portals']:
                max_id = self._load_from_portals(data['portals'])
                print(f"从 portals 格式加载了车辆数据")
                
            # 其次尝试 start_points/end_points/point_pairs 格式
            elif all(k in data for k in ['start_points', 'end_points', 'point_pairs']):
                max_id = self._load_from_points_pairs(data)
                print(f"从 start_points/end_points/point_pairs 格式加载了车辆数据")
                
            # 最后尝试原始 agents 格式
            elif 'agents' in data and data['agents']:
                max_id = self._load_from_agents(data['agents'])
                print(f"从 agents 格式加载了车辆数据")
                
            else:
                print("未找到有效的车辆数据格式")
            
            self.next_vehicle_id = max_id + 1 if max_id >= 0 else 0
            
            # 更新地图名称
            map_name = os.path.basename(filename).replace('.json', '')
            self.name_entry.delete(0, tk.END)
            self.name_entry.insert(0, map_name)
            
            # 重绘
            self.draw_map()
            self.update_vehicle_list()
            
            self.set_status(f"已加载地图: {filename}")
            
            # 显示加载摘要
            vehicle_count = len(self.vehicle_pairs)
            messagebox.showinfo("加载成功", 
                               f"地图加载成功\n"
                               f"尺寸: {self.cols}x{self.rows}\n"
                               f"障碍物: {len(obstacles)}\n"
                               f"车辆: {vehicle_count}")
            
        except FileNotFoundError:
            messagebox.showerror("错误", "文件不存在")
            self.set_status("加载失败: 文件不存在")
        except json.JSONDecodeError as e:
            messagebox.showerror("错误", f"JSON格式错误: {e}")
            self.set_status(f"加载失败: JSON格式错误")
        except Exception as e:
            print(f"加载错误详情: {e}")
            import traceback
            traceback.print_exc()
            messagebox.showerror("错误", f"加载失败: {e}")
            self.set_status(f"加载失败: {e}")

    def _load_from_portals(self, portals):
        """从 portals 格式加载数据"""
        max_id = -1
        start_portals = [p for p in portals if p.get('type') == 'start']
        goal_portals = [p for p in portals if p.get('type') == 'goal']
        
        # 如果没有类型标记，按ID分组
        if not start_portals and not goal_portals:
            portal_dict = {p['id']: p for p in portals}
            portal_ids = sorted(portal_dict.keys())
            
            for i in range(0, len(portal_ids) - 1, 2):
                start_id = portal_ids[i]
                goal_id = portal_ids[i + 1]
                
                start_portal = portal_dict[start_id]
                goal_portal = portal_dict[goal_id]
                
                vid = i // 2
                
                start_point = {"x": start_portal['x'], "y": start_portal['y'], "id": vid}
                goal_point = {"x": goal_portal['x'], "y": goal_portal['y'], "id": vid}
                
                if self._is_valid_position(start_point) and self._is_valid_position(goal_point):
                    self.start_positions.append(start_point)
                    self.goal_positions.append(goal_point)
                    self.vehicle_pairs[vid] = [start_point, goal_point]
                    max_id = max(max_id, vid)
        else:
            # 按类型配对
            for i, start_portal in enumerate(start_portals):
                if i < len(goal_portals):
                    goal_portal = goal_portals[i]
                    vid = i
                    
                    start_point = {"x": start_portal['x'], "y": start_portal['y'], "id": vid}
                    goal_point = {"x": goal_portal['x'], "y": goal_portal['y'], "id": vid}
                    
                    if self._is_valid_position(start_point) and self._is_valid_position(goal_point):
                        self.start_positions.append(start_point)
                        self.goal_positions.append(goal_point)
                        self.vehicle_pairs[vid] = [start_point, goal_point]
                        max_id = max(max_id, vid)
        
        return max_id

    def _load_from_points_pairs(self, data):
        """从 start_points/end_points/point_pairs 格式加载数据"""
        start_points = data['start_points']
        end_points = data['end_points']
        point_pairs = data['point_pairs']
        
        max_id = -1
        
        for pair in point_pairs:
            start_id = pair['start_id']
            end_id = pair['end_id']
            
            start_point_data = next((p for p in start_points if p['id'] == start_id), None)
            end_point_data = next((p for p in end_points if p['id'] == end_id), None)
            
            if start_point_data and end_point_data:
                vid = len(self.vehicle_pairs)
                
                start_point = {"x": start_point_data['x'], "y": start_point_data['y'], "id": vid}
                goal_point = {"x": end_point_data['x'], "y": end_point_data['y'], "id": vid}
                
                if self._is_valid_position(start_point) and self._is_valid_position(goal_point):
                    self.start_positions.append(start_point)
                    self.goal_positions.append(goal_point)
                    self.vehicle_pairs[vid] = [start_point, goal_point]
                    max_id = max(max_id, vid)
        
        return max_id

    def _load_from_agents(self, agents):
        """从 agents 格式加载数据"""
        max_id = -1
        
        for agent in agents:
            try:
                vid = int(agent['id'])
                start_x = int(agent['start']['x'])
                start_y = int(agent['start']['y'])
                goal_x = int(agent['goal']['x'])
                goal_y = int(agent['goal']['y'])
                
                print(f"车辆 {vid}: ({start_x},{start_y}) -> ({goal_x},{goal_y})")
                
                start_point = {"x": start_x, "y": start_y, "id": vid}
                goal_point = {"x": goal_x, "y": goal_y, "id": vid}
                
                if self._is_valid_position(start_point) and self._is_valid_position(goal_point):
                    self.start_positions.append(start_point)
                    self.goal_positions.append(goal_point)
                    self.vehicle_pairs[vid] = [start_point, goal_point]
                    max_id = max(max_id, vid)
                else:
                    print(f"警告: 车辆 {vid} 坐标超出范围")
                    
            except (KeyError, ValueError) as e:
                print(f"警告: 车辆数据格式错误: {e}")
        
        return max_id

    def _is_valid_position(self, point):
        """检查位置是否有效"""
        x, y = point['x'], point['y']
        return 0 <= x < self.cols and 0 <= y < self.rows

    # ---------------- 其他必要方法 ----------------
    def get_cell_from_pos(self, canvas_x, canvas_y) -> Tuple[int, int]:
        col = int(canvas_x // self.cell_size)
        row = int(canvas_y // self.cell_size)
        return row, col

    def is_valid_cell(self, row, col) -> bool:
        return 0 <= row < self.rows and 0 <= col < self.cols

    def on_canvas_click(self, event):
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        row, col = self.get_cell_from_pos(canvas_x, canvas_y)
        
        if self.is_valid_cell(row, col):
            if self.current_tool == "drag":
                self.start_drag(canvas_x, canvas_y)
            else:
                self.apply_tool(row, col)
                self.is_drawing = True
                self.last_cell = (row, col)

    def on_canvas_drag(self, event):
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        
        if self.current_tool == "drag" and self.dragging_point:
            self.update_drag(canvas_x, canvas_y)
        elif self.is_drawing and self.current_tool in ("obstacle", "erase"):
            row, col = self.get_cell_from_pos(canvas_x, canvas_y)
            if self.is_valid_cell(row, col) and (row, col) != self.last_cell:
                self.apply_tool(row, col)
                self.last_cell = (row, col)

    def on_canvas_release(self, event):
        if self.current_tool == "drag" and self.dragging_point:
            self.end_drag()
        else:
            self.is_drawing = False
            self.last_cell = None

    def on_canvas_right_click(self, event):
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)
        row, col = self.get_cell_from_pos(canvas_x, canvas_y)
        
        if self.is_valid_cell(row, col):
            self.delete_at_position(row, col)

    def apply_tool(self, row, col):
        if self.current_tool == "obstacle":
            self.paint_obstacle(row, col)
        elif self.current_tool == "erase":
            self.erase_obstacle(row, col)
        elif self.current_tool == "start":
            self.place_start(row, col)
        elif self.current_tool == "goal":
            self.place_goal(row, col)
        elif self.current_tool == "delete":
            self.delete_at_position(row, col)

    def paint_obstacle(self, center_row, center_col):
        affected_cells = []
        for dr in range(-self.brush_size + 1, self.brush_size):
            for dc in range(-self.brush_size + 1, self.brush_size):
                r, c = center_row + dr, center_col + dc
                if (self.is_valid_cell(r, c) and 
                    dr*dr + dc*dc <= (self.brush_size - 0.5)**2):
                    self.delete_at_position(r, c, only_points=True)
                    self.grid[r, c] = 1
                    affected_cells.append((r, c))
        
        if affected_cells:
            self.draw_map()

    def erase_obstacle(self, center_row, center_col):
        affected_cells = []
        for dr in range(-self.brush_size + 1, self.brush_size):
            for dc in range(-self.brush_size + 1, self.brush_size):
                r, c = center_row + dr, center_col + dc
                if (self.is_valid_cell(r, c) and 
                    dr*dr + dc*dc <= (self.brush_size - 0.5)**2):
                    self.grid[r, c] = 0
                    affected_cells.append((r, c))
        
        if affected_cells:
            self.draw_map()

    def place_start(self, row, col):
        if self.grid[row, col] == 1:
            self.set_status("不能在障碍物上放置起点")
            return
        
        # 简化的放置逻辑 - 直接创建新车辆
        vid = self.next_vehicle_id
        self.next_vehicle_id += 1
        
        start_point = {"x": col, "y": row, "id": vid}
        self.start_positions.append(start_point)
        
        if vid not in self.vehicle_pairs:
            self.vehicle_pairs[vid] = [None, None]
        self.vehicle_pairs[vid][0] = start_point
        
        self.draw_map()
        self.update_vehicle_list()
        self.set_status(f"已放置起点 (车辆{vid})")

    def place_goal(self, row, col):
        if self.grid[row, col] == 1:
            self.set_status("不能在障碍物上放置终点")
            return
        
        # 简化的放置逻辑 - 直接创建新车辆
        vid = self.next_vehicle_id
        self.next_vehicle_id += 1
        
        goal_point = {"x": col, "y": row, "id": vid}
        self.goal_positions.append(goal_point)
        
        if vid not in self.vehicle_pairs:
            self.vehicle_pairs[vid] = [None, None]
        self.vehicle_pairs[vid][1] = goal_point
        
        self.draw_map()
        self.update_vehicle_list()
        self.set_status(f"已放置终点 (车辆{vid})")

    def _find_unpaired_start(self):
        """查找未配对的起点（没有对应终点的起点）"""
        for start in self.start_positions:
            vid = start['id']
            if vid in self.vehicle_pairs and self.vehicle_pairs[vid][1] is None:
                return start
        return None
    
    def _find_unpaired_goal(self):
        """查找未配对的终点（没有对应起点的终点）"""
        for goal in self.goal_positions:
            vid = goal['id']
            if vid in self.vehicle_pairs and self.vehicle_pairs[vid][0] is None:
                return goal
        return None

    def delete_at_position(self, row, col, only_points=False):
        if not only_points:
            self.grid[row, col] = 0
        
        # 删除该位置的起点和终点
        self.start_positions = [s for s in self.start_positions 
                               if not (s['x'] == col and s['y'] == row)]
        self.goal_positions = [g for g in self.goal_positions 
                              if not (g['x'] == col and g['y'] == row)]
        
        # 更新vehicle_pairs
        for vid in list(self.vehicle_pairs.keys()):
            start, goal = self.vehicle_pairs[vid]
            if start and start['x'] == col and start['y'] == row:
                self.vehicle_pairs[vid][0] = None
            if goal and goal['x'] == col and goal['y'] == row:
                self.vehicle_pairs[vid][1] = None
            
            # 如果车辆没有起点和终点，删除该车辆
            if self.vehicle_pairs[vid] == [None, None]:
                del self.vehicle_pairs[vid]
        
        if not only_points:
            self.draw_map()
            self.update_vehicle_list()

    def auto_pair_all(self):
        """智能自动配对所有未配对的起点和终点，保持现有ID"""
        # 收集所有未配对的起点和终点
        unpaired_starts = []
        unpaired_goals = []
        
        for start in self.start_positions:
            vid = start['id']
            if vid in self.vehicle_pairs and self.vehicle_pairs[vid][1] is None:
                unpaired_starts.append(start)
        
        for goal in self.goal_positions:
            vid = goal['id']
            if vid in self.vehicle_pairs and self.vehicle_pairs[vid][0] is None:
                unpaired_goals.append(goal)
        
        if not unpaired_starts and not unpaired_goals:
            self.set_status("所有车辆都已完整配对")
            return
        
        paired_count = 0
        
        # 优先使用现有车辆ID进行配对
        while unpaired_starts and unpaired_goals:
            # 按ID排序，确保配对的一致性
            unpaired_starts.sort(key=lambda s: s['id'])
            unpaired_goals.sort(key=lambda g: g['id'])
            
            start = unpaired_starts.pop(0)
            # 找到距离最近的终点
            closest_goal = min(unpaired_goals, 
                             key=lambda g: (g['x'] - start['x'])**2 + (g['y'] - start['y'])**2)
            unpaired_goals.remove(closest_goal)
            
            # 决定使用哪个ID（优先使用较小的ID）
            if start['id'] < closest_goal['id']:
                # 使用起点的ID
                target_vid = start['id']
                # 更新终点的ID
                self._update_goal_id(closest_goal, target_vid)
                closest_goal['id'] = target_vid
                self.vehicle_pairs[target_vid][1] = closest_goal
                
                # 清理旧的终点车辆
                old_goal_vid = next((g['id'] for g in self.goal_positions if g is closest_goal), None)
                if old_goal_vid and old_goal_vid != target_vid and old_goal_vid in self.vehicle_pairs:
                    del self.vehicle_pairs[old_goal_vid]
                    
            else:
                # 使用终点的ID
                target_vid = closest_goal['id']
                # 更新起点的ID
                self._update_start_id(start, target_vid)
                start['id'] = target_vid
                self.vehicle_pairs[target_vid][0] = start
                
                # 清理旧的起点车辆
                old_start_vid = next((s['id'] for s in self.start_positions if s is start), None)
                if old_start_vid and old_start_vid != target_vid and old_start_vid in self.vehicle_pairs:
                    del self.vehicle_pairs[old_start_vid]
            
            paired_count += 1
        
        self.draw_map()
        self.update_vehicle_list()
        self.set_status(f"智能配对完成，共配对{paired_count}辆车（保持原有ID）")

    def _update_start_id(self, start_point, new_id):
        """更新起点的ID"""
        old_id = start_point['id']
        start_point['id'] = new_id
        
        # 从旧的vehicle_pairs中移除
        if old_id in self.vehicle_pairs:
            del self.vehicle_pairs[old_id]
        
        # 确保新ID的vehicle_pairs存在
        if new_id not in self.vehicle_pairs:
            self.vehicle_pairs[new_id] = [None, None]
    
    def _update_goal_id(self, goal_point, new_id):
        """更新终点的ID"""
        old_id = goal_point['id']
        goal_point['id'] = new_id
        
        # 从旧的vehicle_pairs中移除
        if old_id in self.vehicle_pairs:
            del self.vehicle_pairs[old_id]
        
        # 确保新ID的vehicle_pairs存在
        if new_id not in self.vehicle_pairs:
            self.vehicle_pairs[new_id] = [None, None]

    def clear_all_vehicles(self):
        if messagebox.askyesno("确认", "确定要清除所有车辆吗？"):
            self.start_positions.clear()
            self.goal_positions.clear()
            self.vehicle_pairs.clear()
            self.next_vehicle_id = 0
            self.draw_map()
            self.update_vehicle_list()
            self.set_status("已清除所有车辆")

    def clear_all_obstacles(self):
        if messagebox.askyesno("确认", "确定要清除所有障碍物吗？"):
            self.grid.fill(0)
            self.draw_map()
            self.set_status("已清除所有障碍物")

    def fill_all_obstacles(self):
        if messagebox.askyesno("确认", "确定要将整个地图都设为障碍物吗？\n所有起点终点将被清除。"):
            self.grid.fill(1)
            self.start_positions.clear()
            self.goal_positions.clear()
            self.vehicle_pairs.clear()
            self.draw_map()
            self.update_vehicle_list()
            self.set_status("已将整个地图设为障碍物")

    def generate_random_obstacles(self):
        self.grid.fill(0)
        
        num_clusters = max(5, self.rows * self.cols // 50)
        for _ in range(num_clusters):
            center_x = np.random.randint(2, self.cols - 2)
            center_y = np.random.randint(2, self.rows - 2)
            cluster_size = np.random.randint(3, 8)
            
            for _ in range(cluster_size):
                dx = np.random.randint(-3, 4)
                dy = np.random.randint(-3, 4)
                x = center_x + dx
                y = center_y + dy
                
                if 1 <= x < self.cols - 1 and 1 <= y < self.rows - 1:
                    self.grid[y, x] = 1
        
        self.draw_map()
        self.set_status("已生成随机障碍物簇")

    def generate_maze(self):
        self.grid.fill(0)
        
        # 边界障碍物
        self.grid[0, :] = 1
        self.grid[-1, :] = 1
        self.grid[:, 0] = 1
        self.grid[:, -1] = 1
        
        # 简单迷宫模式
        for i in range(2, self.rows - 2, 4):
            for j in range(2, self.cols - 2):
                if j % 4 != 0:
                    self.grid[i, j] = 1
        
        for i in range(4, self.rows - 2, 4):
            for j in range(2, self.cols - 2):
                if j % 4 != 2:
                    self.grid[i, j] = 1
        
        self.draw_map()
        self.set_status("已生成简单迷宫")

    def clear_map(self):
        if messagebox.askyesno("确认", "确定要清空整个地图吗？"):
            self.grid.fill(0)
            self.start_positions.clear()
            self.goal_positions.clear()
            self.vehicle_pairs.clear()
            self.next_vehicle_id = 0
            
            self.draw_map()
            self.update_vehicle_list()
            self.set_status("地图已清空")

    def resize_map(self):
        try:
            new_cols = int(self.width_entry.get())
            new_rows = int(self.height_entry.get())
            
            if new_cols <= 0 or new_rows <= 0:
                messagebox.showerror("错误", "尺寸必须大于0")
                return
            
            new_grid = np.zeros((new_rows, new_cols), dtype=np.int8)
            
            # 复制现有数据
            min_rows = min(self.rows, new_rows)
            min_cols = min(self.cols, new_cols)
            new_grid[:min_rows, :min_cols] = self.grid[:min_rows, :min_cols]
            
            # 移除超出范围的点位
            self.start_positions = [s for s in self.start_positions 
                                   if s['x'] < new_cols and s['y'] < new_rows]
            self.goal_positions = [g for g in self.goal_positions 
                                  if g['x'] < new_cols and g['y'] < new_rows]
            
            # 更新vehicle_pairs
            for vid in list(self.vehicle_pairs.keys()):
                start, goal = self.vehicle_pairs[vid]
                if start and (start['x'] >= new_cols or start['y'] >= new_rows):
                    self.vehicle_pairs[vid][0] = None
                if goal and (goal['x'] >= new_cols or goal['y'] >= new_rows):
                    self.vehicle_pairs[vid][1] = None
                
                if self.vehicle_pairs[vid] == [None, None]:
                    del self.vehicle_pairs[vid]
            
            self.grid = new_grid
            self.rows = new_rows
            self.cols = new_cols
            
            self.draw_map()
            self.update_vehicle_list()
            self.set_status(f"地图尺寸已调整为 {new_cols}×{new_rows}")
            
        except ValueError:
            messagebox.showerror("错误", "请输入有效的数字")

    def update_tool(self):
        self.current_tool = self.tool_var.get()
        self.set_status(f"当前工具: {self.current_tool}")

    def update_edit_mode(self):
        self.edit_mode = self.mode_var.get()
        mode_text = "自动配对" if self.edit_mode == "auto_pair" else "手动配对"
        self.set_status(f"编辑模式: {mode_text}")

    def update_vehicle_list(self):
        self.vehicle_listbox.delete(0, tk.END)
        
        all_ids = set()
        for start in self.start_positions:
            all_ids.add(start['id'])
        for goal in self.goal_positions:
            all_ids.add(goal['id'])
        
        for vid in sorted(all_ids):
            has_start = any(s['id'] == vid for s in self.start_positions)
            has_goal = any(g['id'] == vid for g in self.goal_positions)
            
            if has_start and has_goal:
                status = "✓ 完整"
            elif has_start:
                status = "○ 缺终点"
            elif has_goal:
                status = "○ 缺起点"
            else:
                status = ""
            
            self.vehicle_listbox.insert(tk.END, f"车辆{vid}: {status}")

    def on_vehicle_double_click(self, event):
        selection = self.vehicle_listbox.curselection()
        if selection:
            item = self.vehicle_listbox.get(selection[0])
            if item.startswith("车辆"):
                try:
                    vid = int(item.split(":")[0][2:])
                    self.center_on_vehicle(vid)
                except ValueError:
                    pass

    def center_on_vehicle(self, vid):
        start = next((s for s in self.start_positions if s['id'] == vid), None)
        goal = next((g for g in self.goal_positions if g['id'] == vid), None)
        
        if start or goal:
            point = start or goal
            center_x = point['x'] * self.cell_size + self.cell_size / 2
            center_y = point['y'] * self.cell_size + self.cell_size / 2
            
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
            
            if canvas_width > 0 and canvas_height > 0:
                self.canvas.xview_moveto((center_x - canvas_width/2) / (self.cols * self.cell_size))
                self.canvas.yview_moveto((center_y - canvas_height/2) / (self.rows * self.cell_size))

    # 拖拽功能的基础实现
    def start_drag(self, canvas_x, canvas_y):
        # 查找最近的点位
        closest_point = None
        min_distance = float('inf')
        
        for start in self.start_positions:
            px = start["x"] * self.cell_size + self.cell_size / 2
            py = start["y"] * self.cell_size + self.cell_size / 2
            distance = math.sqrt((canvas_x - px)**2 + (canvas_y - py)**2)
            if distance < min_distance and distance < self.cell_size:
                min_distance = distance
                closest_point = ('start', start)
        
        for goal in self.goal_positions:
            px = goal["x"] * self.cell_size + self.cell_size / 2
            py = goal["y"] * self.cell_size + self.cell_size / 2
            distance = math.sqrt((canvas_x - px)**2 + (canvas_y - py)**2)
            if distance < min_distance and distance < self.cell_size:
                min_distance = distance
                closest_point = ('goal', goal)
        
        if closest_point:
            self.dragging_point = closest_point
            point_type, point = closest_point
            px = point["x"] * self.cell_size + self.cell_size / 2
            py = point["y"] * self.cell_size + self.cell_size / 2
            self.drag_offset = (canvas_x - px, canvas_y - py)

    def update_drag(self, canvas_x, canvas_y):
        if not self.dragging_point:
            return
        
        new_x = canvas_x - self.drag_offset[0]
        new_y = canvas_y - self.drag_offset[1]
        new_col = int(new_x // self.cell_size)
        new_row = int(new_y // self.cell_size)
        
        if self.is_valid_cell(new_row, new_col) and self.grid[new_row, new_col] == 0:
            point_type, point = self.dragging_point
            
            point["x"] = new_col
            point["y"] = new_row
            
            vid = point["id"]
            if vid in self.vehicle_pairs:
                if point_type == 'start':
                    self.vehicle_pairs[vid][0] = point
                else:
                    self.vehicle_pairs[vid][1] = point
            
            self.draw_map()

    def end_drag(self):
        self.dragging_point = None
        self.drag_offset = (0, 0)
        self.update_vehicle_list()

    def set_status(self, message):
        self.status_label.config(text=message)


def main():
    app = CBSMapEditor()
    app.mainloop()


if __name__ == '__main__':
    main()