#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lifelong 路口地图编辑器（传送点版）
--------------------------------
改动要点：
1) 起点/终点改为“传送点” teleport_points（进入/离开路口的传送点）
2) 缩放固定：用逻辑缩放（改 cell_size），不再用 Canvas.scale，重绘不会丢失缩放

JSON Schema（保存）
{
  "schema_version": 3,
  "map_info": {"name": "...", "width": W, "height": H, "type":"grid", "resolution":1.0, "allow_diagonal": true},
  "obstacles": [{"x":int,"y":int}, ...],
  "teleport_points": [{"id":int, "x":int, "y":int, "name":"P0"}, ...],
  // 兼容字段（可用于旧流程，非必须）：
  "agents": [],
  "start_positions": [],
  "goal_positions": []
}
"""
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import json, os, math, random
from dataclasses import dataclass

SCHEMA_VERSION = 3

@dataclass(frozen=True)
class Node:
    x: int
    y: int

class MapEditor(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Lifelong 路口地图编辑器（传送点）")
        self.geometry("1100x760")

        # 地图参数
        self.rows = 60
        self.cols = 60
        self.cell_size = 16   # 逻辑缩放：滚轮只改这个数
        self.cell_min = 8
        self.cell_max = 48

        # 地图数据
        self.grid = np.zeros((self.rows, self.cols), dtype=np.int8)  # 0=通行,1=障碍
        self.teleports = []   # [{'id':int,'x':int,'y':int,'name':str}]
        self.next_tp_id = 0

        # 状态
        self.current_tool = "obstacle"  # obstacle / erase / teleport / delete
        self.brush_size = 1
        self.is_drawing = False
        self.last_cell = None

        # UI
        self._create_ui()
        self._init_map()

    # ---------- UI ----------
    def _create_ui(self):
        main = tk.Frame(self); main.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        left = tk.Frame(main, width=280); left.pack(side=tk.LEFT, fill=tk.Y); left.pack_propagate(False)
        right = tk.Frame(main); right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        self._create_controls(left); self._create_canvas(right)

    def _create_controls(self, parent):
        # 地图设置
        f = tk.LabelFrame(parent, text="地图设置", padx=6, pady=6); f.pack(fill=tk.X, padx=4, pady=6)
        tk.Label(f, text="宽度:").grid(row=0, column=0, sticky=tk.W)
        self.width_entry = tk.Entry(f, width=8); self.width_entry.insert(0, str(self.cols)); self.width_entry.grid(row=0, column=1, padx=2)
        tk.Label(f, text="高度:").grid(row=1, column=0, sticky=tk.W)
        self.height_entry = tk.Entry(f, width=8); self.height_entry.insert(0, str(self.rows)); self.height_entry.grid(row=1, column=1, padx=2)
        tk.Button(f, text="调整大小", command=self.resize_map).grid(row=2, column=0, columnspan=2, pady=4)

        # 工具
        tf = tk.LabelFrame(parent, text="绘图工具", padx=6, pady=6); tf.pack(fill=tk.X, padx=4, pady=6)
        self.tool_var = tk.StringVar(value="obstacle")
        for text, val in [("绘制障碍物","obstacle"),("擦除障碍物","erase"),("放置传送点","teleport"),("删除点位","delete")]:
            tk.Radiobutton(tf, text=text, value=val, variable=self.tool_var, command=self.update_tool).pack(anchor=tk.W)
        b = tk.Frame(tf); b.pack(fill=tk.X, pady=8)
        tk.Label(b, text="画笔大小:").pack(side=tk.LEFT)
        self.brush_scale = tk.Scale(b, from_=1, to=5, orient=tk.HORIZONTAL,
                                    command=lambda v: setattr(self, 'brush_size', int(v)))
        self.brush_scale.set(1); self.brush_scale.pack(side=tk.RIGHT, fill=tk.X, expand=True)

        # 传送点管理
        pf = tk.LabelFrame(parent, text="传送点", padx=6, pady=6); pf.pack(fill=tk.X, padx=4, pady=6)
        self.tp_list = tk.Listbox(pf, height=8); self.tp_list.pack(fill=tk.X, pady=4)
        tk.Button(pf, text="随机放置若干传送点", command=self.place_random_portals).pack(fill=tk.X, pady=2)

        # 文件操作
        ff = tk.LabelFrame(parent, text="文件操作", padx=6, pady=6); ff.pack(fill=tk.X, padx=4, pady=6)
        tk.Label(ff, text="地图名称:").pack(anchor=tk.W)
        self.name_entry = tk.Entry(ff); self.name_entry.insert(0, "portals_map"); self.name_entry.pack(fill=tk.X, pady=2)
        tk.Button(ff, text="保存地图 (JSON)", command=self.save_map, bg="#22aa22", fg="white").pack(fill=tk.X, pady=2)
        tk.Button(ff, text="加载地图 (JSON)", command=self.load_map, bg="#2277ee", fg="white").pack(fill=tk.X, pady=2)
        tk.Button(ff, text="清空地图", command=self.clear_map, bg="#cc4444", fg="white").pack(fill=tk.X, pady=2)

        # 状态栏
        self.status_label = tk.Label(parent, text="就绪", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status_label.pack(side=tk.BOTTOM, fill=tk.X)

    def _create_canvas(self, parent):
        self.canvas = tk.Canvas(parent, bg="white")
        hbar = ttk.Scrollbar(parent, orient=tk.HORIZONTAL, command=self.canvas.xview)
        vbar = ttk.Scrollbar(parent, orient=tk.VERTICAL, command=self.canvas.yview)
        hbar.pack(side=tk.BOTTOM, fill=tk.X); vbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.canvas.configure(xscrollcommand=hbar.set, yscrollcommand=vbar.set)

        # 事件
        # 逻辑缩放：滚轮改变 cell_size，不用 Canvas.scale（避免重绘清零）
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Button-4>", self.on_wheel)  # Linux
        self.canvas.bind("<Button-5>", self.on_wheel)
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<B1-Motion>", self.on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_release)
        self.canvas.bind("<Button-3>", self.on_canvas_right_click)

    # ---------- 绘制 ----------
    def _init_map(self):
        self.draw_map(); self.set_status("地图已初始化")

    def draw_map(self):
        self.canvas.delete("all")
        cw, ch = self.cols * self.cell_size, self.rows * self.cell_size
        self.canvas.configure(scrollregion=(0,0,cw,ch))
        # 网格
        for i in range(self.cols+1):
            x = i*self.cell_size; self.canvas.create_line(x,0,x,ch, fill="lightgray", width=1)
        for i in range(self.rows+1):
            y = i*self.cell_size; self.canvas.create_line(0,y,cw,y, fill="lightgray", width=1)
        # 障碍
        for r in range(self.rows):
            for c in range(self.cols):
                if self.grid[r,c] == 1:
                    x1=c*self.cell_size; y1=r*self.cell_size; x2=x1+self.cell_size; y2=y1+self.cell_size
                    self.canvas.create_rectangle(x1,y1,x2,y2, fill="black", outline="gray", tags=f"ob_{r}_{c}")
        # 传送点
        for tp in self.teleports:
            self.draw_teleport(tp)
        self.update_tp_list()

    def draw_teleport(self, tp):
        cx = tp["x"]*self.cell_size + self.cell_size/2
        cy = tp["y"]*self.cell_size + self.cell_size/2
        r = self.cell_size*0.35
        # 蓝紫色圆点 + 标签
        self.canvas.create_oval(cx-r,cy-r,cx+r,cy+r, fill="#6a5acd", outline="#3726d3", width=2, tags=f"tp_{tp['id']}")
        self.canvas.create_text(cx,cy, text=tp.get("name", f"P{tp['id']}"), fill="white", font=("Arial",8,"bold"),
                                tags=f"tpt_{tp['id']}")

    # ---------- 交互 ----------
    def on_wheel(self, event):
        # 鼠标滚轮：逻辑缩放（改 cell_size）
        direction = 1
        delta = getattr(event, 'delta', 0)
        num = getattr(event, 'num', 0)
        if delta > 0 or num == 4: direction = 1
        elif delta < 0 or num == 5: direction = -1
        factor = 1.1 if direction > 0 else 1/1.1
        new_size = int(self.cell_size * factor)
        new_size = max(self.cell_min, min(self.cell_max, new_size))
        if new_size != self.cell_size:
            # 记住当前视图中心坐标（逻辑坐标），重绘后滚动到近似位置
            x_center = self.canvas.canvasx(self.canvas.winfo_width()/2)
            y_center = self.canvas.canvasy(self.canvas.winfo_height()/2)
            grid_c = (x_center / self.cell_size, y_center / self.cell_size)
            self.cell_size = new_size
            self.draw_map()
            # 复位视图中心到原网格坐标
            x_new = grid_c[0] * self.cell_size - self.canvas.winfo_width()/2
            y_new = grid_c[1] * self.cell_size - self.canvas.winfo_height()/2
            self.canvas.xview_moveto(max(0, x_new) / max(1, (self.cols*self.cell_size)))
            self.canvas.yview_moveto(max(0, y_new) / max(1, (self.rows*self.cell_size)))

    def on_canvas_click(self, event):
        col = int(self.canvas.canvasx(event.x)//self.cell_size)
        row = int(self.canvas.canvasy(event.y)//self.cell_size)
        if 0 <= col < self.cols and 0 <= row < self.rows:
            self.apply_tool(row,col); self.is_drawing=True; self.last_cell=(row,col)

    def on_canvas_drag(self, event):
        if not self.is_drawing or self.current_tool not in ("obstacle","erase"): return
        col = int(self.canvas.canvasx(event.x)//self.cell_size)
        row = int(self.canvas.canvasy(event.y)//self.cell_size)
        if 0 <= col < self.cols and 0 <= row < self.rows:
            if (row,col) != self.last_cell:
                self.apply_tool(row,col); self.last_cell=(row,col)

    def on_canvas_release(self, event):
        self.is_drawing=False; self.last_cell=None

    def on_canvas_right_click(self, event):
        col = int(self.canvas.canvasx(event.x)//self.cell_size)
        row = int(self.canvas.canvasy(event.y)//self.cell_size)
        if 0 <= col < self.cols and 0 <= row < self.rows:
            self.delete_at_position(row,col)

    # ---------- 工具逻辑 ----------
    def update_tool(self):
        self.current_tool = self.tool_var.get(); self.set_status(f"当前工具: {self.current_tool}")

    def apply_tool(self, row, col):
        if self.current_tool == "obstacle": self.paint_obstacle(row,col)
        elif self.current_tool == "erase":  self.erase_obstacle(row,col)
        elif self.current_tool == "teleport": self.place_teleport(row,col)
        elif self.current_tool == "delete": self.delete_at_position(row,col)

    def paint_obstacle(self, cr, cc):
        for dr in range(-self.brush_size+1, self.brush_size):
            for dc in range(-self.brush_size+1, self.brush_size):
                r, c = cr+dr, cc+dc
                if 0 <= r < self.rows and 0 <= c < self.cols and (dr*dr+dc*dc <= (self.brush_size-0.5)**2):
                    # 删除该位置的传送点
                    self.teleports = [tp for tp in self.teleports if not (tp['x']==c and tp['y']==r)]
                    self.grid[r,c] = 1
        self.draw_map()

    def erase_obstacle(self, cr, cc):
        for dr in range(-self.brush_size+1, self.brush_size):
            for dc in range(-self.brush_size+1, self.brush_size):
                r, c = cr+dr, cc+dc
                if 0 <= r < self.rows and 0 <= c < self.cols and (dr*dr+dc*dc <= (self.brush_size-0.5)**2):
                    self.grid[r,c] = 0
        self.draw_map()

    def place_teleport(self, row, col):
        if self.grid[row,col] == 1:
            self.set_status("不能在障碍上放传送点"); return
        # 如果已有传送点则忽略（或移动？这里选择覆盖：先删再加）
        self.teleports = [tp for tp in self.teleports if not (tp['x']==col and tp['y']==row)]
        tp = {"id": self.next_tp_id, "x": col, "y": row, "name": f"P{self.next_tp_id}"}
        self.next_tp_id += 1
        self.teleports.append(tp)
        self.draw_map(); self.set_status(f"已放置传送点 {tp['name']}")

    def delete_at_position(self, row, col):
        # 删除障碍或传送点；优先删传送点
        before_tp = len(self.teleports)
        self.teleports = [tp for tp in self.teleports if not (tp['x']==col and tp['y']==row)]
        if len(self.teleports) != before_tp:
            self.draw_map(); self.set_status("已删除传送点")
            return
        # 否则擦除障碍
        self.grid[row,col] = 0
        self.draw_map(); self.set_status("已删除障碍/点位")

    def update_tp_list(self):
        self.tp_list.delete(0, tk.END)
        for tp in sorted(self.teleports, key=lambda t:t['id']):
            self.tp_list.insert(tk.END, f"{tp.get('name',f'P{tp['id']}')} @ ({tp['x']},{tp['y']})")

    def place_random_portals(self, k: int = 8, min_dist: int = 5):
        free = [(x,y) for y in range(self.rows) for x in range(self.cols) if self.grid[y,x]==0]
        used = {(tp['x'],tp['y']) for tp in self.teleports}
        tries = 0
        while k > 0 and tries < 20000 and free:
            x,y = random.choice(free); tries += 1
            if (x,y) in used: continue
            if all(abs(x-ux)+abs(y-uy) >= min_dist for ux,uy in used):
                tp = {"id": self.next_tp_id, "x": x, "y": y, "name": f"P{self.next_tp_id}"}
                self.teleports.append(tp); self.next_tp_id += 1
                used.add((x,y)); k -= 1
        self.draw_map(); self.set_status("已随机放置若干传送点")

    # ---------- 尺寸 / 生成 ----------
    def resize_map(self):
        try:
            new_cols = int(self.width_entry.get()); new_rows = int(self.height_entry.get())
            if new_cols<=0 or new_rows<=0: messagebox.showerror("错误","尺寸必须大于0"); return
            new_grid = np.zeros((new_rows,new_cols), dtype=np.int8)
            mr, mc = min(self.rows,new_rows), min(self.cols,new_cols)
            new_grid[:mr,:mc] = self.grid[:mr,:mc]
            # 过滤越界传送点
            self.teleports = [tp for tp in self.teleports if tp['x']<new_cols and tp['y']<new_rows]
            self.grid = new_grid; self.rows=new_rows; self.cols=new_cols
            self.draw_map(); self.set_status(f"尺寸已调整为 {new_cols}×{new_rows}")
        except ValueError:
            messagebox.showerror("错误","请输入有效数字")

    def clear_map(self):
        if messagebox.askyesno("确认","确定要清空地图吗？"):
            self.grid = np.zeros((self.rows,self.cols), dtype=np.int8)
            self.teleports = []; self.next_tp_id = 0
            self.draw_map(); self.set_status("地图已清空")

    # ---------- 保存 / 加载 ----------
    def _collect_obstacles(self):
        obs=[]
        for r in range(self.rows):
            for c in range(self.cols):
                if self.grid[r,c]==1: obs.append({"x":c,"y":r})
        return obs

    def save_map(self):
        name = self.name_entry.get().strip() or "portals_map"
        obstacles = self._collect_obstacles()
        # 兼容字段留空（agents/start/goal）
        data = {
            "schema_version": SCHEMA_VERSION,
            "map_info": {
                "name": name,
                "width": self.cols,
                "height": self.rows,
                "type": "grid",
                "resolution": 1.0,
                "allow_diagonal": True
            },
            "obstacles": obstacles,
            "teleport_points": [
                {"id": int(tp["id"]), "x": int(tp["x"]), "y": int(tp["y"]), "name": tp.get("name", f"P{tp['id']}")}
                for tp in self.teleports
            ],
            "agents": [],
            "start_positions": [],
            "goal_positions": []
        }
        fname = f"{name}.json"
        with open(fname,'w',encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        messagebox.showinfo("成功", f"地图已保存为 {fname}\n障碍物: {len(obstacles)}\n传送点: {len(self.teleports)}")
        self.set_status(f"地图已保存: {fname}")

    def load_map(self):
        fname = filedialog.askopenfilename(title="选择地图文件", filetypes=[("JSON文件","*.json"),("所有文件","*.*")])
        if not fname: return
        try:
            with open(fname,'r',encoding='utf-8') as f: data = json.load(f)
            info = data.get('map_info', {})
            self.cols = int(info.get('width', self.cols)); self.rows = int(info.get('height', self.rows))
            # 更新 UI
            self.width_entry.delete(0,tk.END); self.width_entry.insert(0,str(self.cols))
            self.height_entry.delete(0,tk.END); self.height_entry.insert(0,str(self.rows))
            # 网格
            self.grid = np.zeros((self.rows,self.cols), dtype=np.int8)
            for ob in data.get('obstacles', []):
                x,y = int(ob['x']), int(ob['y'])
                if 0<=x<self.cols and 0<=y<self.rows: self.grid[y,x]=1
            # 传送点优先
            self.teleports = []
            if 'teleport_points' in data and data['teleport_points']:
                for p in data['teleport_points']:
                    x = int(p.get('x')); y = int(p.get('y'))
                    if 0<=x<self.cols and 0<=y<self.rows and self.grid[y,x]==0:
                        self.teleports.append({"id": int(p.get('id', len(self.teleports))),
                                               "x": x, "y": y, "name": str(p.get('name', f"P{p.get('id', len(self.teleports))}"))})
            else:
                # 兼容旧 schema：把 agents 或 start/goal 组装成去重的传送点
                pts = set()
                for a in data.get('agents', []):
                    sx=int(a['start']['x']); sy=int(a['start']['y']); gx=int(a['goal']['x']); gy=int(a['goal']['y'])
                    if 0<=sx<self.cols and 0<=sy<self.rows and self.grid[sy,sx]==0: pts.add((sx,sy))
                    if 0<=gx<self.cols and 0<=gy<self.rows and self.grid[gy,gx]==0: pts.add((gx,gy))
                for s in data.get('start_positions', []):
                    sx=int(s['x']); sy=int(s['y'])
                    if 0<=sx<self.cols and 0<=sy<self.rows and self.grid[sy,sx]==0: pts.add((sx,sy))
                for g in data.get('goal_positions', []):
                    gx=int(g['x']); gy=int(g['y'])
                    if 0<=gx<self.cols and 0<=gy<self.rows and self.grid[gy,gx]==0: pts.add((gx,gy))
                for i,(x,y) in enumerate(sorted(pts)):
                    self.teleports.append({"id": i, "x": x, "y": y, "name": f"P{i}"})
            self.next_tp_id = (max([tp['id'] for tp in self.teleports])+1) if self.teleports else 0
            # 重绘
            self.draw_map()
            # 名称
            map_name = os.path.basename(fname).replace('.json','')
            self.name_entry.delete(0,tk.END); self.name_entry.insert(0,map_name)
            self.set_status(f"已加载地图: {fname}")
        except Exception as e:
            messagebox.showerror("错误", f"加载失败: {e}")

    # ---------- 辅助 ----------
    def set_status(self, msg):
        self.status_label.config(text=msg)

def main():
    app = MapEditor()
    app.mainloop()

if __name__ == '__main__':
    main()
