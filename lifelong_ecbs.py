#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lifelong-ECBS (PureECBS-aligned) - Enhanced Visualization
只修改可视化部分，其他保持不变
"""

import json, heapq, time, argparse, random
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Any

# 仅使用 PureECBS 暴露的接口
from PureECBS import (
    EfficientSIPPSpaceTimeMap,
    VHybridSIPPPlanner,
    TheoreticallyCorrectECBS,
    Agent, Node, VehicleState,
    PlanningMode
)

# 可视化（可选）
try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.animation import FuncAnimation
    import numpy as np
    from visualize import AdvancedVisualizer  # 使用高级可视化器
    HAS_VIZ = True
except Exception:
    HAS_VIZ = False
    AdvancedVisualizer = None

# =========================== Config & Basics ===========================

@dataclass
class Config:
    # 这些值仅作为默认；实际以命令行传入为准 —— 不在代码内改动参数
    w: float = 1.5
    eps_ll: float = 1.0
    time_limit: float = 5.0

    sim_end: float = 180.0
    spawn_initial: Optional[int] = None       # None=所有 portals
    spawn_interval: float = 0.2               # 首轮 spawn 抖动
    target_total_vehicles: int = 50           # 总进场目标（含补车）
    respawn_delay: float = 0.01               # 到达后补车延迟

    seed: int = 0
    animate: bool = False
    playback: float = 1.0


@dataclass(order=True)
class Event:
    time: float
    event_type: str = field(compare=False)  # 'spawn' | 'arrival' | 'plan'
    data: Dict[str, Any] = field(default_factory=dict, compare=False)


@dataclass
class Portal:
    id: int
    x: int
    y: int
    theta: float = 0.0


class GridMap:
    """0 通行 / 1 障碍；仅作为静态输入传给 PureECBS 的 ST 地图。"""
    def __init__(self, grid: List[List[int]], resolution: float = 1.0):
        self.grid = grid
        self.H = len(grid)
        self.W = len(grid[0]) if self.H > 0 else 0
        self.resolution = resolution

    def to_st_map(self) -> EfficientSIPPSpaceTimeMap:
        st = EfficientSIPPSpaceTimeMap(self.W, self.H, resolution=self.resolution)
        for y in range(self.H):
            for x in range(self.W):
                if self.grid[y][x] == 1:
                    st.add_static_obstacle(float(x), float(y))
        return st


def load_map_from_json(path: str) -> Tuple[GridMap, List[Portal]]:
    print(f"📁 加载地图: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # grid
    if "grid" in data:
        grid = data["grid"]
        resolution = float(data.get("resolution", 1.0))
    else:
        info = data.get("map_info", {})
        resolution = float(info.get("resolution", 1.0))
        W = int(data.get("width", info.get("width", 100)))
        H = int(data.get("height", info.get("height", 100)))
        grid = [[0 for _ in range(W)] for _ in range(H)]
        for obs in data.get("obstacles", []):
            x, y = int(obs["x"]), int(obs["y"])
            if 0 <= x < W and 0 <= y < H:
                grid[y][x] = 1

    gm = GridMap(grid, resolution=resolution)

    # portals
    portals: List[Portal] = []
    if "teleport_points" in data and data["teleport_points"]:
        for tp in data["teleport_points"]:
            portals.append(Portal(int(tp["id"]), int(tp["x"]), int(tp["y"]), float(tp.get("theta", 0.0))))
    elif "portals" in data and data["portals"]:
        for p in data["portals"]:
            portals.append(Portal(int(p["id"]), int(p["x"]), int(p["y"]), float(p.get("theta", 0.0))))
    else:
        # 兜底：starts/goals 中的坐标
        seen = set()
        for key in ("starts", "goals"):
            for it in data.get(key, []):
                if isinstance(it, dict) and "x" in it and "y" in it:
                    seen.add((int(it["x"]), int(it["y"])))
        for i, (x, y) in enumerate(sorted(seen)):
            portals.append(Portal(i, x, y, 0.0))

    print(f"✅ 地图尺寸: {gm.W}x{gm.H}, portals: {len(portals)}, resolution: {gm.resolution}")
    return gm, portals


# =========================== Enhanced Lifelong (可视化增强版) ===========================

class Lifelong:
    """
    只做三件事：
      1) spawn：首轮 + 到达后同入口补车
      2) arrival：统计并触发一次 plan
      3) plan：把当前活跃车辆一次性交给 PureECBS.solve(...)
    
    ✅ 增强可视化：使用AdvancedVisualizer，增强车辆进入/离场反馈
    """

    def __init__(self, grid_map: GridMap, portals: List[Portal], cfg: Config):
        self.cfg = cfg
        self.grid_map = grid_map
        self.portals = portals

        # 纯粹的时空图 + 低层 + ECBS（按传入参数）
        self.st_map = grid_map.to_st_map()
        self.lowlevel = VHybridSIPPPlanner(self.st_map, planning_mode=PlanningMode.ECBS, eps_ll=cfg.eps_ll)
        self.ecbs = TheoreticallyCorrectECBS(w=cfg.w, eps_ll=cfg.eps_ll)

        # 事件
        self.clock: float = 0.0
        self.q: List[Event] = []

        # 活跃集与解
        self.next_id: int = 0
        self.active: Dict[int, Dict[str, Any]] = {}          # aid -> {start:(x,y), goal:(x,y), portal:int}
        self.trajs: Dict[int, List[VehicleState]] = {}        # aid -> [VehicleState]（局部 t 从 0）
        self.plan_epoch: float = 0.0                          # 最近一次计划对应的"世界时刻"
        self.plan_seq: int = 0                                # 规划世代；到达事件按世代验证
        self.first_planned: bool = False

        # 统计
        self.total_spawned: int = 0
        self.total_arrived: int = 0

        # ✅ 增强可视化系统
        self._viz = AdvancedVisualizer(figsize=(16, 12)) if HAS_VIZ and AdvancedVisualizer else None
        
        # ✅ 新的可视化数据结构
        self._animation_frames: List[Dict[str, Any]] = []     # 完整的帧数据
        self._hud_events: List[Tuple[float, str, str]] = []   # (时间, 事件, 类型)
        self._vehicle_states: Dict[int, Dict[str, Any]] = {}  # 车辆状态跟踪
        self._portal_activities: Dict[int, List[Tuple[float, str, int]]] = {}  # Portal活动记录

        # 可视化配置
        self._frame_interval = 0.1  # 帧间隔
        self._event_display_duration = 3.0  # 事件显示持续时间
        self._mp4_quality = 'high'  # MP4质量设置

        random.seed(cfg.seed)

    # ================================ 原有核心逻辑保持不变 ================================

    def schedule_initial_spawns(self):
        n0 = self.cfg.spawn_initial if self.cfg.spawn_initial is not None else len(self.portals)
        n0 = max(0, min(n0, len(self.portals)))
        print(f"🚦 首轮计划进场: {n0} 辆")
        last_t = 0.0
        for i, p in enumerate(self.portals[:n0]):
            t = i * self.cfg.spawn_interval
            last_t = t
            heapq.heappush(self.q, Event(time=t, event_type="spawn", data={"portal_id": p.id}))
        heapq.heappush(self.q, Event(time=last_t + 1e-3, event_type="plan"))

    def run_until(self, t_end: float):
        while self.q and self.clock <= t_end:
            ev = heapq.heappop(self.q)
            if ev.time > t_end:
                break
            self.clock = ev.time

            if ev.event_type == "spawn":
                self._on_spawn(ev.data["portal_id"])
            elif ev.event_type == "arrival":
                self._on_arrival(ev.data)
            elif ev.event_type == "plan":
                self._plan_once()

        if not self.first_planned and self.active:
            self._plan_once()

        # ✅ 最终记录帧
        if HAS_VIZ and self.cfg.animate:
            self._record_current_frame()

    def _on_spawn(self, portal_id: int):
        if self.total_spawned >= self.cfg.target_total_vehicles:
            return
        p = self._get_portal(portal_id)
        if p is None:
            return

        cands = [q for q in self.portals if q.id != portal_id]
        if not cands:
            return
        g = random.choice(cands)

        aid = self.next_id
        self.next_id += 1

        self.active[aid] = {"start": (p.x, p.y), "goal": (g.x, g.y), "portal": portal_id}
        self.total_spawned += 1
        
        # ✅ 记录车辆状态
        self._vehicle_states[aid] = {
            "status": "spawned",
            "spawn_time": self.clock,
            "portal": portal_id,
            "start": (p.x, p.y),
            "goal": (g.x, g.y)
        }
        
        print(f"➕ 进场 Agent {aid}: {(p.x, p.y)} → {(g.x, g.y)} (t={self.clock:.3f}s)")
        
        # ✅ 增强HUD事件
        self._add_hud_event(f"🚗 Agent {aid} 从Portal {portal_id}进场", "spawn")
        self._add_portal_activity(portal_id, self.clock, "spawn", aid)

    def _on_arrival(self, data: Dict[str, Any]):
        aid = int(data["agent_id"])
        gen = int(data["gen"])
        if gen != self.plan_seq:
            return
        if aid not in self.active:
            return

        portal_id = int(self.active[aid]["portal"])
        
        # ✅ 更新车辆状态
        if aid in self._vehicle_states:
            self._vehicle_states[aid]["status"] = "arrived"
            self._vehicle_states[aid]["arrival_time"] = self.clock
            travel_time = self.clock - self._vehicle_states[aid]["spawn_time"]
            self._vehicle_states[aid]["travel_time"] = travel_time
        
        del self.active[aid]
        self.trajs.pop(aid, None)
        self.total_arrived += 1
        
        print(f"🏁 到达 Agent {aid} (t={self.clock:.3f}s) | 世代#{gen}")
        
        # ✅ 增强HUD事件
        travel_time = self._vehicle_states.get(aid, {}).get("travel_time", 0)
        self._add_hud_event(f"🏁 Agent {aid} 到达离场 (用时{travel_time:.1f}s)", "arrival")
        self._add_portal_activity(portal_id, self.clock, "arrival", aid)

        # 补车逻辑
        if self.total_spawned < self.cfg.target_total_vehicles:
            heapq.heappush(self.q, Event(time=self.clock + self.cfg.respawn_delay,
                                         event_type="spawn", data={"portal_id": portal_id}))
        heapq.heappush(self.q, Event(time=self.clock + self.cfg.respawn_delay + 1e-4, event_type="plan"))

    def _plan_once(self):
        if not self.active:
            return

        # 将"此刻位置"离散到格点作为 start
        agents: List[Agent] = []
        for aid, info in sorted(self.active.items()):
            sx, sy = self._current_grid_pos(aid, info)
            gx, gy = info["goal"]
            agents.append(Agent(start=Node(int(sx), int(sy)), goal=Node(int(gx), int(gy)), id=aid))

        print(f"\n🧠 ECBS 求解（一次性）@ t={self.clock:.3f}s, 活跃={len(agents)}")
        t0 = time.time()
        result = self.ecbs.solve(
            agents,
            self.lowlevel,
            w=self.cfg.w,
            eps_ll=self.cfg.eps_ll,
            time_limit=self.cfg.time_limit
        )
        dt = time.time() - t0

        if not result or not result.get("success", False):
            print(f"❌ ECBS 失败或超时（{dt:.2f}s）— 保持旧解（若有）")
            return

        sol: Dict[int, List[VehicleState]] = result["solution"]
        self.trajs = {aid: traj for aid, traj in sol.items() if traj}
        self.plan_epoch = self.clock
        self.plan_seq += 1
        self.first_planned = True

        # ✅ 更新车辆状态
        for aid in self.trajs:
            if aid in self._vehicle_states:
                self._vehicle_states[aid]["status"] = "planned"
                self._vehicle_states[aid]["plan_time"] = self.clock

        # 安排到达事件
        for aid, traj in self.trajs.items():
            if not traj:
                continue
            t_arr_local = float(traj[-1].t)
            heapq.heappush(self.q, Event(
                time=self.clock + t_arr_local,
                event_type="arrival",
                data={"agent_id": aid, "gen": self.plan_seq}
            ))

        print(f"✅ ECBS 成功: 规划{len(self.trajs)}车，用时{dt:.2f}s | 世代#{self.plan_seq}\n")

        # ✅ 增强HUD事件
        self._add_hud_event(f"🧠 重规划完成 世代#{self.plan_seq} ({len(self.trajs)}车)", "planning")
        
        # ✅ 记录规划期间的帧序列
        if HAS_VIZ and self.cfg.animate:
            self._generate_planning_frames()

    # ================================ 原有工具方法保持不变 ================================

    def _current_grid_pos(self, aid: int, info: Dict[str, Any]) -> Tuple[int, int]:
        if aid not in self.trajs:
            return info["start"]
        traj = self.trajs[aid]
        local_t = max(0.0, self.clock - self.plan_epoch)
        if local_t >= traj[-1].t:
            return int(round(traj[-1].x)), int(round(traj[-1].y))
        i = 0
        while i + 1 < len(traj) and traj[i + 1].t < local_t:
            i += 1
        a, b = traj[i], traj[i + 1]
        if b.t <= a.t:
            return int(round(a.x)), int(round(a.y))
        alpha = (local_t - a.t) / (b.t - a.t)
        x = a.x + alpha * (b.x - a.x)
        y = a.y + alpha * (b.y - a.y)
        return int(round(x)), int(round(y))

    def _get_portal(self, pid: int) -> Optional[Portal]:
        for p in self.portals:
            if p.id == pid:
                return p
        return None

    def report(self):
        print("\n================= Lifelong 报告 =================")
        print(f"  仿真时长上限: {self.cfg.sim_end:.1f}s")
        print(f"  规划世代:     #{self.plan_seq}")
        print(f"  累计进场:     {self.total_spawned} / 目标 {self.cfg.target_total_vehicles}")
        print(f"  累计到达:     {self.total_arrived}")
        print(f"  当前活动:     {len(self.active)}")
        print("=================================================\n")

    # ================================ ✅ 全新增强可视化系统 ================================

    def _add_hud_event(self, message: str, event_type: str = "info"):
        """添加HUD事件"""
        self._hud_events.append((self.clock, message, event_type))
        # 清理过期事件
        current_time = self.clock
        self._hud_events = [
            (t, msg, typ) for (t, msg, typ) in self._hud_events 
            if current_time - t <= self._event_display_duration * 2
        ]

    def _add_portal_activity(self, portal_id: int, time: float, activity: str, agent_id: int):
        """记录Portal活动"""
        if portal_id not in self._portal_activities:
            self._portal_activities[portal_id] = []
        self._portal_activities[portal_id].append((time, activity, agent_id))

    def _record_current_frame(self):
        """记录当前帧状态"""
        if not HAS_VIZ:
            return
            
        frame_data = {
            "time": self.clock,
            "vehicles": {},
            "portals": {},
            "statistics": {
                "active_count": len(self.active),
                "total_spawned": self.total_spawned,
                "total_arrived": self.total_arrived,
                "plan_generation": self.plan_seq
            },
            "recent_events": self._get_recent_events()
        }
        
        # 记录车辆位置和状态
        for aid in self.active:
            if aid in self.trajs:
                traj = self.trajs[aid]
                local_t = max(0.0, self.clock - self.plan_epoch)
                pose = self._interpolate_pose(traj, local_t)
                if pose is not None:
                    x, y, theta = pose
                    frame_data["vehicles"][aid] = {
                        "position": (x, y),
                        "heading": theta,
                        "status": self._vehicle_states.get(aid, {}).get("status", "active"),
                        "trajectory": traj,  # 完整轨迹
                        "start": self.active[aid]["start"],
                        "goal": self.active[aid]["goal"]
                    }
        
        # 记录Portal状态
        for portal in self.portals:
            recent_activities = [
                (t, act, aid) for (t, act, aid) in self._portal_activities.get(portal.id, [])
                if self.clock - t <= 5.0  # 最近5秒的活动
            ]
            frame_data["portals"][portal.id] = {
                "position": (portal.x, portal.y),
                "recent_activities": recent_activities
            }
        
        self._animation_frames.append(frame_data)

    def _generate_planning_frames(self):
        """生成规划期间的详细帧序列"""
        if not HAS_VIZ or not self.trajs:
            return
            
        # 确定时间范围
        max_traj_time = max(traj[-1].t for traj in self.trajs.values() if traj)
        end_time = self.clock + max_traj_time
        
        # 生成帧序列
        current_time = self.clock
        while current_time <= end_time:
            self.clock = current_time  # 临时设置时间
            self._record_current_frame()
            current_time += self._frame_interval
        
        # 恢复原始时间
        self.clock = self.plan_epoch

    def _get_recent_events(self, window: float = 3.0) -> List[Tuple[float, str, str]]:
        """获取最近的事件"""
        current_time = self.clock
        return [
            (t, msg, typ) for (t, msg, typ) in self._hud_events
            if current_time - t <= window
        ]

    def _interpolate_pose(self, traj: List[VehicleState], t_local: float) -> Optional[Tuple[float, float, float]]:
        """轨迹插值 - 返回(x, y, theta)"""
        if not traj:
            return None
        if t_local <= traj[0].t:
            s = traj[0]
            return (s.x, s.y, s.theta)
        if t_local >= traj[-1].t:
            s = traj[-1]
            return (s.x, s.y, s.theta)
        
        # 二分查找
        for i in range(len(traj) - 1):
            if traj[i].t <= t_local <= traj[i + 1].t:
                a, b = traj[i], traj[i + 1]
                dt = (t_local - a.t) / max(1e-9, (b.t - a.t))
                x = a.x + dt * (b.x - a.x)
                y = a.y + dt * (b.y - a.y)
                theta = a.theta + dt * (b.theta - a.theta)
                return (x, y, theta)
        
        return None

    def animate(self):
        """✅ 增强版动画播放 - 使用AdvancedVisualizer"""
        if not HAS_VIZ or not self._viz:
            print("⚠️ 可视化器不可用，跳过动画")
            return
            
        if not self._animation_frames:
            print("⚠️ 无动画帧数据")
            return

        print(f"🎬 开始播放增强版动画 ({len(self._animation_frames)}帧)")
        print(f"📊 预计文件大小: ~{len(self._animation_frames) * 0.1:.1f}MB (MP4格式)")
        
        fig, ax = plt.subplots(figsize=self._viz.figsize)
        
        def animate_frame(frame_idx):
            ax.clear()
            
            if frame_idx >= len(self._animation_frames):
                return []
                
            frame_data = self._animation_frames[frame_idx]
            current_time = frame_data["time"]
            
            # 绘制地图背景
            self._draw_enhanced_background(ax)
            
            # 绘制轨迹历史（淡化）
            self._draw_trajectory_histories(ax, frame_data, current_time)
            
            # 绘制当前车辆
            self._draw_vehicles(ax, frame_data)
            
            # 绘制Portals
            self._draw_portals(ax, frame_data)
            
            # 绘制增强HUD
            self._draw_enhanced_hud(ax, frame_data)
            
            # 设置图表属性
            ax.set_xlim(-2, self.st_map.width + 2)
            ax.set_ylim(-2, self.st_map.height + 2)
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)
            ax.set_title(
                f"Lifelong ECBS 仿真 (t={current_time:.2f}s) - 世代#{frame_data['statistics']['plan_generation']}", 
                fontsize=16, fontweight='bold'
            )
            
            return []
        
        # 创建动画 - 优化MP4参数
        interval = max(50, int(1000 * self._frame_interval / self.cfg.playback))
        fps = min(20, max(5, int(1000 / interval)))  # 根据interval计算合适的fps
        
        anim = FuncAnimation(
            fig, animate_frame,
            frames=len(self._animation_frames),
            interval=interval,  # 播放间隔(ms)
            blit=False, repeat=True
        )
        
        # 保存动画为MP4
        try:
            print(f"💾 正在保存高质量MP4动画 (fps={fps})...")
            # 高质量MP4设置
            extra_args = ['-vcodec', 'libx264', '-pix_fmt', 'yuv420p']
            anim.save("lifelong_ecbs_enhanced.mp4", 
                     writer='ffmpeg', 
                     fps=60, 
                     bitrate=2500,  # 提高比特率获得更好质量
                     extra_args=extra_args)
            print("✅ 动画已保存: lifelong_ecbs_enhanced.mp4")
            # 显示文件大小
            import os
            if os.path.exists("lifelong_ecbs_enhanced.mp4"):
                size_mb = os.path.getsize("lifelong_ecbs_enhanced.mp4") / (1024*1024)
                print(f"📁 文件大小: {size_mb:.1f}MB")
        except Exception as e:
            print(f"⚠️ 高质量MP4保存失败: {e}")
            try:
                print("🔄 尝试标准质量MP4...")
                anim.save("lifelong_ecbs_enhanced.mp4", writer='ffmpeg', fps=fps, bitrate=1800)
                print("✅ 动画已保存: lifelong_ecbs_enhanced.mp4")
                # 显示文件大小
                import os
                if os.path.exists("lifelong_ecbs_enhanced.mp4"):
                    size_mb = os.path.getsize("lifelong_ecbs_enhanced.mp4") / (1024*1024)
                    print(f"📁 文件大小: {size_mb:.1f}MB")
            except Exception as e2:
                print(f"⚠️ MP4保存失败: {e2}")
                print("💡 提示: 如需MP4支持，请安装ffmpeg:")
                print("   - Windows: choco install ffmpeg 或从 https://ffmpeg.org/ 下载")
                print("   - macOS: brew install ffmpeg")
                print("   - Linux: sudo apt install ffmpeg")
                
                try:
                    print("📼 尝试保存为GIF格式...")
                    anim.save("lifelong_ecbs_enhanced.gif", writer='pillow', fps=min(10, fps))
                    print("✅ 动画已保存为GIF: lifelong_ecbs_enhanced.gif")
                except Exception as e3:
                    print(f"❌ 所有格式保存失败: {e3}")
        
        plt.show()

    def _draw_enhanced_background(self, ax):
        """绘制增强版背景"""
        # 使用AdvancedVisualizer的背景绘制
        self._viz._draw_map_background(ax, self.st_map)

    def _draw_trajectory_histories(self, ax, frame_data, current_time):
        """绘制轨迹历史"""
        for aid, vehicle_data in frame_data["vehicles"].items():
            if "trajectory" not in vehicle_data:
                continue
                
            traj = vehicle_data["trajectory"]
            color = self._viz.agent_colors[aid % len(self._viz.agent_colors)]
            
            # 绘制已走过的轨迹（相对于当前帧时间）
            local_time = current_time - self.plan_epoch
            history_points = []
            
            for state in traj:
                if state.t <= local_time:
                    history_points.append((state.x, state.y))
                else:
                    break
            
            if len(history_points) > 1:
                xs, ys = zip(*history_points)
                ax.plot(xs, ys, color=color, alpha=0.6, linewidth=2, linestyle='--')

    def _draw_vehicles(self, ax, frame_data):
        """绘制车辆"""
        for aid, vehicle_data in frame_data["vehicles"].items():
            pos = vehicle_data["position"]
            heading = vehicle_data["heading"]
            color = self._viz.agent_colors[aid % len(self._viz.agent_colors)]
            
            # 使用AdvancedVisualizer的车辆绘制方法
            self._viz._draw_vehicle(ax, pos[0], pos[1], heading, color, aid)
            
            # 绘制起点和终点标记
            start_pos = vehicle_data["start"]
            goal_pos = vehicle_data["goal"]
            
            # 起点标记
            ax.scatter(start_pos[0], start_pos[1], c=color, s=100, marker='o', 
                      edgecolors='white', linewidth=2, alpha=0.7, zorder=3)
            
            # 终点标记
            ax.scatter(goal_pos[0], goal_pos[1], c=color, s=150, marker='*', 
                      edgecolors='white', linewidth=2, alpha=0.7, zorder=3)

    def _draw_portals(self, ax, frame_data):
        """绘制Portal和活动指示"""
        for portal_id, portal_data in frame_data["portals"].items():
            pos = portal_data["position"]
            activities = portal_data["recent_activities"]
            
            # Portal基础标记
            ax.scatter(pos[0], pos[1], c='purple', s=200, marker='h', 
                      edgecolors='black', linewidth=2, zorder=4)
            ax.text(pos[0], pos[1]-1.5, f'P{portal_id}', ha='center', va='top', 
                   fontweight='bold', fontsize=10)
            
            # 活动指示
            if activities:
                recent_spawns = sum(1 for (t, act, aid) in activities if act == "spawn")
                recent_arrivals = sum(1 for (t, act, aid) in activities if act == "arrival")
                
                if recent_spawns > 0:
                    # 绿色光环表示最近有车辆进入
                    circle = patches.Circle(pos, 2.0, fill=False, color='green', 
                                          linewidth=3, alpha=0.7, zorder=2)
                    ax.add_patch(circle)
                
                if recent_arrivals > 0:
                    # 蓝色光环表示最近有车辆离开
                    circle = patches.Circle(pos, 2.5, fill=False, color='blue', 
                                          linewidth=3, alpha=0.7, zorder=2)
                    ax.add_patch(circle)

    def _draw_enhanced_hud(self, ax, frame_data):
        """绘制增强版HUD"""
        recent_events = frame_data["recent_events"]
        stats = frame_data["statistics"]
        
        # 事件显示
        if recent_events:
            event_text = "最近事件:\n" + "\n".join([
                f"• {msg}" for (t, msg, typ) in recent_events[-5:]  # 最多显示5个最近事件
            ])
            
            ax.text(0.02, 0.98, event_text, transform=ax.transAxes,
                   ha="left", va="top", fontsize=11, 
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9),
                   zorder=10)
        
        # 统计信息
        stats_text = (
            f"活跃车辆: {stats['active_count']}\n"
            f"总进场: {stats['total_spawned']}\n"
            f"总离场: {stats['total_arrived']}\n"
            f"世代: #{stats['plan_generation']}"
        )
        
        ax.text(0.98, 0.02, stats_text, transform=ax.transAxes,
               ha="right", va="bottom", fontsize=12, fontweight='bold',
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8),
               zorder=10)
        
        # Portal活动汇总
        portal_text = "Portal状态:\n"
        for portal_id, portal_data in frame_data["portals"].items():
            activities = portal_data["recent_activities"]
            spawns = sum(1 for (t, act, aid) in activities if act == "spawn")
            arrivals = sum(1 for (t, act, aid) in activities if act == "arrival")
            portal_text += f"P{portal_id}: ➕{spawns} 🏁{arrivals}\n"
        
        ax.text(0.02, 0.5, portal_text, transform=ax.transAxes,
               ha="left", va="center", fontsize=10,
               bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow", alpha=0.8),
               zorder=10)

# ================================ CLI 部分保持不变 ================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Lifelong-ECBS (PureECBS-aligned)")
    p.add_argument("--map", type=str, required=True, help="地图 JSON 路径")
    p.add_argument("--w", type=float, default=1.5)
    p.add_argument("--eps_ll", type=float, default=1.0)
    p.add_argument("--time_limit", type=float, default=300.0)
    p.add_argument("--sim_end", type=float, default=180.0)
    p.add_argument("--spawn_initial", type=int, default=None)
    p.add_argument("--spawn_interval", type=float, default=0.2)
    p.add_argument("--target_total_vehicles", type=int, default=50)
    p.add_argument("--respawn_delay", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--animate", action="store_true")
    p.add_argument("--playback", type=float, default=1.0)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config(
        w=args.w, eps_ll=args.eps_ll, time_limit=args.time_limit,
        sim_end=args.sim_end, spawn_initial=args.spawn_initial, spawn_interval=args.spawn_interval,
        target_total_vehicles=args.target_total_vehicles, respawn_delay=args.respawn_delay,
        seed=args.seed, animate=args.animate, playback=args.playback
    )

    grid_map, portals = load_map_from_json(args.map)
    if len(portals) < 2:
        print("❌ 传送点不足，退出")
        return 1

    sim = Lifelong(grid_map, portals, cfg)
    sim.schedule_initial_spawns()
    sim.run_until(cfg.sim_end)
    sim.report()
    if cfg.animate:
        sim.animate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())