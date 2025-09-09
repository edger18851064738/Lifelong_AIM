#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
R2_demo.py — Lifelong CRD-ECBS（集中式协调 + 分布式执行）一体化编排（含温启动与鲁棒性增强）
- 温启动门控：reuse_window + potential_p（比例或绝对数）决定是否跳过当次中心重规划
- 执行侧时间裕度：window_time_expand=0.2（仅核验侧±扩展，不改中心判定）
- 失败回退：车端执行失败→保持在场 + 强制下一tick重规划
- 可视化：使用 visualize.AdvanceVisualizer，深色 tab20 配色
- 修改版：记录车辆实际执行轨迹而非仅规划轨迹
- 轨迹修复：使用方案3增量记录，确保完整生命周期轨迹
"""

from __future__ import annotations
import argparse, json, math, random, os, heapq, time, pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from datetime import datetime
import numpy as np

# 依赖你已有的模块
from PureECBS import (
    EfficientSIPPSpaceTimeMap, VehicleState, Agent, Node,
    load_map_from_json as load_st_map_from_json
)
from center import Coordinator, PlanRequest, PermitCertificate, PermitWindow
from distri import VehicleAgentRuntime, LocalPlanOptions, CenterClient
from visualize import AdvancedVisualizer  # 注意：按你项目里的类名

# ---------------------------------------
#               配置
# ---------------------------------------
@dataclass
class Config:
    # 规划参数
    w: float = 1.5
    eps_ll: float = 1.0
    time_limit: float = 60.0
    lease: float = 4.0                 # 更稳（≥ horizon + renew + jitter + eps）

    # Lifelong 时间轴（tick）
    keepalive_H: float = 1.0           # 每tick代表的时间（秒）
    force_replan_every: int = 3        # 至少每 N tick 强制重规划一次（温启动可覆盖此触发）

    # 进车策略
    spawn_initial: int = -1            # -1=按传送点数量；>=0 指定数量
    interval_spawn_min_ticks: int = 5
    interval_spawn_max_ticks: int = 7
    max_active_vehicles: int = 6      # -1=按 1.5×portals 取整

    # 目标总到达数
    target_total_vehicles: int = 15

    # 分布式执行（鲁棒）
    prefer_ecbs_traj: bool = True
    enable_qp: bool = True
    heartbeat_dt: float = 0.4          # 你验证更稳
    predict_horizon: float = 1.5
    renew_delta: float = 2.0
    time_eps: float = 0.05             # 执行核验时间容差
    window_time_expand: float = 0.2    # 执行核验侧±扩展δt

    # 温启动门控
    reuse_window: float = 1.0          # 0 关闭；>0 表示需要的剩余覆盖时长（秒）
    potential_p: float = 0.5           # <1 比例阈值；≥1 绝对数阈值

    # 可视化
    viz: bool = True
    animate: bool = True
    fps: int = 15
    out_path: str = "R2crddemo.mp4"  # .mp4 | .gif

# ---------------------------------------
#        地图与传送点（portals）
# ---------------------------------------
@dataclass
class Portal:
    id: int
    x: int
    y: int
    theta: float = 0.0

def _load_portals_from_json(json_path: str) -> List[Portal]:
    """抽取 teleport_points/portals；保持原JSON格式兼容。"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    portals: List[Portal] = []
    if "teleport_points" in data and data["teleport_points"]:
        for tp in data["teleport_points"]:
            portals.append(Portal(int(tp["id"]), int(tp["x"]), int(tp["y"]), float(tp.get("theta", 0.0))))
    elif "portals" in data and data["portals"]:
        for p in data["portals"]:
            portals.append(Portal(int(p["id"]), int(p["x"]), int(p["y"]), float(p.get("theta", 0.0))))
    else:
        seen = set()
        for key in ("starts", "goals"):
            for it in data.get(key, []):
                if isinstance(it, dict) and "x" in it and "y" in it:
                    seen.add((int(it["x"]), int(it["y"])))
        for i, (x, y) in enumerate(sorted(seen)):
            portals.append(Portal(i, x, y, 0.0))
    return portals

# ---------------------------------------
#         调度数据结构
# ---------------------------------------
@dataclass(order=True)
class ScheduledSpawn:
    time: float
    portal_id: int = field(compare=False)

@dataclass(order=True)
class ScheduledArrival:
    time: float
    agent_id: int = field(compare=False)

# ---------------------------------------
#     工具：时间整体偏移/扩展（traj / certificate）
# ---------------------------------------
def shift_trajectory(traj: List[VehicleState], dt: float) -> List[VehicleState]:
    return [VehicleState(s.x, s.y, s.theta, s.v, s.t + dt, s.steer, s.acceleration) for s in traj]

def shift_and_expand_certificate(cert: PermitCertificate, dt: float, expand_dt: float) -> PermitCertificate:
    """
    修复版本：对证书做整体时间偏移 + 执行侧±δt扩展
    - 确保时间偏移的一致性
    - 增加调试信息
    - 验证窗口的有效性
    """
    print(f"[cert] 处理证书: agent={cert.agent_id}, windows={len(cert.windows)}, expire_at={cert.expire_at}, dt={dt:.2f}, expand_dt={expand_dt:.2f}")
    
    def _expand(iv):
        return (iv[0] + dt - expand_dt, iv[1] + dt + expand_dt)
    
    new_windows = []
    for i, w in enumerate(cert.windows):
        old_interval = w.interval
        new_interval = _expand(old_interval)
        new_lease_until = w.lease_until + dt
        
        # 确保窗口时间合理性
        if new_interval[1] > new_interval[0]:  # 有效窗口
            new_window = PermitWindow(
                cell=w.cell, 
                interval=new_interval, 
                lease_until=new_lease_until
            )
            new_windows.append(new_window)
            
            # 调试信息：显示前几个窗口的转换
            if i < 3:
                print(f"[cert]   窗口{i}: {w.cell} [{old_interval[0]:.2f},{old_interval[1]:.2f}] -> [{new_interval[0]:.2f},{new_interval[1]:.2f}]")
        else:
            print(f"[cert] 警告：窗口{i}变为无效 {new_interval}")
    
    new_expire_at = (cert.expire_at + dt if cert.expire_at is not None else None)
    
    result = PermitCertificate(
        agent_id=cert.agent_id,
        version=cert.version,
        expire_at=new_expire_at,
        windows=new_windows,
    )
    
    print(f"[cert] 转换完成: {len(new_windows)}个有效窗口, new_expire_at={new_expire_at}")
    return result

# ---------------------------------------
#     轨迹分析工具
# ---------------------------------------
def load_trajectory_data(json_file: str) -> Dict:
    """加载保存的轨迹数据"""
    with open(json_file, 'r', encoding='utf-8') as f:
        return json.load(f)

def compare_trajectories(actual_file: str, planned_file: str):
    """比较实际与规划轨迹"""
    actual_data = load_trajectory_data(actual_file)
    planned_data = load_trajectory_data(planned_file)
    
    print("轨迹对比分析:")
    print("-" * 40)
    
    for agent_key in actual_data['trajectories']:
        if agent_key not in planned_data['trajectories']:
            continue
            
        actual_traj = actual_data['trajectories'][agent_key]
        planned_traj = planned_data['trajectories'][agent_key]
        
        agent_id = agent_key.replace('agent_', '')
        print(f"\nAgent {agent_id}:")
        
        # 轨迹长度对比
        print(f"  轨迹点数: 规划={len(planned_traj)}, 实际={len(actual_traj)}")
        
        # 执行时间对比
        if actual_traj and planned_traj:
            actual_time = actual_traj[-1]['t'] - actual_traj[0]['t']
            planned_time = planned_traj[-1]['t'] - planned_traj[0]['t']
            time_diff_pct = (actual_time - planned_time) / planned_time * 100 if planned_time > 0 else 0
            print(f"  执行时间: 规划={planned_time:.2f}s, 实际={actual_time:.2f}s, 偏差={time_diff_pct:.1f}%")
            
            # 路径长度对比
            actual_distance = calculate_path_length(actual_traj)
            planned_distance = calculate_path_length(planned_traj)
            distance_diff_pct = (actual_distance - planned_distance) / planned_distance * 100 if planned_distance > 0 else 0
            print(f"  路径长度: 规划={planned_distance:.2f}m, 实际={actual_distance:.2f}m, 偏差={distance_diff_pct:.1f}%")

def calculate_path_length(trajectory: List[Dict]) -> float:
    """计算轨迹的总路径长度"""
    total_length = 0.0
    for i in range(1, len(trajectory)):
        dx = trajectory[i]['x'] - trajectory[i-1]['x']
        dy = trajectory[i]['y'] - trajectory[i-1]['y']
        total_length += math.sqrt(dx*dx + dy*dy)
    return total_length

# ---------------------------------------
#          R2 Lifelong 编排器（修改版 - 方案3增量轨迹记录）
# ---------------------------------------
class R2LifelongCRD:
    def __init__(self, st_map: EfficientSIPPSpaceTimeMap, portals: List[Portal], cfg: Config):
        self.map = st_map
        self.portals = portals
        self.cfg = cfg

        # 并发上限、首轮数量自适应
        if self.cfg.max_active_vehicles < 0:
            self.cfg.max_active_vehicles = max(1, int(math.ceil(1.5 * len(portals))))
        if self.cfg.spawn_initial < 0:
            self.cfg.spawn_initial = min(len(portals), len(portals))  # 首轮尽量每个portal一台

        # 中心与客户端
        self.center = Coordinator(self.map, w=cfg.w, eps_ll=cfg.eps_ll, lease=cfg.lease)
        self.client = CenterClient(self.center)

        # 状态
        self.t_global = 0.0
        self.tick_idx = 0
        self.active: Dict[int, Agent] = {}
        self.runtimes: Dict[int, VehicleAgentRuntime] = {}
        self.solution_all: Dict[int, List[VehicleState]] = {}
        self.arrival_q: List[ScheduledArrival] = []
        self.spawn_q: List[ScheduledSpawn] = []
        self.total_arrived = 0
        self.next_agent_id = 0
        self.last_plan_tick = -10
        self.pending_change = False
        self.interval_next_ticks = self._sample_interval_ticks()

        # 温启动需要的历史证书（下发给车端的"已偏移&扩展"的版本）
        self._last_exec_certs: Dict[int, PermitCertificate] = {}

        # 修改版：使用增量记录的实际执行轨迹存储
        self.actual_trajectories: Dict[int, List[VehicleState]] = {}  # 完整生命周期轨迹
        self.planned_trajectory_segments: Dict[int, List[List[VehicleState]]] = {}  # 规划轨迹片段
        self.execution_logs: Dict[int, List[Dict]] = {}  # 详细的执行日志
        self.trajectory_metadata: Dict[int, Dict] = {}  # 轨迹元数据
        
        # 时间戳记录
        self.simulation_start_time = datetime.now()

    # ---- 进车与离开 ---------------------------------------------------
    def _choose_goal_portal(self, start_pid: int) -> int:
        ids = [p.id for p in self.portals if p.id != start_pid]
        return random.choice(ids) if ids else start_pid

    def _spawn(self, portal_id: int):
        if len(self.active) >= self.cfg.max_active_vehicles:
            return
        p_start = next(p for p in self.portals if p.id == portal_id)
        p_goal_id = self._choose_goal_portal(portal_id)
        p_goal = next(p for p in self.portals if p.id == p_goal_id)

        aid = self.next_agent_id; self.next_agent_id += 1
        agent = Agent(start=Node(p_start.x, p_start.y), goal=Node(p_goal.x, p_goal.y), id=aid)

        self.active[aid] = agent
        self.runtimes[aid] = VehicleAgentRuntime(
            base_map=self.map, agent=agent, center_client=self.client,
            options=LocalPlanOptions(
                prefer_central_traj=self.cfg.prefer_ecbs_traj,
                enable_qp=self.cfg.enable_qp,
                heartbeat_dt=self.cfg.heartbeat_dt,
                predict_horizon=self.cfg.predict_horizon,
                renew_delta=self.cfg.renew_delta,
                time_eps=self.cfg.time_eps
            )
        )
        self.pending_change = True
        print(f"[spawn] t={self.t_global:.2f}s  agent={aid}  from P{p_start.id} -> P{p_goal.id}")

    def _schedule_initial_spawns(self):
        count = min(self.cfg.spawn_initial, len(self.portals))
        chosen = random.sample(self.portals, count) if count < len(self.portals) else self.portals
        for p in chosen:
            heapq.heappush(self.spawn_q, ScheduledSpawn(time=self.t_global, portal_id=p.id))

    def _schedule_interval_spawn_if_due(self):
        if self.interval_next_ticks <= 0 and len(self.active) < self.cfg.max_active_vehicles:
            pid = random.choice([p.id for p in self.portals])
            heapq.heappush(self.spawn_q, ScheduledSpawn(time=self.t_global, portal_id=pid))
            self.interval_next_ticks = self._sample_interval_ticks()

    def _sample_interval_ticks(self) -> int:
        a = min(self.cfg.interval_spawn_min_ticks, self.cfg.interval_spawn_max_ticks)
        b = max(self.cfg.interval_spawn_min_ticks, self.cfg.interval_spawn_max_ticks)
        return random.randint(a, b)

    # ---- 温启动潜势评估（仅编排层，无需修改 center/distri） ------------
    def _warm_potential(self) -> Tuple[float, int, int]:
        """返回 (potential, count_ok, total)，基于证书有效期覆盖的简单估计"""
        if self.cfg.reuse_window <= 0 or not self.active:
            return (0.0, 0, len(self.active))
        count_ok = 0
        for aid in self.active.keys():
            cert = self._last_exec_certs.get(aid)
            if not cert:
                continue
            # 估计剩余覆盖：优先用 expire_at；否则看窗口最大结束时刻
            if cert.expire_at is not None:
                rem = cert.expire_at - self.t_global
            else:
                if not cert.windows:
                    continue
                latest = max(w.interval[1] for w in cert.windows)
                rem = latest - self.t_global
            if rem >= self.cfg.reuse_window:
                count_ok += 1
        total = max(1, len(self.active))
        potential = count_ok / total
        return (potential, count_ok, len(self.active))

    def _warm_gate(self) -> bool:
        """是否满足温启动：True=跳过本次中心重规划"""
        if self.cfg.reuse_window <= 0:
            return False
        potential, count_ok, total = self._warm_potential()
        # 阈值语义：<1 比例；≥1 绝对数
        if self.cfg.potential_p < 1.0:
            ok = (potential >= self.cfg.potential_p)
            if ok:
                print(f"[warm] skip replan: potential={potential:.2f}  cover_ok={count_ok}/{total}  (θ={self.cfg.potential_p:.2f}, reuse_window={self.cfg.reuse_window:.2f}s)")
            return ok
        else:
            ok = (count_ok >= int(self.cfg.potential_p))
            if ok:
                print(f"[warm] skip replan: cover_ok={count_ok}/{total} ≥ {int(self.cfg.potential_p)}  (reuse_window={self.cfg.reuse_window:.2f}s)")
            return ok

    # ---- 增量轨迹记录辅助方法 ----------------------------------------
    def _append_trajectory_segment(self, agent_id: int, new_trajectory: List[VehicleState]):
        """方案3：增量添加轨迹片段，避免时间重复"""
        if not new_trajectory:
            return
        
        if agent_id not in self.actual_trajectories:
            self.actual_trajectories[agent_id] = []
        
        # 找到第一个时间大于现有轨迹最后时间点的状态
        start_idx = 0
        if self.actual_trajectories[agent_id]:
            last_time = self.actual_trajectories[agent_id][-1].t
            for i, state in enumerate(new_trajectory):
                if state.t > last_time + 1e-6:  # 小的数值容差
                    start_idx = i
                    break
            else:
                # 如果所有新轨迹点的时间都不大于已有轨迹，跳过
                print(f"[trajectory] Agent {agent_id}: 新轨迹时间不连续，跳过 ({new_trajectory[0].t:.2f}-{new_trajectory[-1].t:.2f} <= {last_time:.2f})")
                return
        
        # 添加新的轨迹片段
        added_points = new_trajectory[start_idx:]
        self.actual_trajectories[agent_id].extend(added_points)
        
        print(f"[trajectory] Agent {agent_id}: 增量添加{len(added_points)}点轨迹 (t: {added_points[0].t:.2f}-{added_points[-1].t:.2f})")

    def _record_planned_trajectory_segment(self, agent_id: int, planned_traj: List[VehicleState]):
        """记录规划轨迹片段"""
        if not planned_traj:
            return
            
        if agent_id not in self.planned_trajectory_segments:
            self.planned_trajectory_segments[agent_id] = []
        
        self.planned_trajectory_segments[agent_id].append(planned_traj)

    # ---- 重规划（中心） + 分发（车端）- 修改版本，使用增量轨迹记录 --------
    def _replan_and_distribute(self):
        if not self.active:
            return False

        # 1) 中心端联合规划
        req = PlanRequest(
            agents=list(self.active.values()),
            time_limit=self.cfg.time_limit,
            w=self.cfg.w, eps_ll=self.cfg.eps_ll,
            lease=self.cfg.lease,
            prefer_qp=False
        )
        resp = self.center.post_plan(req)
        if not resp.success or not resp.solution or not resp.certificates:
            print(f"[plan] FAIL: {getattr(resp,'message','')}")
            return False

        print(f"[plan] OK  n={len(self.active)}  LB={resp.lower_bound:.3f}  UB={resp.upper_bound:.3f}  center_time={resp.time_cost:.2f}s  version={resp.version}")

        # 2) 下发到车端并记录轨迹：整体 +t_global 偏移，并在执行侧对窗口±扩展 δt
        successful_executions = 0
        
        for aid, rt in self.runtimes.items():
            if aid not in self.active:
                continue
            cert = resp.certificates.get(aid, None)
            if cert is None:
                print(f"[warn] missing certificate for agent {aid}")
                continue

            cert_exec = shift_and_expand_certificate(cert, self.t_global, self.cfg.window_time_expand)
            rt.set_certificate(cert_exec)
            self._last_exec_certs[aid] = cert_exec  # 存储用于温启动评估

            traj_central = resp.solution.get(aid, None)
            traj_shifted = shift_trajectory(traj_central, self.t_global) if traj_central else None

            # 记录规划轨迹片段
            if traj_shifted:
                self._record_planned_trajectory_segment(aid, traj_shifted)

            # 3) 车端执行（失败回退：保持在场 + 强制下一tick重规划）
            res = rt.execute(central_traj=traj_shifted)
            
            # 记录执行结果和实际轨迹 - 使用方案3增量记录
            if res.get("status") == "OK":
                successful_executions += 1
                trajectory_source = res.get("trajectory_source", "unknown")
                
                # 提取实际执行轨迹 - 使用增量记录
                actual_traj = res.get("actual_trajectory", [])
                if actual_traj:
                    # 关键修改：使用增量记录而不是直接覆盖
                    self._append_trajectory_segment(aid, actual_traj)
                    
                    # 记录轨迹元数据
                    if aid not in self.trajectory_metadata:
                        self.trajectory_metadata[aid] = {
                            'segments': [],
                            'agent_info': {
                                'id': aid,
                                'start': (self.active[aid].start.x, self.active[aid].start.y),
                                'goal': (self.active[aid].goal.x, self.active[aid].goal.y)
                            }
                        }
                    
                    # 记录当前片段的元数据
                    segment_metadata = {
                        'planning_time': self.t_global,
                        'execution_start': actual_traj[0].t if actual_traj else 0,
                        'execution_end': actual_traj[-1].t if actual_traj else 0,
                        'planned_length': len(traj_shifted) if traj_shifted else 0,
                        'actual_length': len(actual_traj),
                        'renew_count': res.get('renew_count', 0),
                        'execution_time': res.get('exec_time', 0),
                        'trajectory_source': trajectory_source,
                        'segment_index': len(self.trajectory_metadata[aid]['segments'])
                    }
                    self.trajectory_metadata[aid]['segments'].append(segment_metadata)
                    
                    # 记录详细的执行历史
                    if 'execution_history' in res:
                        if aid not in self.execution_logs:
                            self.execution_logs[aid] = []
                        self.execution_logs[aid].extend(res['execution_history'])

                # 计算到达时间（使用实际轨迹）
                if actual_traj:
                    t_arrival = actual_traj[-1].t
                    heapq.heappush(self.arrival_q, ScheduledArrival(time=t_arrival, agent_id=aid))
                    # 注意：这里使用完整的实际轨迹
                    self.solution_all[aid] = self.actual_trajectories[aid].copy()
                    
                    print(f"[exec] agent={aid}  {trajectory_source}_seg_len={len(actual_traj)}  total_len={len(self.actual_trajectories[aid])}  renew={res.get('renew_count',0)}  arrival_t={t_arrival:.2f}")
                else:
                    # 有执行成功标志但没有实际轨迹，使用规划轨迹作为后备
                    if traj_shifted:
                        self._append_trajectory_segment(aid, traj_shifted)
                        t_arrival = max(s.t for s in traj_shifted)
                        heapq.heappush(self.arrival_q, ScheduledArrival(time=t_arrival, agent_id=aid))
                        self.solution_all[aid] = self.actual_trajectories[aid].copy()
                    print(f"[exec] agent={aid}  no actual traj, using planned ({trajectory_source})")
            else:
                # 执行失败处理
                self.pending_change = True
                self.last_plan_tick -= self.cfg.force_replan_every
                print(f"[exec] agent={aid}  status={res.get('status')}  msg={res.get('message','')}  -> will replan next tick")
                continue

        print(f"[replan] successful executions: {successful_executions}/{len(self.runtimes)}")
        return successful_executions > 0

    # ---- 轨迹保存和分析功能 - 适配增量记录 ----------------------------
    def save_trajectories(self, base_filename: str = None):
        """保存所有轨迹数据 - 适配增量记录"""
        if base_filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            base_filename = f"r2_trajectories_{timestamp}"
        
        # 1. 保存完整的实际执行轨迹（JSON格式）
        actual_traj_data = {
            'simulation_info': {
                'start_time': self.simulation_start_time.isoformat(),
                'end_time': datetime.now().isoformat(),
                'total_agents': len(self.actual_trajectories),
                'simulation_time': self.t_global,
                'config': {
                    'w': self.cfg.w,
                    'eps_ll': self.cfg.eps_ll,
                    'lease': self.cfg.lease,
                    'heartbeat_dt': self.cfg.heartbeat_dt,
                    'time_eps': self.cfg.time_eps,
                    'prefer_ecbs_traj': self.cfg.prefer_ecbs_traj,
                    'enable_qp': self.cfg.enable_qp
                }
            },
            'trajectories': {},
            'metadata': self.trajectory_metadata
        }
        
        for aid, traj in self.actual_trajectories.items():
            actual_traj_data['trajectories'][f'agent_{aid}'] = [
                {
                    'x': state.x, 'y': state.y, 'theta': state.theta,
                    'v': state.v, 't': state.t, 'steer': state.steer,
                    'acceleration': state.acceleration
                }
                for state in traj
            ]
        
        actual_file = f"{base_filename}_actual.json"
        with open(actual_file, 'w', encoding='utf-8') as f:
            json.dump(actual_traj_data, f, indent=2, ensure_ascii=False)
        print(f"[save] 完整实际执行轨迹已保存: {actual_file}")

        # 2. 保存规划轨迹片段汇总（JSON格式）
        planned_traj_data = {
            'simulation_info': actual_traj_data['simulation_info'],
            'trajectory_segments': {},  # 按片段保存
            'concatenated_trajectories': {}  # 拼接后的完整轨迹
        }
        
        # 保存片段
        for aid, segments in self.planned_trajectory_segments.items():
            planned_traj_data['trajectory_segments'][f'agent_{aid}'] = []
            for i, segment in enumerate(segments):
                segment_data = [
                    {
                        'x': state.x, 'y': state.y, 'theta': state.theta,
                        'v': state.v, 't': state.t, 'steer': state.steer,
                        'acceleration': state.acceleration
                    }
                    for state in segment
                ]
                planned_traj_data['trajectory_segments'][f'agent_{aid}'].append({
                    'segment_index': i,
                    'trajectory': segment_data
                })
        
        # 拼接完整规划轨迹
        for aid, segments in self.planned_trajectory_segments.items():
            concatenated = []
            for segment in segments:
                if not concatenated:
                    concatenated.extend(segment)
                else:
                    # 避免时间重复，从第二个点开始添加
                    concatenated.extend(segment[1:])
            
            planned_traj_data['concatenated_trajectories'][f'agent_{aid}'] = [
                {
                    'x': state.x, 'y': state.y, 'theta': state.theta,
                    'v': state.v, 't': state.t, 'steer': state.steer,
                    'acceleration': state.acceleration
                }
                for state in concatenated
            ]
        
        planned_file = f"{base_filename}_planned.json"
        with open(planned_file, 'w', encoding='utf-8') as f:
            json.dump(planned_traj_data, f, indent=2)
        print(f"[save] 规划轨迹片段已保存: {planned_file}")

        # 3. 保存执行日志（详细分析用）
        if self.execution_logs:
            logs_file = f"{base_filename}_execution_logs.json"
            with open(logs_file, 'w') as f:
                json.dump(self.execution_logs, f, indent=2, default=str)
            print(f"[save] 执行日志已保存: {logs_file}")

        # 4. 保存原始Python对象（用于深度分析）
        raw_data = {
            'actual_trajectories': self.actual_trajectories,
            'planned_trajectory_segments': self.planned_trajectory_segments,
            'execution_logs': self.execution_logs,
            'trajectory_metadata': self.trajectory_metadata,
            'config': self.cfg
        }
        
        raw_file = f"{base_filename}_raw.pkl"
        with open(raw_file, 'wb') as f:
            pickle.dump(raw_data, f)
        print(f"[save] 原始数据已保存: {raw_file}")

        return {
            'actual_trajectories': actual_file,
            'planned_trajectories': planned_file,
            'execution_logs': logs_file if self.execution_logs else None,
            'raw_data': raw_file
        }

    def analyze_trajectory_quality(self):
        """分析轨迹质量 - 适配增量记录"""
        print("\n" + "="*60)
        print("完整生命周期轨迹质量分析报告")
        print("="*60)
        
        if not self.actual_trajectories:
            print("没有实际轨迹数据可供分析")
            return
            
        for aid in self.actual_trajectories:
            actual_traj = self.actual_trajectories[aid]
            metadata = self.trajectory_metadata.get(aid, {})
            
            print(f"\nAgent {aid}:")
            agent_info = metadata.get('agent_info', {})
            print(f"  起点: {agent_info.get('start', 'N/A')}")
            print(f"  终点: {agent_info.get('goal', 'N/A')}")
            print(f"  完整轨迹点数: {len(actual_traj)}")
            
            # 分析轨迹片段
            segments = metadata.get('segments', [])
            print(f"  执行片段数: {len(segments)}")
            
            if segments:
                total_planned_points = sum(seg.get('planned_length', 0) for seg in segments)
                total_actual_points = sum(seg.get('actual_length', 0) for seg in segments)
                total_renews = sum(seg.get('renew_count', 0) for seg in segments)
                
                print(f"  规划点数总计: {total_planned_points}")
                print(f"  实际点数总计: {total_actual_points}")
                print(f"  总续租次数: {total_renews}")
                
                # 分析每个片段
                for i, seg in enumerate(segments):
                    print(f"    片段{i}: {seg.get('trajectory_source', 'unknown')} "
                          f"实际{seg.get('actual_length', 0)}点 "
                          f"续租{seg.get('renew_count', 0)}次")
            
            if actual_traj:
                # 整体时间和路径分析
                total_time = actual_traj[-1].t - actual_traj[0].t
                total_distance = self._compute_path_length(actual_traj)
                avg_speed = total_distance / total_time if total_time > 0 else 0
                
                print(f"  总执行时间: {total_time:.2f}s")
                print(f"  总路径长度: {total_distance:.2f}m")
                print(f"  平均速度: {avg_speed:.2f}m/s")
                
                # 轨迹连续性检查
                time_gaps = self._check_trajectory_continuity(actual_traj)
                if time_gaps:
                    print(f"  时间间隙: {len(time_gaps)}处，最大间隙{max(time_gaps):.3f}s")
                else:
                    print(f"  轨迹连续性: 良好")

    def _check_trajectory_continuity(self, trajectory: List[VehicleState]) -> List[float]:
        """检查轨迹时间连续性"""
        gaps = []
        expected_dt = self.cfg.heartbeat_dt
        
        for i in range(1, len(trajectory)):
            actual_dt = trajectory[i].t - trajectory[i-1].t
            if abs(actual_dt - expected_dt) > 0.1:  # 允许0.1s误差
                gaps.append(actual_dt)
        
        return gaps

    def _compute_path_length(self, trajectory: List[VehicleState]) -> float:
        """计算轨迹的总路径长度"""
        total_length = 0.0
        for i in range(1, len(trajectory)):
            dx = trajectory[i].x - trajectory[i-1].x
            dy = trajectory[i].y - trajectory[i-1].y
            total_length += math.sqrt(dx*dx + dy*dy)
        return total_length

    # ---- 可视化功能 - 适配增量记录 ------------------------------------
    def dump_animation(self, out_path: str, fps: int = 15, show_comparison: bool = True):
        """修改后的动画生成，使用完整的实际轨迹"""
        if not self.actual_trajectories:
            print("[viz] no actual trajectory to visualize.")
            # 如果没有实际轨迹，尝试使用solution_all
            if self.solution_all:
                print("[viz] using solution_all trajectories instead.")
                viz = AdvancedVisualizer()
                try:
                    import matplotlib.pyplot as plt
                    viz.agent_colors = plt.cm.tab20(np.linspace(0, 1, 20))
                except Exception:
                    pass
                title = f"CRD-ECBS Trajectories ({len(self.solution_all)} agents, arrived={self.total_arrived})"
                viz.animate_solution(self.solution_all, self.map, title=title, save_path=out_path, fps=fps, show_history=True)
            return
            
        viz = AdvancedVisualizer()
        try:
            import matplotlib.pyplot as plt
            viz.agent_colors = plt.cm.tab20(np.linspace(0, 1, 20))
        except Exception:
            pass

        if show_comparison and self.planned_trajectory_segments:
            title = f"CRD-ECBS: 完整生命周期轨迹 ({len(self.actual_trajectories)} agents)"
            print(f"[viz] rendering complete lifecycle animation to {out_path} ...")
            
            # 创建对比动画
            self._create_comparison_animation(out_path, fps)
        else:
            title = f"CRD-ECBS: 完整实际执行轨迹 ({len(self.actual_trajectories)} agents)"
            print(f"[viz] rendering actual trajectory animation to {out_path} ...")
            viz.animate_solution(self.actual_trajectories, self.map, 
                               title=title, save_path=out_path, fps=fps, show_history=True)

    def _create_comparison_animation(self, out_path: str, fps: int):
        """创建完整轨迹对比动画"""
        # 拼接完整规划轨迹
        complete_planned_trajectories = {}
        for aid, segments in self.planned_trajectory_segments.items():
            concatenated = []
            for segment in segments:
                if not concatenated:
                    concatenated.extend(segment)
                else:
                    concatenated.extend(segment[1:])  # 避免重复点
            complete_planned_trajectories[aid] = concatenated
        
        # 分别保存两个动画
        actual_path = out_path.replace('.', '_actual.')
        planned_path = out_path.replace('.', '_planned.')
        
        viz = AdvancedVisualizer()
        
        # 实际轨迹动画
        if self.actual_trajectories:
            viz.animate_solution(self.actual_trajectories, self.map,
                               title="完整实际执行轨迹", save_path=actual_path, fps=fps, show_history=True)
            print(f"[viz] saved actual trajectory: {actual_path}")
        
        # 规划轨迹动画  
        if complete_planned_trajectories:
            viz.animate_solution(complete_planned_trajectories, self.map,
                               title="完整规划轨迹", save_path=planned_path, fps=fps, show_history=True)
            print(f"[viz] saved planned trajectory: {planned_path}")

    # ---- 主循环 -------------------------------------------------------
    def run(self):
        """修改后的主运行循环 - 增强轨迹记录"""
        self._schedule_initial_spawns()

        while self.total_arrived < self.cfg.target_total_vehicles:
            # 1) 处理到时 spawn
            while self.spawn_q and self.spawn_q[0].time <= self.t_global:
                sp = heapq.heappop(self.spawn_q)
                self._spawn(sp.portal_id)

            # 2) 处理到时 arrival
            while self.arrival_q and self.arrival_q[0].time <= self.t_global:
                ar = heapq.heappop(self.arrival_q)
                if ar.agent_id in self.active:
                    del self.active[ar.agent_id]
                self.total_arrived += 1
                print(f"[arrive] t={self.t_global:.2f}  agent={ar.agent_id}  total={self.total_arrived}")

            # 3) 是否需要重规划（温启动可覆盖）
            need_replan = self.pending_change or ((self.tick_idx - self.last_plan_tick) >= self.cfg.force_replan_every)
            if need_replan and self._warm_gate():
                # 温启动命中：跳过这次重规划
                need_replan = False

            if need_replan:
                if self._replan_and_distribute():
                    self.last_plan_tick = self.tick_idx
                self.pending_change = False

            # 4) 常态进车定时器
            self.interval_next_ticks -= 1
            self._schedule_interval_spawn_if_due()

            # 5) tick 推进
            self.tick_idx += 1
            self.t_global += self.cfg.keepalive_H
            
            # 可选：中间结果保存（每10个tick保存一次）
            if self.tick_idx % 10 == 0 and self.actual_trajectories:
                total_points = sum(len(traj) for traj in self.actual_trajectories.values())
                print(f"[info] tick {self.tick_idx}: {len(self.actual_trajectories)} agents, {total_points} total trajectory points")

            # 提前结束：没有在场且目标已达
            if not self.active and self.total_arrived >= self.cfg.target_total_vehicles:
                break

        print(f"\n[done] total_arrived={self.total_arrived}  t_end={self.t_global:.2f}s  ticks={self.tick_idx}")
        
        # 运行结束后自动保存轨迹和分析
        saved_files = self.save_trajectories()
        self.analyze_trajectory_quality()
        
        return saved_files

# ---------------------------------------
#                CLI
# ---------------------------------------
def main():
    parser = argparse.ArgumentParser(description="R2_demo — Lifelong CRD-ECBS (Center + Distrib) with Warm-Start & Incremental Trajectory Recording")
    parser.add_argument("--map", required=True, help="地图 JSON 路径（保持现有传送点格式）")
    parser.add_argument("--w", type=float, default=1.5)
    parser.add_argument("--eps_ll", type=float, default=1.0)
    parser.add_argument("--time_limit", type=float, default=60.0)
    parser.add_argument("--lease", type=float, default=4.0)
    parser.add_argument("--H", type=float, default=1.0, help="lifelong 每tick对应秒数")
    parser.add_argument("--force-replan-every", type=int, default=3)

    parser.add_argument("--spawn-initial", type=int, default=-1, help="-1=按传送点数量")
    parser.add_argument("--cap", type=int, default=6, help="-1=1.5×portals")
    parser.add_argument("--target", type=int, default=10)

    parser.add_argument("--prefer-ecbs-traj", action="store_true")
    parser.add_argument("--no-qp", action="store_true")
    parser.add_argument("--heartbeat-dt", type=float, default=0.4)
    parser.add_argument("--predict-horizon", type=float, default=1.5)
    parser.add_argument("--renew-delta", type=float, default=2.0)
    parser.add_argument("--time-eps", type=float, default=0.05)
    parser.add_argument("--window-time-expand", type=float, default=0.2)

    # 温启动参数
    parser.add_argument("--reuse-window", type=float, default=0.0, help="0=关闭；>0 跳过重规划所需的覆盖时长阈值")
    parser.add_argument("--potential-p", type=float, default=0.0, help="<1 比例阈值；≥1 绝对数量阈值")

    parser.add_argument("--no-viz", action="store_true")
    parser.add_argument("--save", choices=["mp4", "gif"], default="mp4")
    parser.add_argument("--fps", type=int, default=15)

    args = parser.parse_args()
    if not os.path.exists(args.map):
        raise FileNotFoundError(args.map)

    # 1) 地图与传送点
    st_map, _ = load_st_map_from_json(args.map)
    portals = _load_portals_from_json(args.map)
    print(f"✅ loaded map: {st_map.width}x{st_map.height}  portals={len(portals)}")

    # 2) 配置
    cfg = Config(
        w=args.w, eps_ll=args.eps_ll, time_limit=args.time_limit, lease=args.lease,
        keepalive_H=args.H, force_replan_every=args.force_replan_every,
        spawn_initial=args.spawn_initial, max_active_vehicles=args.cap,
        target_total_vehicles=args.target,
        prefer_ecbs_traj=args.prefer_ecbs_traj, enable_qp=(not args.no_qp),
        heartbeat_dt=args.heartbeat_dt, predict_horizon=args.predict_horizon,
        renew_delta=args.renew_delta, time_eps=args.time_eps,
        window_time_expand=args.window_time_expand,
        reuse_window=args.reuse_window, potential_p=args.potential_p,
        viz=(not args.no_viz), animate=True, fps=args.fps,
        out_path=("R2_crd_demo." + args.save)
    )

    # 3) 运行
    random.seed(42)
    runner = R2LifelongCRD(st_map, portals, cfg)
    
    # 运行仿真并获取保存的文件信息
    saved_files = runner.run()

    # 4) 可视化
    if cfg.viz:
        runner.dump_animation(cfg.out_path, fps=cfg.fps, show_comparison=True)
        print(f"🎬 saved: {cfg.out_path}")
        
        # 打印保存的文件列表
        print(f"\n📁 保存的文件:")
        for file_type, filename in saved_files.items():
            if filename:
                print(f"   ✅ {file_type}: {filename}")

if __name__ == "__main__":
    main()