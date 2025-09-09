#!/usr/bin/env python3
"""
Lifelong Core - 持续运行交通系统核心功能模块 (优化版)
提供Portal管理、波次控制、持续仿真、高效轨迹记录等核心能力
优化重点：统一数据结构、时间桶索引、缓存机制
"""

import numpy as np
import math
import time
import random
import json
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any
from collections import defaultdict, deque
from enum import Enum
import bisect
from concurrent.futures import ThreadPoolExecutor

# ================================================================================================
# 核心数据结构
# ================================================================================================

@dataclass
class Portal:
    """路口出入口 - 持续运行系统的核心概念"""
    id: int
    x: float
    y: float
    theta: float = 0.0
    role: str = "general"  # entry, exit, bidirectional
    capacity: int = 3
    current_load: float = 0.0
    
    def __hash__(self):
        return hash((self.id, self.x, self.y))
    
    def is_available(self) -> bool:
        return self.current_load < 0.8  # 80%负载阈值
    
    def get_spawn_position(self, offset: float = 0.0) -> Tuple[float, float, float]:
        """获取车辆生成位置"""
        spawn_x = self.x - offset * math.cos(self.theta)
        spawn_y = self.y - offset * math.sin(self.theta)
        return spawn_x, spawn_y, self.theta

@dataclass
class WaveSpec:
    """波次规格"""
    wave_id: str
    spawn_time: float
    od_pairs: List[Tuple[Portal, Portal]]
    wave_size: int
    priority_weights: Dict[int, float] = field(default_factory=dict)
    
    def __post_init__(self):
        if not self.priority_weights:
            # 为每个OD对分配随机注意力权重
            for i, (start, end) in enumerate(self.od_pairs):
                self.priority_weights[i] = 0.5 + 0.3 * random.random()

# ================================================================================================
# 优化的轨迹记录器系统 - 核心数据管理
# ================================================================================================

@dataclass
class TrajectoryPoint:
    """轨迹点数据结构"""
    vehicle_id: str
    timestamp: float
    x: float
    y: float
    theta: float  # 方向角
    velocity: float
    acceleration: float = 0.0
    steering: float = 0.0
    status: str = "active"  # active, completed, failed
    
    def to_dict(self):
        """转换为字典格式"""
        return {
            'vehicle_id': self.vehicle_id,
            'timestamp': self.timestamp,
            'x': self.x,
            'y': self.y,
            'theta': self.theta,
            'velocity': self.velocity,
            'acceleration': self.acceleration,
            'steering': self.steering,
            'status': self.status
        }

class OptimizedTrajectoryRecorder:
    """优化的轨迹记录器 - 高效数据管理和查询"""
    
    def __init__(self, bucket_size: float = 0.5):
        # 统一数据存储，避免重复
        self.vehicle_trajectories: Dict[str, List[TrajectoryPoint]] = {}
        
        # 时间桶索引：按时间区间分桶，提升查询效率
        self.bucket_size = bucket_size  # 桶大小(秒)
        self.time_buckets: Dict[int, List[Tuple[str, int]]] = {}  # 桶ID -> [(vehicle_id, point_index)]
        
        # 车辆元数据
        self.vehicle_metadata: Dict[str, Dict] = {}
        
        # 重规划事件统计 - 优化版
        self.replanning_events: Dict[str, int] = {
            'immediate_neighbor_change': 0,
            'trajectory_conflict': 0,
            'goal_blocked': 0,
            'other': 0
        }
        
        # 快照缓存机制 - 提升可视化性能
        self.snapshot_cache: Dict[float, Dict[str, TrajectoryPoint]] = {}
        self.cache_max_size = 1000  # 最大缓存条目数
        self.cache_hit_count = 0
        self.cache_miss_count = 0
        
        # 统计信息
        self.recording_start_time = None
        self.recording_end_time = None
        self.total_points = 0
        
        # 数据验证
        self.validation_enabled = True
        self.invalid_points_count = 0
        
    def start_recording(self):
        """开始记录"""
        self.recording_start_time = time.time()
        print(f"优化轨迹记录器开始记录: {time.strftime('%H:%M:%S')}")
    
    def register_vehicle(self, vehicle_id: str, metadata: Dict = None):
        """注册新车辆"""
        self.vehicle_metadata[vehicle_id] = {
            'spawn_time': time.time(),
            'status': 'active',
            'total_replanning_count': 0,
            'metadata': metadata or {}
        }
        self.vehicle_trajectories[vehicle_id] = []
        print(f"注册车辆: {vehicle_id}")
    
    def record_point(self, vehicle_id: str, current_state, sim_time: float, 
                    acceleration: float = 0.0, steering: float = 0.0, status: str = "active"):
        """记录单个轨迹点 - 优化版本"""
        if not current_state:
            return
            
        # 确保车辆已注册
        if vehicle_id not in self.vehicle_metadata:
            self.register_vehicle(vehicle_id)
        
        # 创建轨迹点
        point = TrajectoryPoint(
            vehicle_id=vehicle_id,
            timestamp=sim_time,
            x=current_state.x,
            y=current_state.y,
            theta=current_state.theta,
            velocity=current_state.v,
            acceleration=acceleration,
            steering=steering,
            status=status
        )
        
        # 数据验证
        if self.validation_enabled and not self._validate_point(point):
            self.invalid_points_count += 1
            return
        
        # 存储到统一数据结构
        self.vehicle_trajectories[vehicle_id].append(point)
        point_index = len(self.vehicle_trajectories[vehicle_id]) - 1
        
        # 更新时间桶索引
        bucket_id = int(sim_time // self.bucket_size)
        if bucket_id not in self.time_buckets:
            self.time_buckets[bucket_id] = []
        self.time_buckets[bucket_id].append((vehicle_id, point_index))
        
        self.total_points += 1
        
        # 清理过期缓存
        if len(self.snapshot_cache) > self.cache_max_size:
            self._cleanup_cache()
        
        # 定期输出统计
        if self.total_points % 500 == 0:
            cache_hit_rate = self.cache_hit_count / max(1, self.cache_hit_count + self.cache_miss_count) * 100
            print(f"已记录 {self.total_points} 个轨迹点, 缓存命中率: {cache_hit_rate:.1f}%")
    
    def _validate_point(self, point: TrajectoryPoint) -> bool:
        """数据点验证"""
        # 坐标合理性检查
        if not (-1000 <= point.x <= 1000 and -1000 <= point.y <= 1000):
            return False
        
        # 速度合理性检查
        if not (0 <= point.velocity <= 50):  # 最大50m/s
            return False
        
        # 时间单调性检查
        if self.vehicle_trajectories.get(point.vehicle_id):
            last_point = self.vehicle_trajectories[point.vehicle_id][-1]
            if point.timestamp < last_point.timestamp:
                return False
        
        return True
    
    def _cleanup_cache(self):
        """清理缓存，保留最近的条目"""
        if len(self.snapshot_cache) > self.cache_max_size:
            # 保留最近的条目
            sorted_keys = sorted(self.snapshot_cache.keys())
            keys_to_remove = sorted_keys[:-self.cache_max_size//2]
            for key in keys_to_remove:
                del self.snapshot_cache[key]
    
    def get_optimized_snapshot_at_time(self, target_time: float, tolerance: float = 0.1) -> Dict[str, TrajectoryPoint]:
        """高效的时间快照查询 - O(1)复杂度"""
        # 检查缓存
        cache_key = round(target_time / self.bucket_size) * self.bucket_size
        if cache_key in self.snapshot_cache:
            self.cache_hit_count += 1
            return self.snapshot_cache[cache_key]
        
        self.cache_miss_count += 1
        
        # 确定要检查的桶
        bucket_id = int(target_time // self.bucket_size)
        candidates = []
        
        # 检查目标桶和相邻桶
        for bid in range(bucket_id - 1, bucket_id + 2):
            if bid in self.time_buckets:
                candidates.extend(self.time_buckets[bid])
        
        # 在候选点中查找最佳匹配
        result = {}
        for vehicle_id, point_idx in candidates:
            if point_idx < len(self.vehicle_trajectories[vehicle_id]):
                point = self.vehicle_trajectories[vehicle_id][point_idx]
                time_diff = abs(point.timestamp - target_time)
                
                if time_diff <= tolerance:
                    if (vehicle_id not in result or 
                        time_diff < abs(result[vehicle_id].timestamp - target_time)):
                        result[vehicle_id] = point
        
        # 缓存结果
        self.snapshot_cache[cache_key] = result
        return result
    
    def record_replanning_event(self, vehicle_id: str, trigger_reason: str):
        """记录重规划事件"""
        if trigger_reason in self.replanning_events:
            self.replanning_events[trigger_reason] += 1
        else:
            self.replanning_events['other'] += 1
            
        # 更新车辆的重规划计数
        if vehicle_id in self.vehicle_metadata:
            self.vehicle_metadata[vehicle_id]['total_replanning_count'] += 1
    
    def mark_vehicle_completed(self, vehicle_id: str, completion_time: float):
        """标记车辆完成"""
        if vehicle_id in self.vehicle_metadata:
            self.vehicle_metadata[vehicle_id]['status'] = 'completed'
            self.vehicle_metadata[vehicle_id]['completion_time'] = completion_time
            print(f"车辆 {vehicle_id} 标记为完成")
    
    def get_vehicle_trajectory(self, vehicle_id: str) -> List[TrajectoryPoint]:
        """获取单个车辆的完整轨迹"""
        return self.vehicle_trajectories.get(vehicle_id, [])
    
    def get_all_trajectories(self) -> Dict[str, List[TrajectoryPoint]]:
        """获取所有车辆轨迹"""
        return self.vehicle_trajectories.copy()
    
    def get_time_range(self) -> Tuple[float, float]:
        """获取记录的时间范围"""
        all_times = []
        for trajectory in self.vehicle_trajectories.values():
            if trajectory:
                all_times.extend([point.timestamp for point in trajectory])
        
        if not all_times:
            return 0.0, 0.0
        
        return min(all_times), max(all_times)
    
    def get_statistics(self) -> Dict:
        """获取记录统计信息"""
        min_time, max_time = self.get_time_range()
        
        stats = {
            'total_vehicles': len(self.vehicle_trajectories),
            'total_points': self.total_points,
            'recording_duration': max_time - min_time if max_time > min_time else 0.0,
            'average_points_per_vehicle': self.total_points / max(1, len(self.vehicle_trajectories)),
            'time_range': (min_time, max_time),
            'vehicle_status': {},
            'replanning_statistics': dict(self.replanning_events),
            'cache_performance': {
                'hit_count': self.cache_hit_count,
                'miss_count': self.cache_miss_count,
                'hit_rate': self.cache_hit_count / max(1, self.cache_hit_count + self.cache_miss_count),
                'cache_size': len(self.snapshot_cache)
            },
            'data_quality': {
                'invalid_points': self.invalid_points_count,
                'validation_enabled': self.validation_enabled
            }
        }
        
        # 统计车辆状态
        for vehicle_id, metadata in self.vehicle_metadata.items():
            status = metadata['status']
            if status not in stats['vehicle_status']:
                stats['vehicle_status'][status] = 0
            stats['vehicle_status'][status] += 1
        
        return stats
    
    def export_to_json(self, filename: str):
        """导出轨迹数据到JSON文件"""
        export_data = {
            'metadata': {
                'recording_start_time': self.recording_start_time,
                'total_vehicles': len(self.vehicle_trajectories),
                'total_points': self.total_points,
                'data_type': 'optimized_trajectory_data',
                'statistics': self.get_statistics()
            },
            'vehicle_metadata': self.vehicle_metadata,
            'trajectories': {
                vehicle_id: [point.to_dict() for point in trajectory]
                for vehicle_id, trajectory in self.vehicle_trajectories.items()
            }
        }
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        print(f"优化轨迹数据已导出到: {filename}")
        return filename
    
    def stop_recording(self):
        """停止记录"""
        self.recording_end_time = time.time()
        duration = self.recording_end_time - (self.recording_start_time or self.recording_end_time)
        
        print(f"优化轨迹记录结束: 持续 {duration:.1f}s")
        print(f"  总计 {self.total_points} 个轨迹点")
        print(f"  记录 {len(self.vehicle_trajectories)} 辆车的轨迹")
        print(f"  发生 {sum(self.replanning_events.values())} 次重规划事件")
        print(f"  缓存命中率: {self.cache_hit_count / max(1, self.cache_hit_count + self.cache_miss_count) * 100:.1f}%")
        
        if self.invalid_points_count > 0:
            print(f"  过滤 {self.invalid_points_count} 个无效数据点")

# ================================================================================================
# Portal流量管理 (保持原有实现)
# ================================================================================================

class PortalFlowManager:
    """Portal流量管理器 - lifelong的核心创新"""
    
    def __init__(self, portals: List[Portal], vehicle_params):
        self.portals = {p.id: p for p in portals}
        self.vehicle_params = vehicle_params
        self.flow_history = defaultdict(list)
        self.portal_roles = self._assign_portal_roles()
        self.conflict_zones = self._identify_conflict_zones()
        
        # 流量统计
        self.total_spawned_at_portal = defaultdict(int)
        self.total_completed_at_portal = defaultdict(int)
        
    def _assign_portal_roles(self) -> Dict[int, str]:
        """根据位置分配portal角色"""
        roles = {}
        if not self.portals:
            return roles
            
        # 计算地图边界
        xs = [p.x for p in self.portals.values()]
        ys = [p.y for p in self.portals.values()]
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)
        
        for portal_id, portal in self.portals.items():
            if portal.x <= min_x + (max_x - min_x) * 0.25:
                roles[portal_id] = "west_entry"
            elif portal.x >= max_x - (max_x - min_x) * 0.25:
                roles[portal_id] = "east_entry"
            elif portal.y <= min_y + (max_y - min_y) * 0.25:
                roles[portal_id] = "south_entry"
            elif portal.y >= max_y - (max_y - min_y) * 0.25:
                roles[portal_id] = "north_entry"
            else:
                roles[portal_id] = "central"
        return roles
    
    def _identify_conflict_zones(self) -> List[Tuple[int, int]]:
        """识别潜在冲突区域的portal对"""
        conflicts = []
        portal_list = list(self.portals.values())
        
        for i, p1 in enumerate(portal_list):
            for j, p2 in enumerate(portal_list[i+1:], i+1):
                if self._trajectories_may_intersect(p1, p2):
                    conflicts.append((p1.id, p2.id))
        
        return conflicts
    
    def _trajectories_may_intersect(self, p1: Portal, p2: Portal) -> bool:
        """简单的轨迹相交预测"""
        angle_diff = abs(p1.theta - p2.theta)
        if angle_diff > math.pi:
            angle_diff = 2 * math.pi - angle_diff
        
        # 角度差在45-135度之间认为可能相交
        return math.pi/4 < angle_diff < 3*math.pi/4
    
    def update_portal_loads(self, active_vehicles: Dict, current_time: float):
        """更新Portal负载状态"""
        for portal in self.portals.values():
            load = self._calculate_portal_load(portal, active_vehicles)
            portal.current_load = load
            
            # 记录历史
            self.flow_history[portal.id].append((current_time, load))
            
            # 保持历史记录大小
            if len(self.flow_history[portal.id]) > 100:
                self.flow_history[portal.id] = self.flow_history[portal.id][-50:]
    
    def _calculate_portal_load(self, portal: Portal, active_vehicles: Dict) -> float:
        """计算portal负载"""
        nearby_vehicles = 0
        influence_radius = 15.0  # 影响半径
        
        for vehicle in active_vehicles.values():
            if hasattr(vehicle, 'current_state') and vehicle.current_state:
                distance = math.sqrt(
                    (vehicle.current_state.x - portal.x)**2 + 
                    (vehicle.current_state.y - portal.y)**2
                )
                if distance <= influence_radius:
                    nearby_vehicles += 1
        
        # 标准化负载值
        max_expected = 5  # 预期最大车辆数
        return min(1.0, nearby_vehicles / max_expected)
    
    def get_available_od_pairs(self, max_pairs: int = 3, 
                              exclude_overloaded: bool = True) -> List[Tuple[Portal, Portal]]:
        """获取可用的OD对 - lifelong的核心能力"""
        
        if exclude_overloaded:
            available_starts = [p for p in self.portals.values() if p.current_load < 0.7]
            available_ends = [p for p in self.portals.values() if p.current_load < 0.7]
        else:
            available_starts = list(self.portals.values())
            available_ends = list(self.portals.values())
        
        if len(available_starts) < 1 or len(available_ends) < 1:
            return []
        
        return self._generate_balanced_od_pairs(available_starts, available_ends, max_pairs)
    
    def _generate_balanced_od_pairs(self, starts: List[Portal], ends: List[Portal], 
                                max_pairs: int) -> List[Tuple[Portal, Portal]]:
        """生成平衡的OD对 - 修改版：避免选择离起点最近的两个portal作为终点"""
        od_pairs = []
        used_starts = set()
        used_ends = set()
        
        attempts = 0
        max_attempts = max_pairs * 5
        
        while len(od_pairs) < max_pairs and attempts < max_attempts:
            attempts += 1
            
            # 选择起点
            available_starts = [p for p in starts if p.id not in used_starts]
            if not available_starts:
                used_starts.clear()
                available_starts = starts
            
            start = random.choice(available_starts)
            
            # 选择终点 - 排除起点本身
            potential_ends = [p for p in ends 
                            if p.id != start.id and p.id not in used_ends]
            if not potential_ends:
                used_ends.clear()
                potential_ends = [p for p in ends if p.id != start.id]
            
            if not potential_ends:
                continue
            
            # 新增逻辑：排除离起点最近的两个portal
            if len(potential_ends) > 2:  # 只有当候选终点超过2个时才排除
                # 计算所有候选终点到起点的距离
                distances_with_portals = []
                for end in potential_ends:
                    distance = math.sqrt((start.x - end.x)**2 + (start.y - end.y)**2)
                    distances_with_portals.append((distance, end))
                
                # 按距离排序
                distances_with_portals.sort(key=lambda x: x[0])
                
                # 排除最近的两个portal，从第3个开始选择
                available_ends = [portal for _, portal in distances_with_portals[2:]]
                
                print(f"Portal {start.id}: 排除最近的2个portal，剩余候选终点数量: {len(available_ends)}")
            else:
                # 如果候选终点不足3个，则不排除（避免无可选项）
                available_ends = potential_ends
                print(f"Portal {start.id}: 候选终点不足3个({len(potential_ends)})，不排除最近portal")
            
            if not available_ends:
                continue
            
            # 距离和流向考虑 - 在排除最近portal后的候选中选择
            good_ends = []
            for end in available_ends:
                distance = math.sqrt((start.x - end.x)**2 + (start.y - end.y)**2)
                if 20 <= distance <= 120:  # 合理距离范围
                    if self._is_good_flow_direction(start, end):
                        good_ends.append(end)
            
            # 选择最终终点
            if good_ends:
                end = random.choice(good_ends)
                selection_reason = "距离和流向都合适"
            else:
                # 如果没有好的流向选择，从距离合适的中选择
                distance_suitable = [end for end in available_ends 
                                if 20 <= math.sqrt((start.x - end.x)**2 + (start.y - end.y)**2) <= 120]
                if distance_suitable:
                    end = random.choice(distance_suitable)
                    selection_reason = "距离合适但流向一般"
                else:
                    # 如果距离都不合适，就从所有可用终点中选择
                    end = random.choice(available_ends)
                    selection_reason = "距离和流向都一般，随机选择"
            
            # 计算最终选择的距离用于日志
            final_distance = math.sqrt((start.x - end.x)**2 + (start.y - end.y)**2)
            print(f"选择 Portal {start.id} -> Portal {end.id}, 距离: {final_distance:.1f}m, 原因: {selection_reason}")
            
            od_pairs.append((start, end))
            used_starts.add(start.id)
            used_ends.add(end.id)
        
        return od_pairs


    
    def _is_good_flow_direction(self, start: Portal, end: Portal) -> bool:
        """判断是否是好的流向"""
        start_role = self.portal_roles.get(start.id, "general")
        end_role = self.portal_roles.get(end.id, "general")
        
        # 优秀的流向组合
        excellent_pairs = [
            ("west_entry", "east_entry"), ("east_entry", "west_entry"),
            ("north_entry", "south_entry"), ("south_entry", "north_entry"),
        ]
        
        if (start_role, end_role) in excellent_pairs:
            return random.random() < 0.8
        
        # 避免相同角色的portal
        if start_role == end_role and start_role != "general":
            return random.random() < 0.3
        
        return random.random() < 0.6
    
    def get_portal_statistics(self) -> Dict:
        """获取Portal统计信息"""
        stats = {
            'total_portals': len(self.portals),
            'average_load': sum(p.current_load for p in self.portals.values()) / len(self.portals),
            'high_load_portals': len([p for p in self.portals.values() if p.current_load > 0.7]),
            'available_portals': len([p for p in self.portals.values() if p.is_available()]),
        }
        
        # 按角色统计
        role_stats = defaultdict(int)
        role_loads = defaultdict(list)
        for portal in self.portals.values():
            role = self.portal_roles.get(portal.id, "general")
            role_stats[role] += 1
            role_loads[role].append(portal.current_load)
        
        stats['roles'] = dict(role_stats)
        stats['role_average_loads'] = {
            role: sum(loads)/len(loads) if loads else 0.0 
            for role, loads in role_loads.items()
        }
        
        return stats

# ================================================================================================
# 波次控制器 (保持原有实现)
# ================================================================================================

class WaveController:
    """波次控制器 - 智能波次生成策略"""
    
    def __init__(self, vehicle_params):
        self.vehicle_params = vehicle_params
        self.current_wave = 0
        self.last_wave_time = 0.0
        
        # 自适应参数
        self.base_wave_size = 3
        self.base_interval = 8.0
        self.adaptive_sizing = True
        self.wave_history = []
        
        # 性能统计
        self.total_waves = 0
        self.successful_waves = 0
        
    def should_generate_wave(self, active_count: int, system_load: float, 
                           current_time: float, max_vehicles: int = 6) -> bool:
        """判断是否应该生成新波次"""
        time_since_last = current_time - self.last_wave_time
        
        # 基本约束检查
        if active_count >= max_vehicles:
            return False
        
        if system_load > 0.8:  # 系统负载过高
            return False
        
        # 自适应时间间隔
        if active_count <= 2:
            return time_since_last > 3.0  # 车辆很少时快速生成
        elif active_count <= 4:
            return time_since_last > self.base_interval
        else:
            return time_since_last > self.base_interval * 1.5
    
    def generate_wave_spec(self, portal_manager: PortalFlowManager, 
                          current_time: float) -> Optional[WaveSpec]:
        """生成波次规格"""
        self.current_wave += 1
        wave_id = f"wave_{self.current_wave}"
        
        # 自适应波次大小
        if self.adaptive_sizing:
            system_load = sum(p.current_load for p in portal_manager.portals.values()) / len(portal_manager.portals)
            if system_load > 0.6:
                wave_size = max(2, self.base_wave_size - 1)
            else:
                wave_size = min(5, self.base_wave_size + 1)
        else:
            wave_size = self.base_wave_size
        
        # 获取OD对
        od_pairs = portal_manager.get_available_od_pairs(max_pairs=wave_size)
        
        if not od_pairs:
            return None
        
        # 创建波次规格
        wave_spec = WaveSpec(
            wave_id=wave_id,
            spawn_time=current_time,
            od_pairs=od_pairs,
            wave_size=len(od_pairs)
        )
        
        # 记录历史
        self.wave_history.append({
            'wave_id': wave_id,
            'time': current_time,
            'size': len(od_pairs),
            'od_pairs': [(s.id, e.id) for s, e in od_pairs]
        })
        
        self.last_wave_time = current_time
        self.total_waves += 1
        
        return wave_spec
    
    def update_wave_success(self, wave_id: str, success_count: int, total_count: int):
        """更新波次成功统计"""
        if success_count > 0:
            self.successful_waves += 1
            
        # 自适应调整
        success_rate = success_count / max(1, total_count)
        if success_rate < 0.5:
            # 成功率低，减小波次大小
            self.base_wave_size = max(2, self.base_wave_size - 1)
            self.base_interval *= 1.2
        elif success_rate > 0.8:
            # 成功率高，可以增大波次
            self.base_wave_size = min(5, self.base_wave_size + 1)
            self.base_interval *= 0.9
    
    def get_wave_statistics(self) -> Dict:
        """获取波次统计"""
        return {
            'total_waves': self.total_waves,
            'successful_waves': self.successful_waves,
            'success_rate': self.successful_waves / max(1, self.total_waves),
            'current_wave_size': self.base_wave_size,
            'current_interval': self.base_interval,
            'recent_waves': self.wave_history[-10:] if self.wave_history else []
        }

# ================================================================================================
# 持续仿真管理器 (保持原有实现)
# ================================================================================================

class ContinuousSimulationManager:
    """持续仿真管理器"""
    
    def __init__(self, max_total_vehicles: int = 30):
        self.max_total_vehicles = max_total_vehicles
        self.total_spawned = 0
        self.total_completed = 0
        self.active_vehicles = {}
        self.completed_vehicles = []
        
        # 性能统计
        self.simulation_start_time = None
        self.completion_times = []
        self.average_travel_time = 0.0
        
    def should_continue_simulation(self, current_time: float, duration: float) -> bool:
        """判断仿真是否应该继续"""
        # 时间限制
        if current_time >= duration:
            return False
        
        # 车辆数量限制
        if self.total_spawned >= self.max_total_vehicles:
            # 如果还有活跃车辆，继续仿真直到完成
            return len(self.active_vehicles) > 0
        
        return True
    
    def register_vehicle_spawn(self, vehicle_id: str, spawn_time: float):
        """注册车辆生成"""
        self.total_spawned += 1
        self.active_vehicles[vehicle_id] = spawn_time
        
        if self.simulation_start_time is None:
            self.simulation_start_time = spawn_time
    
    def register_vehicle_completion(self, vehicle_id: str, completion_time: float, 
                                  spawn_time: float):
        """注册车辆完成"""
        if vehicle_id in self.active_vehicles:
            del self.active_vehicles[vehicle_id]
            
        self.total_completed += 1
        travel_time = completion_time - spawn_time
        self.completion_times.append(travel_time)
        
        # 更新平均行程时间
        if self.completion_times:
            self.average_travel_time = sum(self.completion_times) / len(self.completion_times)
    
    def check_vehicle_completion(self, vehicle, current_time: float) -> bool:
        """检查车辆是否完成"""
        if not hasattr(vehicle, 'current_state') or not vehicle.current_state:
            return False
        
        if not hasattr(vehicle, 'goal_state') or not vehicle.goal_state:
            return False
        
        # 距离检查
        distance_to_goal = math.sqrt(
            (vehicle.current_state.x - vehicle.goal_state.x)**2 +
            (vehicle.current_state.y - vehicle.goal_state.y)**2
        )
        
        if distance_to_goal < 3.0:
            return True
        
        # 轨迹时间检查
        if hasattr(vehicle, 'trajectory') and vehicle.trajectory:
            last_state = vehicle.trajectory[-1]
            if current_time >= last_state.t - 0.5:
                return True
        
        return False
    
    def get_simulation_statistics(self) -> Dict:
        """获取仿真统计"""
        efficiency = (self.total_completed / max(1, self.total_spawned)) * 100
        
        stats = {
            'total_spawned': self.total_spawned,
            'total_completed': self.total_completed,
            'active_count': len(self.active_vehicles),
            'completion_rate': efficiency,
            'average_travel_time': self.average_travel_time,
        }
        
        if self.simulation_start_time and self.completion_times:
            elapsed_time = max(self.completion_times) if self.completion_times else 0
            if elapsed_time > 0:
                stats['throughput'] = self.total_completed / elapsed_time * 60  # 车辆/分钟
        
        return stats

# ================================================================================================
# 实用工具函数 (保持原有实现)
# ================================================================================================

def extract_portals_from_map_data(map_data: Dict) -> List[Portal]:
    """从地图数据提取Portal"""
    portals = []
    
    if "portals" in map_data and map_data["portals"]:
        for p in map_data["portals"]:
            portal = Portal(
                id=int(p["id"]),
                x=float(p["x"]), 
                y=float(p["y"]),
                theta=float(p.get("theta", 0.0)),
                role=p.get("role", "general"),
                capacity=int(p.get("capacity", 3))
            )
            portals.append(portal)
    elif "teleport_points" in map_data and map_data["teleport_points"]:
        for tp in map_data["teleport_points"]:
            portal = Portal(
                id=int(tp["id"]),
                x=float(tp["x"]),
                y=float(tp["y"]),
                theta=float(tp.get("theta", 0.0)),
                capacity=int(tp.get("capacity", 3))
            )
            portals.append(portal)
    
    return portals

def create_test_portal_map(size: int = 100) -> Dict:
    """创建测试Portal地图"""
    test_map = {
        "map_name": "test_portal_map",
        "size": size,
        "grid": [[0 for _ in range(size)] for _ in range(size)],
        "portals": [
            {"id": 1, "x": 10, "y": 10, "theta": 0, "role": "west_entry"},
            {"id": 2, "x": 90, "y": 10, "theta": math.pi, "role": "east_entry"},
            {"id": 3, "x": 90, "y": 90, "theta": math.pi, "role": "east_entry"},
            {"id": 4, "x": 10, "y": 90, "theta": 0, "role": "west_entry"},
            {"id": 5, "x": 50, "y": 20, "theta": math.pi/2, "role": "central"},
            {"id": 6, "x": 50, "y": 80, "theta": -math.pi/2, "role": "central"}
        ]
    }
    
    # 添加一些障碍物
    for i in range(40, 60):
        for j in range(40, 60):
            if i == 50 or j == 50:  # 留出通道
                continue
            test_map["grid"][j][i] = 1
    
    return test_map

def print_lifelong_system_info():
    """打印lifelong系统信息"""
    print("Lifelong Core 功能模块 v3.0 (优化版 - 高效轨迹记录器)")
    print("=" * 60)
    print("核心功能:")
    print("  - Portal流量管理和负载均衡")
    print("  - 智能波次生成和自适应调整")
    print("  - 持续仿真生命周期管理")
    print("  - 多维度统计和性能监控")
    print("  - 优化轨迹记录和数据管理")
    print("  - 时间桶索引和缓存加速")
    print("  - 并行数据处理支持")
    print("  - 完整的数据导出功能")
    print("=" * 60)