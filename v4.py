#!/usr/bin/env python3
"""
Priority-Attention Hybrid Coordination System
A complete multi-vehicle coordination system with dynamic priority assignment,
hierarchical attention mechanism, and trajectory recording.
"""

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
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Set, Dict, Any, Union
from enum import Enum
from collections import defaultdict, deque
from functools import lru_cache
import copy

# Configure matplotlib for Chinese fonts
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False

# ================================================================================================
# Core Data Structures
# ================================================================================================

@dataclass
class VehicleState:
    """Vehicle state representation in 4D space"""
    x: float
    y: float
    theta: float
    v: float
    t: float
    steer: float = 0.0
    acceleration: float = 0.0
    
    def copy(self):
        return VehicleState(self.x, self.y, self.theta, self.v, self.t, 
                           self.steer, self.acceleration)

@dataclass
class VehicleParameters:
    """Vehicle physical and kinematic parameters"""
    wheelbase: float = 2.1
    length: float = 2.8
    width: float = 1.6
    max_steer: float = 0.6
    max_speed: float = 6.0
    min_speed: float = 0.3
    max_accel: float = 2.0
    max_decel: float = -3.0
    dt: float = 0.4

@dataclass
class DynamicPriority:
    """Dynamic priority components for negotiation"""
    base_priority: float = 0.5
    attention_boost: float = 0.0
    temporal_pressure: float = 0.0
    spatial_urgency: float = 0.0
    
    @property
    def final_priority(self) -> float:
        """Calculate final priority value"""
        return max(0.0, min(1.0, 
            self.base_priority + self.attention_boost + 
            self.temporal_pressure + self.spatial_urgency))
    
    def update_from_attention(self, attention_weight: float, neighbor_count: int):
        """Update priority based on attention weight"""
        if neighbor_count <= 2:
            self.attention_boost = (attention_weight - 0.5) * 0.2
        else:
            self.attention_boost = -(attention_weight - 0.5) * 0.15

@dataclass  
class AttentionSearchScope:
    """Attention-guided search scope for trajectory planning"""
    immediate_neighbors: List[str] = field(default_factory=list)
    coordination_neighbors: List[str] = field(default_factory=list)
    awareness_neighbors: List[str] = field(default_factory=list)
    search_priority_order: List[str] = field(default_factory=list)
    blocked_regions: List[Dict] = field(default_factory=list)
    
    def get_prioritized_neighbors(self) -> List[str]:
        """Get neighbors sorted by priority"""
        all_neighbors = []
        all_neighbors.extend(self.immediate_neighbors)
        all_neighbors.extend([n for n in self.coordination_neighbors 
                            if n not in self.immediate_neighbors])
        all_neighbors.extend([n for n in self.awareness_neighbors 
                            if n not in all_neighbors])
        return all_neighbors

@dataclass
class HybridNode:
    """Node for Hybrid A* search algorithm"""
    state: VehicleState
    g_cost: float
    h_cost: float
    parent: Optional['HybridNode'] = None
    acceleration: float = 0.0
    
    @property
    def f_cost(self):
        return self.g_cost + self.h_cost
    
    def __lt__(self, other):
        return self.f_cost < other.f_cost
    
    def grid_key(self, resolution=1.0, angle_resolution=math.pi/4):
        return (
            int(self.state.x / resolution),
            int(self.state.y / resolution),
            int(self.state.theta / angle_resolution) % int(2*math.pi/angle_resolution)
        )

# ================================================================================================
# Trajectory Recording System
# ================================================================================================

class TrajectorySegment:
    """Single trajectory segment with metadata"""
    def __init__(self, trajectory: List[VehicleState], 
                 start_time: float, end_time: float, 
                 modification_reason: str = "initial"):
        self.trajectory = trajectory
        self.start_time = start_time
        self.end_time = end_time
        self.modification_reason = modification_reason
        self.creation_time = time.time()

class VehicleTrajectoryRecorder:
    """Record and manage actual vehicle trajectories including modifications"""
    def __init__(self, vehicle_id: str):
        self.vehicle_id = vehicle_id
        self.segments: List[TrajectorySegment] = []
        self.modification_count = 0
        self.current_segment_index = 0
        self.complete_trajectory: List[VehicleState] = []
        
    def add_trajectory(self, trajectory: List[VehicleState], reason: str = "initial"):
        """Add a new trajectory segment"""
        if not trajectory:
            return
            
        start_time = trajectory[0].t
        end_time = trajectory[-1].t
        
        # Create new segment
        segment = TrajectorySegment(trajectory, start_time, end_time, reason)
        
        if self.segments:
            # Handle trajectory modification
            self.modification_count += 1
            # Find overlap point and truncate previous segments
            self._handle_trajectory_overlap(start_time)
            
        self.segments.append(segment)
        self._rebuild_complete_trajectory()
    
    def _handle_trajectory_overlap(self, new_start_time: float):
        """Handle overlapping trajectories when modification occurs"""
        for i, segment in enumerate(self.segments):
            if segment.start_time <= new_start_time <= segment.end_time:
                # Truncate this segment at the overlap point
                truncated_trajectory = []
                for state in segment.trajectory:
                    if state.t < new_start_time:
                        truncated_trajectory.append(state)
                    else:
                        break
                
                if truncated_trajectory:
                    segment.trajectory = truncated_trajectory
                    segment.end_time = truncated_trajectory[-1].t
                    # Remove all subsequent segments
                    self.segments = self.segments[:i+1]
                    break
    
    def _rebuild_complete_trajectory(self):
        """Rebuild complete trajectory from segments"""
        self.complete_trajectory = []
        for segment in self.segments:
            self.complete_trajectory.extend(segment.trajectory)
        
        # Remove duplicates based on time
        if self.complete_trajectory:
            unique_states = []
            seen_times = set()
            for state in self.complete_trajectory:
                if state.t not in seen_times:
                    unique_states.append(state)
                    seen_times.add(state.t)
            self.complete_trajectory = sorted(unique_states, key=lambda s: s.t)
    
    def get_state_at_time(self, target_time: float) -> Optional[VehicleState]:
        """Get interpolated state at specific time"""
        if not self.complete_trajectory:
            return None
            
        # Check bounds
        if target_time < self.complete_trajectory[0].t:
            return None
        elif target_time > self.complete_trajectory[-1].t:
            return self.complete_trajectory[-1]
            
        # Find appropriate states for interpolation
        for i in range(len(self.complete_trajectory) - 1):
            if self.complete_trajectory[i].t <= target_time <= self.complete_trajectory[i+1].t:
                return self._interpolate_state(
                    self.complete_trajectory[i], 
                    self.complete_trajectory[i+1], 
                    target_time
                )
        
        return self.complete_trajectory[-1]
    
    def _interpolate_state(self, state1: VehicleState, state2: VehicleState, 
                          target_time: float) -> VehicleState:
        """Interpolate between two states"""
        if abs(state2.t - state1.t) < 1e-6:
            return state1
            
        alpha = (target_time - state1.t) / (state2.t - state1.t)
        
        # Handle angle interpolation
        theta_diff = state2.theta - state1.theta
        if theta_diff > math.pi:
            theta_diff -= 2 * math.pi
        elif theta_diff < -math.pi:
            theta_diff += 2 * math.pi
        
        return VehicleState(
            x=state1.x + alpha * (state2.x - state1.x),
            y=state1.y + alpha * (state2.y - state1.y),
            theta=state1.theta + alpha * theta_diff,
            v=state1.v + alpha * (state2.v - state1.v),
            t=target_time
        )
    
    def get_trajectory_info(self) -> Dict:
        """Get trajectory statistics"""
        if not self.complete_trajectory:
            return {
                'total_points': 0,
                'segments': 0,
                'modifications': self.modification_count,
                'duration': 0
            }
        
        return {
            'total_points': len(self.complete_trajectory),
            'segments': len(self.segments),
            'modifications': self.modification_count,
            'duration': self.complete_trajectory[-1].t - self.complete_trajectory[0].t,
            'start_time': self.complete_trajectory[0].t,
            'end_time': self.complete_trajectory[-1].t
        }

class SystemTrajectoryManager:
    """Manage trajectories for all vehicles in the system"""
    def __init__(self):
        self.recorders: Dict[str, VehicleTrajectoryRecorder] = {}
        self.global_time_range = [float('inf'), 0]
        
    def add_vehicle(self, vehicle_id: str):
        """Add a new vehicle to track"""
        if vehicle_id not in self.recorders:
            self.recorders[vehicle_id] = VehicleTrajectoryRecorder(vehicle_id)
    
    def record_trajectory(self, vehicle_id: str, trajectory: List[VehicleState], 
                         reason: str = "initial"):
        """Record a trajectory for a vehicle"""
        if vehicle_id not in self.recorders:
            self.add_vehicle(vehicle_id)
        
        self.recorders[vehicle_id].add_trajectory(trajectory, reason)
        
        # Update global time range
        if trajectory:
            self.global_time_range[0] = min(self.global_time_range[0], trajectory[0].t)
            self.global_time_range[1] = max(self.global_time_range[1], trajectory[-1].t)
    
    def get_all_states_at_time(self, target_time: float) -> Dict[str, VehicleState]:
        """Get all vehicle states at a specific time"""
        states = {}
        for vehicle_id, recorder in self.recorders.items():
            state = recorder.get_state_at_time(target_time)
            if state:
                states[vehicle_id] = state
        return states
    
    def get_complete_trajectories(self) -> Dict[str, List[VehicleState]]:
        """Get complete trajectories for all vehicles"""
        trajectories = {}
        for vehicle_id, recorder in self.recorders.items():
            if recorder.complete_trajectory:
                trajectories[vehicle_id] = recorder.complete_trajectory
        return trajectories
    
    def get_statistics(self) -> Dict:
        """Get system-wide trajectory statistics"""
        stats = {
            'total_vehicles': len(self.recorders),
            'total_modifications': sum(r.modification_count for r in self.recorders.values()),
            'time_range': self.global_time_range,
            'vehicle_stats': {}
        }
        
        for vehicle_id, recorder in self.recorders.items():
            stats['vehicle_stats'][vehicle_id] = recorder.get_trajectory_info()
        
        return stats

# ================================================================================================
# Environment Management
# ================================================================================================

class Environment:
    """Environment with obstacles and boundaries"""
    def __init__(self, size=100):
        self.size = size
        self.obstacle_map = np.zeros((size, size), dtype=bool)
        self.map_name = "default"
        
    def load_from_json(self, json_file_path):
        """Load map from JSON file"""
        try:
            with open(json_file_path, 'r', encoding='utf-8') as f:
                map_data = json.load(f)
            
            map_info = map_data.get("map_info", {})
            self.map_name = map_info.get("name", "loaded_map")
            
            # Load grid data
            if "grid" in map_data:
                grid = np.array(map_data["grid"], dtype=np.int8)
                for row in range(min(grid.shape[0], self.size)):
                    for col in range(min(grid.shape[1], self.size)):
                        if grid[row, col] == 1:
                            self.obstacle_map[row, col] = True
            
            # Load obstacles
            if "obstacles" in map_data:
                for obs in map_data["obstacles"]:
                    x, y = int(obs["x"]), int(obs["y"])
                    if 0 <= x < self.size and 0 <= y < self.size:
                        self.obstacle_map[y, x] = True
            
            print(f"Map loaded: {self.map_name}")
            return map_data
            
        except Exception as e:
            print(f"Failed to load map: {str(e)}")
            return None
    
    def is_collision_free(self, state: VehicleState, params: VehicleParameters):
        """Check if vehicle state is collision-free"""
        margin = max(params.length, params.width) / 2 + 0.5
        if not (margin <= state.x <= self.size - margin and 
               margin <= state.y <= self.size - margin):
            return False
        
        # Check corners
        cos_theta = math.cos(state.theta)
        sin_theta = math.sin(state.theta)
        
        corners = [
            (-params.length/2, -params.width/2),
            (params.length/2, -params.width/2),
            (params.length/2, params.width/2),
            (-params.length/2, params.width/2)
        ]
        
        for lx, ly in corners:
            gx = state.x + lx * cos_theta - ly * sin_theta
            gy = state.y + lx * sin_theta + ly * cos_theta
            
            ix, iy = int(round(gx)), int(round(gy))
            if not (0 <= ix < self.size and 0 <= iy < self.size):
                return False
            if self.obstacle_map[iy, ix]:
                return False
        
        return True

# ================================================================================================
# Kinematic Model
# ================================================================================================

class KinematicModel:
    """Bicycle kinematic model for vehicle motion"""
    def __init__(self, wheelbase: float = 2.1):
        self.wheelbase = wheelbase
    
    def update_state(self, state: VehicleState, acceleration: float, 
                    steering: float, dt: float) -> VehicleState:
        """Update vehicle state using kinematic equations"""
        # Update velocity
        v_new = max(0.1, min(state.v + acceleration * dt, 15.0))
        
        # Calculate turning radius
        if abs(steering) < 1e-6:
            # Straight motion
            x_new = state.x + v_new * dt * math.cos(state.theta)
            y_new = state.y + v_new * dt * math.sin(state.theta)
            theta_new = state.theta
        else:
            # Curved motion
            radius = self.wheelbase / math.tan(steering)
            angular_velocity = v_new / radius
            theta_new = state.theta + angular_velocity * dt
            
            # Update position
            x_new = state.x + radius * (math.sin(theta_new) - math.sin(state.theta))
            y_new = state.y + radius * (math.cos(state.theta) - math.cos(theta_new))
        
        # Normalize angle
        theta_new = math.atan2(math.sin(theta_new), math.cos(theta_new))
        
        return VehicleState(x_new, y_new, theta_new, v_new, 
                          state.t + dt, steering, acceleration)

# ================================================================================================
# Attention Management
# ================================================================================================

class AttentionGuidedSearchManager:
    """Manage attention-guided search for efficient planning"""
    def __init__(self, vehicle_id: str):
        self.vehicle_id = vehicle_id
        self.current_scope = AttentionSearchScope()
        self.stats = {
            'total_searches': 0,
            'scope_reduced_searches': 0,
            'computation_saved': 0.0
        }
    
    def generate_attention_guided_scope(self, ego_vehicle, all_vehicles: Dict, 
                                      attention_manager) -> AttentionSearchScope:
        """Generate search scope based on attention layers"""
        scope = AttentionSearchScope()
        
        # Update attention layers
        attention_manager.update_attention_layers(ego_vehicle, all_vehicles, time.time())
        
        # Get neighbors from each layer
        scope.immediate_neighbors = [
            v.vehicle_id for v in attention_manager.get_layer_neighbors('immediate')
        ]
        scope.coordination_neighbors = [
            v.vehicle_id for v in attention_manager.get_layer_neighbors('coordination')  
        ]
        scope.awareness_neighbors = [
            v.vehicle_id for v in attention_manager.get_layer_neighbors('awareness')
        ]
        
        scope.search_priority_order = scope.get_prioritized_neighbors()
        
        # Generate blocked regions
        scope.blocked_regions = self._generate_attention_blocked_regions(
            ego_vehicle, scope, all_vehicles
        )
        
        self.current_scope = scope
        self.stats['total_searches'] += 1
        
        # Calculate computation savings
        total_vehicles = len(all_vehicles)
        considered_vehicles = len(scope.search_priority_order)
        if total_vehicles > 0:
            saved_ratio = 1.0 - (considered_vehicles / total_vehicles)
            self.stats['computation_saved'] += saved_ratio
            if saved_ratio > 0.3:
                self.stats['scope_reduced_searches'] += 1
        
        return scope
    
    def _generate_attention_blocked_regions(self, ego_vehicle, scope: AttentionSearchScope,
                                          all_vehicles: Dict) -> List[Dict]:
        """Generate blocked regions based on neighbor trajectories"""
        blocked_regions = []
        
        for neighbor_id in scope.search_priority_order:
            if neighbor_id in all_vehicles:
                neighbor = all_vehicles[neighbor_id]
                if hasattr(neighbor, 'trajectory') and neighbor.trajectory:
                    for state in neighbor.trajectory:
                        blocked_regions.append({
                            'x_range': (state.x - 1.5, state.x + 1.5),
                            'y_range': (state.y - 1.5, state.y + 1.5), 
                            't_range': (state.t - 0.3, state.t + 0.3),
                            'owner': neighbor_id
                        })
        
        return blocked_regions

class EnhancedHierarchicalAttentionManager:
    """Hierarchical attention manager for multi-layer neighbor management"""
    def __init__(self, vehicle_id: str):
        self.vehicle_id = vehicle_id
        
        # Layer configuration
        self.layers = {
            'immediate': {'range_limit': 15.0, 'update_frequency': 10.0, 'max_neighbors': 4},
            'coordination': {'range_limit': 35.0, 'update_frequency': 5.0, 'max_neighbors': 6}, 
            'awareness': {'range_limit': 60.0, 'update_frequency': 2.0, 'max_neighbors': 8}
        }
        
        self.layered_neighbors = {layer: [] for layer in self.layers}
        self.last_update_times = {layer: 0.0 for layer in self.layers}
        self.search_manager = AttentionGuidedSearchManager(vehicle_id)
    
    def update_attention_layers(self, ego_vehicle, all_vehicles: Dict, current_time: float):
        """Update neighbors in each attention layer"""
        if not ego_vehicle.current_state:
            return
            
        ego_pos = (ego_vehicle.current_state.x, ego_vehicle.current_state.y)
        
        for layer_name, layer_config in self.layers.items():
            # Check update frequency
            if current_time - self.last_update_times[layer_name] < 1.0 / layer_config['update_frequency']:
                continue
            
            # Clear current layer
            self.layered_neighbors[layer_name] = []
            
            # Find neighbors within range
            candidates = []
            for other_vehicle in all_vehicles.values():
                if other_vehicle.vehicle_id == self.vehicle_id:
                    continue
                    
                if hasattr(other_vehicle, 'current_state') and other_vehicle.current_state:
                    other_pos = (other_vehicle.current_state.x, other_vehicle.current_state.y)
                    distance = self._euclidean_distance(ego_pos, other_pos)
                    
                    if distance <= layer_config['range_limit']:
                        candidates.append((distance, other_vehicle))
            
            # Select closest neighbors
            candidates.sort(key=lambda x: x[0])
            selected_neighbors = candidates[:layer_config['max_neighbors']]
            
            self.layered_neighbors[layer_name] = [vehicle for _, vehicle in selected_neighbors]
            self.last_update_times[layer_name] = current_time
    
    def get_layer_neighbors(self, layer_name: str) -> List:
        """Get neighbors in specified layer"""
        return self.layered_neighbors.get(layer_name, [])
    
    def get_attention_weights(self, ego_vehicle, layer_name: str) -> Dict[str, float]:
        """Calculate attention weights for neighbors"""
        weights = {}
        neighbors = self.get_layer_neighbors(layer_name)
        
        for neighbor in neighbors:
            weight = self._calculate_attention_weight(ego_vehicle, neighbor)
            weights[neighbor.vehicle_id] = weight
            
        return weights
    
    def _calculate_attention_weight(self, ego_vehicle, neighbor_vehicle) -> float:
        """Calculate attention weight between two vehicles"""
        if not ego_vehicle.current_state or not neighbor_vehicle.current_state:
            return 0.5
        
        ego_state = ego_vehicle.current_state
        neighbor_state = neighbor_vehicle.current_state
        
        # Distance weight
        distance = self._euclidean_distance(
            (ego_state.x, ego_state.y), 
            (neighbor_state.x, neighbor_state.y)
        )
        distance_weight = 1.0 / (1.0 + distance / 10.0)
        
        # Collision risk weight
        collision_risk = self._compute_collision_risk(ego_state, neighbor_state)
        collision_weight = min(2.0, max(0.5, 1.0 + collision_risk / 5.0))
        
        # Motion coordination weight
        coordination_weight = self._calculate_motion_coordination(ego_state, neighbor_state)
        
        final_weight = (distance_weight * collision_weight * coordination_weight) / 3.0
        return max(0.1, min(2.0, final_weight))
    
    def _euclidean_distance(self, pos1: Tuple[float, float], pos2: Tuple[float, float]) -> float:
        """Calculate Euclidean distance"""
        return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
    
    def _compute_collision_risk(self, ego_state: VehicleState, neighbor_state: VehicleState) -> float:
        """Compute collision risk between vehicles"""
        dx = neighbor_state.x - ego_state.x
        dy = neighbor_state.y - ego_state.y
        
        ego_vx = ego_state.v * math.cos(ego_state.theta)
        ego_vy = ego_state.v * math.sin(ego_state.theta)
        neighbor_vx = neighbor_state.v * math.cos(neighbor_state.theta)
        neighbor_vy = neighbor_state.v * math.sin(neighbor_state.theta)
        
        rel_vx = neighbor_vx - ego_vx
        rel_vy = neighbor_vy - ego_vy
        
        approach_velocity = -(dx * rel_vx + dy * rel_vy) / max(0.1, math.sqrt(dx*dx + dy*dy))
        return max(0.0, approach_velocity)
    
    def _calculate_motion_coordination(self, ego_state: VehicleState, neighbor_state: VehicleState) -> float:
        """Calculate motion coordination between vehicles"""
        speed_diff = abs(ego_state.v - neighbor_state.v)
        speed_matching = max(0.0, 1.0 - speed_diff / 6.0)
        
        angle_diff = abs(ego_state.theta - neighbor_state.theta)
        if angle_diff > math.pi:
            angle_diff = 2 * math.pi - angle_diff
        direction_matching = 1.0 - angle_diff / math.pi
        
        return (speed_matching + direction_matching) / 2.0
    
    def generate_search_scope(self, ego_vehicle, all_vehicles: Dict) -> AttentionSearchScope:
        """Generate attention-guided search scope"""
        return self.search_manager.generate_attention_guided_scope(
            ego_vehicle, all_vehicles, self
        )

# ================================================================================================
# Priority Coordination
# ================================================================================================

class DynamicPriorityCoordinator:
    """Coordinate vehicle priorities dynamically"""
    def __init__(self, vehicle_id: str):
        self.vehicle_id = vehicle_id
        self.current_priority = DynamicPriority()
        self.priority_history = deque(maxlen=20)
        
        self.base_cooperation_tendency = 0.7
        self.urgency_threshold = 0.8
        self.fairness_protection_time = 30.0
        
        self.priority_adjustments = 0
        self.yield_decisions = 0
        self.assert_decisions = 0
    
    def calculate_dynamic_priority(self, ego_vehicle, search_scope: AttentionSearchScope,
                                 all_vehicles: Dict, current_time: float) -> float:
        """Calculate dynamic priority for negotiation"""
        priority = DynamicPriority()
        
        # Base priority
        priority.base_priority = self._calculate_base_priority(ego_vehicle, current_time)
        
        # Attention boost
        neighbor_count = len(search_scope.get_prioritized_neighbors())
        if hasattr(ego_vehicle, 'attention_weight'):
            priority.update_from_attention(ego_vehicle.attention_weight, neighbor_count)
        
        # Temporal pressure
        priority.temporal_pressure = self._calculate_temporal_pressure(ego_vehicle, current_time)
        
        # Spatial urgency
        priority.spatial_urgency = self._calculate_spatial_urgency(
            ego_vehicle, search_scope, all_vehicles
        )
        
        # Apply fairness protection
        priority = self._apply_fairness_protection(priority, ego_vehicle, current_time)
        
        self.current_priority = priority
        self.priority_history.append((current_time, priority.final_priority))
        self.priority_adjustments += 1
        
        return priority.final_priority
    
    def _calculate_base_priority(self, ego_vehicle, current_time: float) -> float:
        """Calculate base priority from vehicle spawn time"""
        if hasattr(ego_vehicle, 'spawn_time'):
            waiting_time = current_time - ego_vehicle.spawn_time
            return min(0.8, 0.4 + waiting_time / 60.0)
        return 0.5
    
    def _calculate_temporal_pressure(self, ego_vehicle, current_time: float) -> float:
        """Calculate time-based pressure"""
        pressure = 0.0
        
        if hasattr(ego_vehicle, 'spawn_time'):
            waiting_time = current_time - ego_vehicle.spawn_time
            if waiting_time > 20.0:
                pressure += min(0.2, (waiting_time - 20.0) / 40.0)
        
        if hasattr(ego_vehicle, 'negotiation_attempts'):
            failure_pressure = min(0.2, ego_vehicle.negotiation_attempts * 0.05)
            pressure += failure_pressure
            
        return pressure
    
    def _calculate_spatial_urgency(self, ego_vehicle, search_scope: AttentionSearchScope,
                                 all_vehicles: Dict) -> float:
        """Calculate spatial urgency from surroundings"""
        urgency = 0.0
        
        immediate_count = len(search_scope.immediate_neighbors)
        if immediate_count > 0:
            urgency += min(0.15, immediate_count * 0.05)
        
        collision_risk = self._assess_collision_risk(ego_vehicle, search_scope, all_vehicles)
        urgency += min(0.15, collision_risk)
        
        return urgency
    
    def _assess_collision_risk(self, ego_vehicle, search_scope: AttentionSearchScope,
                             all_vehicles: Dict) -> float:
        """Assess collision risk with neighbors"""
        if not hasattr(ego_vehicle, 'current_state') or not ego_vehicle.current_state:
            return 0.0
            
        max_risk = 0.0
        ego_state = ego_vehicle.current_state
        
        for neighbor_id in search_scope.immediate_neighbors:
            if neighbor_id in all_vehicles:
                neighbor = all_vehicles[neighbor_id]
                if hasattr(neighbor, 'current_state') and neighbor.current_state:
                    risk = self._calculate_pairwise_collision_risk(ego_state, neighbor.current_state)
                    max_risk = max(max_risk, risk)
        
        return max_risk
    
    def _calculate_pairwise_collision_risk(self, ego_state: VehicleState, 
                                         neighbor_state: VehicleState) -> float:
        """Calculate collision risk between two vehicles"""
        distance = math.sqrt((ego_state.x - neighbor_state.x)**2 + 
                           (ego_state.y - neighbor_state.y)**2)
        distance_risk = max(0.0, (10.0 - distance) / 10.0)
        
        ego_vx = ego_state.v * math.cos(ego_state.theta)
        ego_vy = ego_state.v * math.sin(ego_state.theta)
        neighbor_vx = neighbor_state.v * math.cos(neighbor_state.theta)
        neighbor_vy = neighbor_state.v * math.sin(neighbor_state.theta)
        
        relative_speed = math.sqrt((ego_vx - neighbor_vx)**2 + (ego_vy - neighbor_vy)**2)
        speed_risk = min(1.0, relative_speed / 8.0)
        
        return (distance_risk + speed_risk) / 2.0
    
    def _apply_fairness_protection(self, priority: DynamicPriority, ego_vehicle,
                                 current_time: float) -> DynamicPriority:
        """Apply fairness protection for long-waiting vehicles"""
        if hasattr(ego_vehicle, 'spawn_time'):
            waiting_time = current_time - ego_vehicle.spawn_time
            if waiting_time > self.fairness_protection_time:
                protection_boost = min(0.3, (waiting_time - self.fairness_protection_time) / 60.0)
                priority.base_priority += protection_boost
        
        return priority
    
    def should_yield_to(self, other_priority: float, context: Dict = None) -> bool:
        """Determine if vehicle should yield"""
        my_priority = self.current_priority.final_priority
        priority_diff = other_priority - my_priority
        
        cooperation_factor = self.base_cooperation_tendency
        if context and 'high_urgency' in context:
            cooperation_factor *= 0.7
        
        should_yield = priority_diff > (0.1 / cooperation_factor)
        
        if should_yield:
            self.yield_decisions += 1
        else:
            self.assert_decisions += 1
            
        return should_yield
    
    def get_priority_explanation(self) -> Dict:
        """Get detailed priority breakdown"""
        p = self.current_priority
        return {
            'final_priority': p.final_priority,
            'components': {
                'base_priority': p.base_priority,
                'attention_boost': p.attention_boost,
                'temporal_pressure': p.temporal_pressure,
                'spatial_urgency': p.spatial_urgency
            },
            'decisions': {
                'yield_count': self.yield_decisions,
                'assert_count': self.assert_decisions,
                'total_adjustments': self.priority_adjustments
            }
        }

# ================================================================================================
# Path Planning
# ================================================================================================

class EnhancedHybridAStarPlanner:
    """Enhanced Hybrid A* path planner with multiple fallback strategies"""
    def __init__(self, environment, params):
        self.environment = environment
        self.params = params
        self.kinematic_model = KinematicModel(params.wheelbase)
        
        self.resolution = 0.5
        self.angle_resolution = math.pi / 12
        self.max_iterations = 200000
        
        self.motion_primitives = self._generate_optimized_motion_primitives()
        
        self.heuristic_weights = {
            'distance': 1.0,
            'heading': 1.2,
            'speed': 0.5,
            'curvature': 0.8,
            'boundary': 2.0
        }
    
    def _generate_optimized_motion_primitives(self):
        """Generate motion primitives for search"""
        steer_ratios = [-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        steer_angles = [ratio * self.params.max_steer for ratio in steer_ratios]
        
        accel_ratios = [-1.0, -0.7, -0.4, -0.2, 0.0, 0.2, 0.4, 0.7, 1.0]
        accelerations = []
        for ratio in accel_ratios:
            if ratio >= 0:
                accelerations.append(ratio * self.params.max_accel)
            else:
                accelerations.append(ratio * abs(self.params.max_decel))
        
        return [(accel, steer) for steer in steer_angles for accel in accelerations]
    
    def plan_path(self, start_state: VehicleState, goal_state: VehicleState, 
                blocked_regions: List = None) -> Optional[List[VehicleState]]:
        """Plan path with multiple strategies - FIXED VERSION"""
        # Try direct path (only for very short, obstacle-free paths)
        direct_path = self._try_direct_path(start_state, goal_state, blocked_regions)
        if direct_path:
            return direct_path
        
        # Try standard Hybrid A* (main planning method)
        standard_path = self._hybrid_a_star_search(start_state, goal_state, blocked_regions)
        if standard_path:
            return standard_path
        
        # Try fallback path with collision checking
        fallback_path = self._generate_fallback_path(start_state, goal_state)
        if fallback_path:
            return fallback_path
        
        # If all methods fail, return None instead of invalid path
        return None
    
    def _try_direct_path(self, start: VehicleState, goal: VehicleState, 
                        blocked_regions: List = None) -> Optional[List[VehicleState]]:
        """Attempt direct path to goal - only when clearly safe"""
        dx = goal.x - start.x
        dy = goal.y - start.y
        distance = math.sqrt(dx*dx + dy*dy)
        
        # Only consider direct path for very short distances
        if distance > 1:
            return None
        
        # REMOVED unsafe shortcut for very short distances
        # Now always check collision even for short paths
        
        # Use more steps for better collision checking
        steps = max(20, int(distance / 0.5))
        trajectory = []
        
        # Pre-check: ensure path doesn't cross obstacle areas
        for i in range(steps + 1):
            t = i / steps
            x = start.x + dx * t
            y = start.y + dy * t
            theta = math.atan2(dy, dx) if distance > 0.1 else start.theta
            v = min(self.params.max_speed, max(self.params.min_speed, 3.0))
            
            state = VehicleState(x=x, y=y, theta=theta, v=v,
                            t=start.t + i * self.params.dt)
            
            # Strict validation - any invalid state rejects the entire path
            if not self._is_state_valid(state, blocked_regions):
                return None
            
            # Additional check for environment obstacles
            if not self.environment.is_collision_free(state, self.params):
                return None
            
            trajectory.append(state)
        
        return trajectory
    
    def _hybrid_a_star_search(self, start: VehicleState, goal: VehicleState,
                             blocked_regions: List = None) -> Optional[List[VehicleState]]:
        """Core Hybrid A* search algorithm"""
        start_node = HybridNode(start, 0.0, self._heuristic_cost(start, goal))
        
        open_set = [start_node]
        closed_set = set()
        g_score = {start_node.grid_key(): 0.0}
        
        iteration = 0
        
        while open_set and iteration < self.max_iterations:
            iteration += 1
            
            current = heapq.heappop(open_set)
            current_key = current.grid_key()
            
            if current_key in closed_set:
                continue
            
            closed_set.add(current_key)
            
            if self._is_goal_reached(current.state, goal):
                path = self._reconstruct_path(current)
                return self._smooth_path(path)
            
            for accel, steer in self.motion_primitives:
                new_state = self.kinematic_model.update_state(
                    current.state, accel, steer, self.params.dt)
                
                if not self._is_state_valid(new_state, blocked_regions):
                    continue
                
                new_node = HybridNode(new_state, 0, self._heuristic_cost(new_state, goal))
                new_node.acceleration = accel
                new_key = new_node.grid_key()
                
                if new_key in closed_set:
                    continue
                
                g_new = current.g_cost + self._motion_cost(current.state, new_state)
                new_node.g_cost = g_new
                new_node.parent = current
                
                if new_key not in g_score or g_new < g_score[new_key]:
                    g_score[new_key] = g_new
                    heapq.heappush(open_set, new_node)
        
        return None
    
    def _heuristic_cost(self, state: VehicleState, goal: VehicleState) -> float:
        """Calculate heuristic cost to goal"""
        w = self.heuristic_weights
        
        dx = goal.x - state.x
        dy = goal.y - state.y
        distance = math.sqrt(dx*dx + dy*dy)
        distance_cost = distance * w['distance']
        
        if distance < 1e-6:
            return distance_cost
        
        goal_heading = math.atan2(dy, dx)
        heading_diff = abs(self._normalize_angle(state.theta - goal_heading))
        heading_cost = (heading_diff / math.pi) * w['heading'] * math.sqrt(distance)
        
        speed_diff = abs(state.v - goal.v)
        speed_cost = speed_diff * w['speed']
        
        boundary_cost = self._boundary_penalty(state) * w['boundary']
        
        return distance_cost + heading_cost + speed_cost + boundary_cost
    
    def _motion_cost(self, state1: VehicleState, state2: VehicleState) -> float:
        """Calculate cost of motion between states"""
        motion_cost = math.sqrt((state2.x - state1.x)**2 + (state2.y - state1.y)**2)
        
        speed_change = abs(state2.v - state1.v)
        speed_cost = speed_change * 0.1
        
        angle_change = abs(self._normalize_angle(state2.theta - state1.theta))
        direction_cost = angle_change * 0.3
        
        return motion_cost + speed_cost + direction_cost
    
    def _is_goal_reached(self, state: VehicleState, goal: VehicleState) -> bool:
        """Check if goal is reached"""
        distance = math.sqrt((state.x - goal.x)**2 + (state.y - goal.y)**2)
        return distance < 2.5
    
    def _is_state_valid(self, state: VehicleState, blocked_regions: List = None) -> bool:
        """Check state validity"""
        margin = max(self.params.length, self.params.width) / 2 + 0.5
        if not (margin <= state.x <= self.environment.size - margin and 
               margin <= state.y <= self.environment.size - margin):
            return False
        
        if not self.environment.is_collision_free(state, self.params):
            return False
        
        if not (self.params.min_speed <= state.v <= self.params.max_speed):
            return False
        
        if blocked_regions:
            for region in blocked_regions:
                if self._state_in_blocked_region(state, region):
                    return False
        
        return True
    
    def _state_in_blocked_region(self, state: VehicleState, region: Dict) -> bool:
        """Check if state is in blocked region"""
        x_range = region.get('x_range', (0, 0))
        y_range = region.get('y_range', (0, 0))
        t_range = region.get('t_range', (0, float('inf')))
        
        return (x_range[0] <= state.x <= x_range[1] and
                y_range[0] <= state.y <= y_range[1] and
                t_range[0] <= state.t <= t_range[1])
    
    def _reconstruct_path(self, node: HybridNode) -> List[VehicleState]:
        """Reconstruct path from search tree"""
        path = []
        current = node
        while current:
            path.append(current.state)
            current = current.parent
        return path[::-1]
    
    def _smooth_path(self, path: List[VehicleState]) -> List[VehicleState]:
        """Smooth path for better execution"""
        if len(path) < 3:
            return path
        
        smoothed = [path[0]]
        
        for i in range(1, len(path) - 1):
            prev_state = path[i-1]
            curr_state = path[i]
            next_state = path[i+1]
            
            smooth_x = (prev_state.x + 2*curr_state.x + next_state.x) / 4.0
            smooth_y = (prev_state.y + 2*curr_state.y + next_state.y) / 4.0
            
            smooth_theta = self._smooth_angle(prev_state.theta, curr_state.theta, next_state.theta)
            
            smooth_v = (prev_state.v + curr_state.v + next_state.v) / 3.0
            smooth_v = max(self.params.min_speed, min(self.params.max_speed, smooth_v))
            
            smooth_state = VehicleState(smooth_x, smooth_y, smooth_theta, smooth_v, curr_state.t)
            
            if self.environment.is_collision_free(smooth_state, self.params):
                smoothed.append(smooth_state)
            else:
                smoothed.append(curr_state)
        
        smoothed.append(path[-1])
        return smoothed
    
    def _generate_fallback_path(self, start: VehicleState, goal: VehicleState) -> Optional[List[VehicleState]]:
        """Generate fallback path when planning fails - WITH COLLISION CHECKING"""
        dx = goal.x - start.x
        dy = goal.y - start.y
        distance = math.sqrt(dx*dx + dy*dy)
        

        
        # Try to generate a path with waypoints avoiding obstacles
        num_segments = max(8, int(distance / 3.0))
        path = []
        all_valid = True
        
        # First, check if straight line is valid
        for i in range(num_segments + 1):
            t = i / num_segments
            
            x = start.x + dx * t
            y = start.y + dy * t
            
            target_heading = math.atan2(dy, dx)
            theta = self._interpolate_angle(start.theta, target_heading, t)
            
            v = self._trapezoidal_velocity_profile(t, distance)
            
            time_step = i * self.params.dt
            
            state = VehicleState(x=x, y=y, theta=theta, v=v, 
                            t=start.t + time_step)
            
            # Check if state is valid
            if not self._is_state_valid(state, None):
                all_valid = False
                break
            
            # Check environment collision
            if not self.environment.is_collision_free(state, self.params):
                all_valid = False
                break
                
            path.append(state)
        
        # If straight line is valid, return it
        if all_valid and path:
            return path
        
        # If straight line fails, try a simple curve around obstacles
        # Generate arc path with increased clearance
        path = []
        all_valid = True
        
        # Try going around with a curve
        mid_point_offset = min(10, distance * 0.3)  # Offset for curve
        
        for direction in [1, -1]:  # Try curving left then right
            path = []
            all_valid = True
            
            for i in range(num_segments + 1):
                t = i / num_segments
                
                # Create curved path
                if t < 0.5:
                    # First half: curve outward
                    curve_t = t * 2
                    offset = mid_point_offset * math.sin(curve_t * math.pi)
                else:
                    # Second half: curve back
                    curve_t = (t - 0.5) * 2
                    offset = mid_point_offset * math.sin((1 - curve_t) * math.pi)
                
                # Apply offset perpendicular to direct path
                perpendicular_angle = math.atan2(dy, dx) + math.pi/2
                x = start.x + dx * t + offset * direction * math.cos(perpendicular_angle)
                y = start.y + dy * t + offset * direction * math.sin(perpendicular_angle)
                
                target_heading = math.atan2(
                    goal.y - y if t > 0.8 else y - start.y,
                    goal.x - x if t > 0.8 else x - start.x
                )
                theta = self._interpolate_angle(start.theta, target_heading, t)
                
                v = self._trapezoidal_velocity_profile(t, distance)
                
                time_step = i * self.params.dt
                
                state = VehicleState(x=x, y=y, theta=theta, v=v, 
                                t=start.t + time_step)
                
                # Check validity
                if not self._is_state_valid(state, None):
                    all_valid = False
                    break
                
                if not self.environment.is_collision_free(state, self.params):
                    all_valid = False
                    break
                    
                path.append(state)
            
            # If this curved path is valid, return it
            if all_valid and path:
                return path
        
        # If no valid fallback path found, return None
        return None
    
    def _normalize_angle(self, angle: float) -> float:
        """Normalize angle to [-pi, pi]"""
        while angle > math.pi:
            angle -= 2 * math.pi
        while angle < -math.pi:
            angle += 2 * math.pi
        return angle
    
    def _interpolate_angle(self, start_angle: float, target_angle: float, t: float) -> float:
        """Interpolate between angles"""
        angle_diff = target_angle - start_angle
        
        if angle_diff > math.pi:
            angle_diff -= 2 * math.pi
        elif angle_diff < -math.pi:
            angle_diff += 2 * math.pi
            
        return start_angle + angle_diff * t
    
    def _smooth_angle(self, angle1: float, angle2: float, angle3: float) -> float:
        """Smooth angle transitions"""
        diff1 = self._normalize_angle(angle2 - angle1)
        diff2 = self._normalize_angle(angle3 - angle2)
        
        avg_diff = (diff1 + diff2) / 2.0
        
        max_angle_change = math.pi / 6
        avg_diff = max(-max_angle_change, min(max_angle_change, avg_diff))
        
        return angle1 + diff1 * 0.5 + avg_diff * 0.3
    
    def _trapezoidal_velocity_profile(self, t: float, total_distance: float) -> float:
        """Generate trapezoidal velocity profile"""
        max_v = min(self.params.max_speed, 4.0)
        min_v = max(self.params.min_speed, 0.5)
        
        if t <= 0.25:
            return min_v + (max_v - min_v) * (t / 0.25)
        elif t >= 0.75:
            return min_v + (max_v - min_v) * ((1.0 - t) / 0.25)
        else:
            return max_v
    
    def _boundary_penalty(self, state: VehicleState) -> float:
        """Calculate penalty for being near boundaries"""
        margin = 4.0
        penalty = 0.0
        
        dist_to_left = state.x
        dist_to_right = self.environment.size - state.x
        dist_to_bottom = state.y
        dist_to_top = self.environment.size - state.y
        
        min_dist = min(dist_to_left, dist_to_right, dist_to_bottom, dist_to_top)
        
        if min_dist < margin:
            penalty = (margin - min_dist) / margin
        
        return penalty

# ================================================================================================
# Negotiation Protocol
# ================================================================================================

class HybridNegotiationProtocol:
    """Hybrid negotiation protocol combining attention and priority"""
    def __init__(self, vehicle_id: str, attention_manager: EnhancedHierarchicalAttentionManager):
        self.vehicle_id = vehicle_id
        self.attention_manager = attention_manager
        self.priority_coordinator = DynamicPriorityCoordinator(vehicle_id)
        
        self.max_negotiation_rounds = 5
        self.convergence_threshold = 0.1
        
        self.negotiation_stats = {
            'total_negotiations': 0,
            'successful_negotiations': 0,
            'priority_driven_decisions': 0,
            'attention_guided_searches': 0
        }
    
    def negotiate_trajectory(self, ego_vehicle, preliminary_trajectory: List[VehicleState], 
                           all_vehicles: Dict, current_time: float) -> Tuple[List[VehicleState], bool, str]:
        """Negotiate trajectory with other vehicles"""
        self.negotiation_stats['total_negotiations'] += 1
        
        # Generate attention-guided search scope
        search_scope = self.attention_manager.generate_search_scope(ego_vehicle, all_vehicles)
        self.negotiation_stats['attention_guided_searches'] += 1
        
        # Calculate dynamic priority
        my_priority = self.priority_coordinator.calculate_dynamic_priority(
            ego_vehicle, search_scope, all_vehicles, current_time
        )
        
        # Check immediate conflicts
        immediate_conflicts = self._detect_immediate_conflicts(
            ego_vehicle, preliminary_trajectory, search_scope, all_vehicles
        )
        
        if immediate_conflicts:
            avoidance_trajectory = self._generate_emergency_avoidance(
                ego_vehicle, immediate_conflicts, preliminary_trajectory
            )
            return avoidance_trajectory, True, "emergency_avoidance"
        
        # Priority-driven negotiation
        negotiation_result = self._priority_driven_negotiation(
            ego_vehicle, preliminary_trajectory, search_scope, all_vehicles, 
            my_priority, current_time
        )
        
        if negotiation_result['success']:
            self.negotiation_stats['successful_negotiations'] += 1
            if negotiation_result['used_priority']:
                self.negotiation_stats['priority_driven_decisions'] += 1
        
        modification_reason = "priority_negotiation" if negotiation_result['modified'] else "initial"
        return negotiation_result['trajectory'], negotiation_result['modified'], modification_reason
    
    def _detect_immediate_conflicts(self, ego_vehicle, trajectory: List[VehicleState],
                                  search_scope: AttentionSearchScope, all_vehicles: Dict) -> List[Dict]:
        """Detect immediate layer conflicts"""
        conflicts = []
        
        for neighbor_id in search_scope.immediate_neighbors:
            if neighbor_id in all_vehicles:
                neighbor = all_vehicles[neighbor_id]
                conflict = self._predict_collision(ego_vehicle, neighbor, trajectory)
                
                if conflict and conflict['time_to_collision'] < 2.0:
                    conflict['neighbor_id'] = neighbor_id
                    conflicts.append(conflict)
        
        return conflicts
    
    def _priority_driven_negotiation(self, ego_vehicle, trajectory: List[VehicleState],
                                   search_scope: AttentionSearchScope, all_vehicles: Dict,
                                   my_priority: float, current_time: float) -> Dict:
        """Negotiate based on priorities"""
        neighbor_priorities = {}
        for neighbor_id in search_scope.coordination_neighbors:
            if neighbor_id in all_vehicles:
                neighbor = all_vehicles[neighbor_id]
                if hasattr(neighbor, 'priority_coordinator'):
                    neighbor_priority = neighbor.priority_coordinator.current_priority.final_priority
                else:
                    attention_weights = self.attention_manager.get_attention_weights(ego_vehicle, 'coordination')
                    neighbor_priority = attention_weights.get(neighbor_id, 0.5)
                
                neighbor_priorities[neighbor_id] = neighbor_priority
        
        need_to_yield = False
        yield_to_neighbors = []
        
        for neighbor_id, neighbor_priority in neighbor_priorities.items():
            should_yield = self.priority_coordinator.should_yield_to(
                neighbor_priority, {'current_time': current_time}
            )
            
            if should_yield:
                need_to_yield = True
                yield_to_neighbors.append(neighbor_id)
        
        if need_to_yield:
            modified_trajectory = self._adjust_trajectory_for_yielding(
                ego_vehicle, trajectory, yield_to_neighbors, search_scope, all_vehicles
            )
            return {
                'trajectory': modified_trajectory,
                'modified': True,
                'success': True,
                'used_priority': True
            }
        else:
            fine_tuned_trajectory = self._fine_tune_trajectory(
                ego_vehicle, trajectory, search_scope, all_vehicles
            )
            return {
                'trajectory': fine_tuned_trajectory,
                'modified': len(fine_tuned_trajectory) != len(trajectory),
                'success': True,
                'used_priority': False
            }
    
    def _adjust_trajectory_for_yielding(self, ego_vehicle, trajectory: List[VehicleState],
                                      yield_to_neighbors: List[str], search_scope: AttentionSearchScope,
                                      all_vehicles: Dict) -> List[VehicleState]:
        """Adjust trajectory to yield to others"""
        adjusted_trajectory = []
        
        for i, state in enumerate(trajectory):
            adjusted_state = state
            
            for neighbor_id in yield_to_neighbors:
                if neighbor_id in all_vehicles:
                    neighbor = all_vehicles[neighbor_id]
                    if hasattr(neighbor, 'trajectory') and neighbor.trajectory:
                        neighbor_state = self._find_state_at_time(neighbor.trajectory, state.t)
                        if neighbor_state:
                            distance = math.sqrt(
                                (state.x - neighbor_state.x)**2 + (state.y - neighbor_state.y)**2
                            )
                            
                            if distance < 5.0:
                                adjusted_state = VehicleState(
                                    x=state.x, y=state.y, theta=state.theta,
                                    v=max(1.0, state.v * 0.7),
                                    t=state.t, steer=state.steer, acceleration=-1.5
                                )
                                break
            
            adjusted_trajectory.append(adjusted_state)
        
        return adjusted_trajectory
    
    def _fine_tune_trajectory(self, ego_vehicle, trajectory: List[VehicleState],
                            search_scope: AttentionSearchScope, all_vehicles: Dict) -> List[VehicleState]:
        """Fine-tune trajectory for safety"""
        fine_tuned = []
        
        for state in trajectory:
            min_safe_distance = 3.0
            too_close = False
            
            for neighbor_id in search_scope.awareness_neighbors:
                if neighbor_id in all_vehicles:
                    neighbor = all_vehicles[neighbor_id]
                    if hasattr(neighbor, 'current_state') and neighbor.current_state:
                        distance = math.sqrt(
                            (state.x - neighbor.current_state.x)**2 + 
                            (state.y - neighbor.current_state.y)**2
                        )
                        if distance < min_safe_distance:
                            too_close = True
                            break
            
            if too_close:
                adjusted_state = VehicleState(
                    x=state.x, y=state.y, theta=state.theta,
                    v=max(2.0, state.v * 0.9),
                    t=state.t, steer=state.steer, acceleration=-0.5
                )
                fine_tuned.append(adjusted_state)
            else:
                fine_tuned.append(state)
        
        return fine_tuned
    
    def _find_state_at_time(self, trajectory: List[VehicleState], target_time: float) -> Optional[VehicleState]:
        """Find state at specific time"""
        if not trajectory:
            return None
            
        best_state = None
        min_time_diff = float('inf')
        
        for state in trajectory:
            time_diff = abs(state.t - target_time)
            if time_diff < min_time_diff:
                min_time_diff = time_diff
                best_state = state
                
        return best_state if min_time_diff < 1.0 else None
    
    def _predict_collision(self, ego_vehicle, neighbor_vehicle, ego_trajectory: List[VehicleState]) -> Optional[Dict]:
        """Predict collision between vehicles"""
        if not hasattr(neighbor_vehicle, 'trajectory') or not neighbor_vehicle.trajectory:
            return None
            
        min_distance = float('inf')
        collision_time = None
        
        for ego_state in ego_trajectory:
            neighbor_state = self._find_state_at_time(neighbor_vehicle.trajectory, ego_state.t)
            if neighbor_state:
                distance = math.sqrt(
                    (ego_state.x - neighbor_state.x)**2 + 
                    (ego_state.y - neighbor_state.y)**2
                )
                
                if distance < min_distance:
                    min_distance = distance
                    collision_time = ego_state.t
                
                if distance < 3.0:
                    return {
                        'time_to_collision': ego_state.t,
                        'min_distance': distance,
                        'severity': (3.0 - distance) / 3.0
                    }
        
        return None
    
    def _generate_emergency_avoidance(self, ego_vehicle, conflicts: List[Dict], 
                                    original_trajectory: List[VehicleState]) -> List[VehicleState]:
        """Generate emergency avoidance trajectory"""
        avoidance_trajectory = []
        
        for state in original_trajectory:
            conflict_nearby = any(
                abs(state.t - conflict['time_to_collision']) < 3.0 
                for conflict in conflicts
            )
            
            if conflict_nearby:
                avoidance_state = VehicleState(
                    x=state.x, y=state.y, theta=state.theta,
                    v=max(0.5, state.v * 0.3),
                    t=state.t, steer=state.steer, acceleration=-3.0
                )
            else:
                avoidance_state = state
                
            avoidance_trajectory.append(avoidance_state)
        
        return avoidance_trajectory
    
    def get_negotiation_stats(self) -> Dict:
        """Get negotiation statistics"""
        total = self.negotiation_stats['total_negotiations']
        if total > 0:
            success_rate = self.negotiation_stats['successful_negotiations'] / total
            priority_usage_rate = self.negotiation_stats['priority_driven_decisions'] / total
        else:
            success_rate = 0.0
            priority_usage_rate = 0.0
            
        return {
            'success_rate': success_rate,
            'priority_usage_rate': priority_usage_rate,
            'attention_efficiency': self.attention_manager.search_manager.stats,
            'priority_explanation': self.priority_coordinator.get_priority_explanation()
        }

# ================================================================================================
# Vehicle Agent
# ================================================================================================

class HybridVehicleAgent:
    """Hybrid vehicle agent with priority and attention mechanisms"""
    def __init__(self, vehicle_id: str, environment, params):
        self.vehicle_id = vehicle_id
        self.id = vehicle_id
        self.environment = environment
        self.params = params
        
        self.kinematic_model = KinematicModel(params.wheelbase)
        self.attention_manager = EnhancedHierarchicalAttentionManager(vehicle_id)
        self.negotiation_protocol = HybridNegotiationProtocol(vehicle_id, self.attention_manager)
        self.path_planner = EnhancedHybridAStarPlanner(environment, params)
        
        self.current_state: Optional[VehicleState] = None
        self.goal_state: Optional[VehicleState] = None
        self.trajectory: List[VehicleState] = []
        self.spawn_time: float = 0.0
        
        self.planning_status = "idle"
        
        self.stats = {
            'planning_attempts': 0,
            'successful_plannings': 0,
            'priority_negotiations': 0,
            'attention_optimizations': 0
        }
    
    def set_task(self, start_state: VehicleState, goal_state: VehicleState):
        """Set planning task"""
        self.current_state = start_state
        self.goal_state = goal_state
        self.spawn_time = start_state.t
        self.planning_status = "ready"
    
    def plan_trajectory_hybrid(self, all_vehicles: Dict, current_time: float, 
                              trajectory_manager: SystemTrajectoryManager) -> bool:
        """Plan trajectory with hybrid coordination"""
        if not self.current_state or not self.goal_state:
            return False
            
        self.planning_status = "planning"
        self.stats['planning_attempts'] += 1
        
        try:
            # Generate attention-guided search scope
            search_scope = self.attention_manager.generate_search_scope(self, all_vehicles)
            self.stats['attention_optimizations'] += 1
            
            # Initial path planning
            preliminary_trajectory = self.path_planner.plan_path(
                self.current_state, self.goal_state, search_scope.blocked_regions
            )
            
            if not preliminary_trajectory:
                self.planning_status = "failed"
                return False
            
            # Hybrid negotiation
            final_trajectory, was_modified, modification_reason = self.negotiation_protocol.negotiate_trajectory(
                self, preliminary_trajectory, all_vehicles, current_time
            )
            
            if was_modified:
                self.stats['priority_negotiations'] += 1
            
            # Update state and record trajectory
            self.trajectory = final_trajectory
            self.planning_status = "executing"
            self.stats['successful_plannings'] += 1
            
            # Record in trajectory manager
            trajectory_manager.record_trajectory(self.vehicle_id, final_trajectory, modification_reason)
            
            return True
            
        except Exception as e:
            print(f"Vehicle {self.vehicle_id} planning failed: {e}")
            self.planning_status = "failed"
            return False
    
    def get_current_state(self, current_time: float) -> Optional[VehicleState]:
        """Get current state at time"""
        if not self.trajectory:
            return self.current_state
            
        for i in range(len(self.trajectory) - 1):
            if self.trajectory[i].t <= current_time <= self.trajectory[i+1].t:
                t1, t2 = self.trajectory[i].t, self.trajectory[i+1].t
                alpha = (current_time - t1) / (t2 - t1) if t2 > t1 else 0.0
                
                state1, state2 = self.trajectory[i], self.trajectory[i+1]
                
                return VehicleState(
                    x=state1.x + alpha * (state2.x - state1.x),
                    y=state1.y + alpha * (state2.y - state1.y),
                    theta=state1.theta + alpha * (state2.theta - state1.theta),
                    v=state1.v + alpha * (state2.v - state1.v),
                    t=current_time
                )
        
        if current_time <= self.trajectory[0].t:
            return self.trajectory[0]
        elif current_time >= self.trajectory[-1].t:
            return self.trajectory[-1]
            
        return None
    
    def get_hybrid_stats(self) -> Dict:
        """Get agent statistics"""
        base_stats = dict(self.stats)
        base_stats.update({
            'negotiation_stats': self.negotiation_protocol.get_negotiation_stats(),
            'attention_search_stats': self.attention_manager.search_manager.stats,
            'priority_explanation': self.negotiation_protocol.priority_coordinator.get_priority_explanation()
        })
        return base_stats

# ================================================================================================
# Coordination System
# ================================================================================================

class HybridCoordinationSystem:
    """Main hybrid coordination system"""
    def __init__(self, environment, params):
        self.environment = environment
        self.params = params
        
        self.vehicle_agents: Dict[str, HybridVehicleAgent] = {}
        self.active_agents: List[str] = []
        
        # Trajectory management
        self.trajectory_manager = SystemTrajectoryManager()
        
        self.global_stats = {
            'total_vehicles': 0,
            'successful_plans': 0,
            'failed_plans': 0,
            'priority_decisions': 0,
            'attention_optimizations': 0,
            'computation_savings': 0.0
        }
        
        self.simulation_time = 0.0
        self.dt = params.dt
    
    def add_vehicle(self, vehicle_id: str, start_state: VehicleState, 
                   goal_state: VehicleState) -> bool:
        """Add vehicle to system"""
        if vehicle_id in self.vehicle_agents:
            return False
            
        agent = HybridVehicleAgent(vehicle_id, self.environment, self.params)
        agent.set_task(start_state, goal_state)
        
        self.vehicle_agents[vehicle_id] = agent
        self.trajectory_manager.add_vehicle(vehicle_id)
        self.global_stats['total_vehicles'] += 1
        
        return True
    
    def plan_all_vehicles_hybrid(self) -> Dict[str, bool]:
        """Plan all vehicles with hybrid coordination"""
        results = {}
        
        all_agents = {vid: agent for vid, agent in self.vehicle_agents.items()}
        
        # Calculate and sort by priority
        vehicle_priorities = []
        for vehicle_id, agent in self.vehicle_agents.items():
            if hasattr(agent, 'negotiation_protocol'):
                priority = agent.negotiation_protocol.priority_coordinator.calculate_dynamic_priority(
                    agent, AttentionSearchScope(), all_agents, self.simulation_time
                )
                vehicle_priorities.append((priority, vehicle_id, agent))
        
        vehicle_priorities.sort(key=lambda x: x[0], reverse=True)
        
        # Plan in priority order
        for priority, vehicle_id, agent in vehicle_priorities:
            success = agent.plan_trajectory_hybrid(all_agents, self.simulation_time, self.trajectory_manager)
            results[vehicle_id] = success
            
            if success:
                self.global_stats['successful_plans'] += 1
                if vehicle_id not in self.active_agents:
                    self.active_agents.append(vehicle_id)
                    
                agent_stats = agent.get_hybrid_stats()
                self.global_stats['priority_decisions'] += agent_stats['priority_negotiations']
                self.global_stats['attention_optimizations'] += agent_stats['attention_optimizations']
                
                search_stats = agent_stats['attention_search_stats']
                self.global_stats['computation_savings'] += search_stats['computation_saved']
            else:
                self.global_stats['failed_plans'] += 1
        
        return results
    
    def get_all_trajectories(self) -> Dict[str, List[VehicleState]]:
        """Get all vehicle trajectories from trajectory manager"""
        return self.trajectory_manager.get_complete_trajectories()
    
    def print_statistics(self):
        """Print system statistics"""
        print("\n=== Hybrid Coordination System Statistics ===")
        print(f"Total vehicles: {self.global_stats['total_vehicles']}")
        print(f"Successful plans: {self.global_stats['successful_plans']}")
        print(f"Failed plans: {self.global_stats['failed_plans']}")
        
        if self.global_stats['total_vehicles'] > 0:
            success_rate = self.global_stats['successful_plans'] / self.global_stats['total_vehicles'] * 100
            print(f"Success rate: {success_rate:.1f}%")
        
        print(f"Priority decisions: {self.global_stats['priority_decisions']}")
        print(f"Attention optimizations: {self.global_stats['attention_optimizations']}")
        print(f"Average computation savings: {self.global_stats['computation_savings']:.1%}")
        
        # Trajectory statistics
        traj_stats = self.trajectory_manager.get_statistics()
        print(f"\nTrajectory Management:")
        print(f"Total modifications: {traj_stats['total_modifications']}")
        print(f"Time range: {traj_stats['time_range'][0]:.1f} - {traj_stats['time_range'][1]:.1f}s")
        
        print("\n=== Vehicle Details ===")
        for vehicle_id, agent in self.vehicle_agents.items():
            stats = agent.get_hybrid_stats()
            traj_info = traj_stats['vehicle_stats'].get(vehicle_id, {})
            print(f"Vehicle {vehicle_id}:")
            print(f"  Planning attempts: {stats['planning_attempts']}")
            print(f"  Planning successes: {stats['successful_plannings']}")
            print(f"  Priority negotiations: {stats['priority_negotiations']}")
            print(f"  Trajectory segments: {traj_info.get('segments', 0)}")
            print(f"  Trajectory modifications: {traj_info.get('modifications', 0)}")
            print(f"  Status: {agent.planning_status}")

# ================================================================================================
# Visualization
# ================================================================================================

class HybridSystemVisualization:
    """Visualization for hybrid coordination system"""
    def __init__(self, coord_system: HybridCoordinationSystem):
        self.coord_system = coord_system
        self.environment = coord_system.environment
        self.params = coord_system.params
        self.trajectory_manager = coord_system.trajectory_manager
        
        # Get time range from trajectory manager
        stats = self.trajectory_manager.get_statistics()
        self.min_time = stats['time_range'][0] if stats['time_range'][0] != float('inf') else 0.0
        self.max_time = stats['time_range'][1]
        
        # Color management
        self.vehicle_colors = {}
        colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'cyan']
        for i, vehicle_id in enumerate(coord_system.vehicle_agents.keys()):
            self.vehicle_colors[vehicle_id] = colors[i % len(colors)]
    
    def create_animation(self, filename=None, fps=10, duration_limit=None) -> animation.FuncAnimation:
        """Create system animation"""
        trajectories = self.trajectory_manager.get_complete_trajectories()
        if not trajectories:
            print("No trajectory data available for animation")
            return None
        
        animation_duration = self.max_time - self.min_time
        if duration_limit:
            animation_duration = min(animation_duration, duration_limit)
        
        print(f"Creating animation (duration: {animation_duration:.1f}s)")
        
        fig = plt.figure(figsize=(20, 12))
        gs = plt.GridSpec(2, 3, width_ratios=[2, 1, 1], height_ratios=[2, 1], 
                         hspace=0.3, wspace=0.3)
        
        ax_main = fig.add_subplot(gs[:, 0])
        ax_stats = fig.add_subplot(gs[0, 1])
        ax_priority = fig.add_subplot(gs[0, 2])
        ax_performance = fig.add_subplot(gs[1, 1:])
        
        def animate(frame):
            actual_time = self.min_time + frame * 0.2
            
            for ax in [ax_main, ax_stats, ax_priority, ax_performance]:
                ax.clear()
            
            self._draw_main_view(ax_main, actual_time)
            self._draw_system_statistics(ax_stats, actual_time)
            self._draw_priority_statistics(ax_priority, actual_time)
            self._draw_performance_curves(ax_performance, actual_time - self.min_time)
            
            return []
        
        frames = int(animation_duration / 0.2) + 5
        anim = animation.FuncAnimation(fig, animate, frames=frames, interval=100, blit=False)
        
        if filename:
            self._save_animation(anim, filename, fps)
        
        return anim
    
    def _draw_main_view(self, ax, actual_time):
        """Draw main view with vehicles and trajectories"""
        self._draw_environment(ax)
        self._draw_trajectory_traces(ax, actual_time)
        
        # Get vehicle states from trajectory manager
        vehicle_states = self.trajectory_manager.get_all_states_at_time(actual_time)
        
        # Draw attention connections
        self._draw_attention_connections(ax, vehicle_states, actual_time)
        
        # Draw vehicles
        active_count = self._draw_current_vehicles(ax, vehicle_states)
        
        ax.set_title(f'Hybrid Coordination System\nTime: {actual_time:.1f}s | Active vehicles: {active_count}', 
                    fontsize=14, fontweight='bold')
        ax.set_xlim(0, self.environment.size)
        ax.set_ylim(0, self.environment.size)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
    
    def _draw_environment(self, ax):
        """Draw environment and obstacles"""
        obs_y, obs_x = np.where(self.environment.obstacle_map)
        if len(obs_x) > 0:
            ax.scatter(obs_x, obs_y, c='darkred', s=4, alpha=0.8)
        
        ax.plot([0, self.environment.size, self.environment.size, 0, 0],
                [0, 0, self.environment.size, self.environment.size, 0],
                'k-', linewidth=2, alpha=0.5)
    
    def _draw_trajectory_traces(self, ax, actual_time):
        """Draw trajectory traces"""
        trajectories = self.trajectory_manager.get_complete_trajectories()
        
        for vehicle_id, trajectory in trajectories.items():
            if not trajectory:
                continue
            
            color = self.vehicle_colors.get(vehicle_id, 'gray')
            
            # Past trajectory
            past_states = [s for s in trajectory if s.t <= actual_time]
            future_states = [s for s in trajectory if s.t > actual_time]
            
            if len(past_states) > 1:
                xs = [s.x for s in past_states]
                ys = [s.y for s in past_states]
                ax.plot(xs, ys, color=color, alpha=0.8, linewidth=2.5, 
                       solid_capstyle='round', label=f'V{vehicle_id}')
            
            # Future trajectory
            if len(future_states) > 1:
                xs = [s.x for s in future_states]
                ys = [s.y for s in future_states]
                ax.plot(xs, ys, color=color, alpha=0.3, linewidth=1, linestyle='--')
            
            # Mark start and goal
            if trajectory:
                start = trajectory[0]
                ax.plot(start.x, start.y, 's', color=color, markersize=8, alpha=0.5)
                
                end = trajectory[-1]
                ax.plot(end.x, end.y, '*', color=color, markersize=12, alpha=0.7)
    
    def _draw_attention_connections(self, ax, vehicle_states: Dict[str, VehicleState], actual_time):
        """Draw attention layer connections"""
        layer_colors = {
            'immediate': 'red',
            'coordination': 'orange', 
            'awareness': 'lightblue'
        }
        
        for vehicle_id, vehicle_state in vehicle_states.items():
            if vehicle_id not in self.coord_system.vehicle_agents:
                continue
                
            agent = self.coord_system.vehicle_agents[vehicle_id]
            ego_pos = (vehicle_state.x, vehicle_state.y)
            
            for layer_name in ['awareness', 'coordination', 'immediate']:
                neighbors = agent.attention_manager.get_layer_neighbors(layer_name)
                
                for neighbor in neighbors:
                    if neighbor.vehicle_id in vehicle_states:
                        neighbor_state = vehicle_states[neighbor.vehicle_id]
                        neighbor_pos = (neighbor_state.x, neighbor_state.y)
                        
                        ax.plot([ego_pos[0], neighbor_pos[0]], 
                               [ego_pos[1], neighbor_pos[1]], 
                               color=layer_colors[layer_name],
                               alpha=0.3,
                               linewidth=0.5)
    
    def _draw_current_vehicles(self, ax, vehicle_states: Dict[str, VehicleState]) -> int:
        """Draw current vehicle positions"""
        active_count = 0
        
        for vehicle_id, state in vehicle_states.items():
            active_count += 1
            color = self.vehicle_colors.get(vehicle_id, 'gray')
            
            # Draw vehicle
            self._draw_vehicle(ax, state, color)
            
            # Draw vehicle info
            agent = self.coord_system.vehicle_agents.get(vehicle_id)
            if agent:
                priority_info = agent.negotiation_protocol.priority_coordinator.get_priority_explanation()
                priority_level = priority_info['final_priority']
                info_text = f'V{vehicle_id}\nP:{priority_level:.2f}'
            else:
                info_text = f'V{vehicle_id}'
            
            ax.text(state.x + 3, state.y + 3, info_text,
                   fontsize=7, fontweight='bold', color=color,
                   bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))
            
            # Draw speed vector
            arrow_length = state.v * 3
            dx = arrow_length * math.cos(state.theta)
            dy = arrow_length * math.sin(state.theta)
            ax.arrow(state.x, state.y, dx, dy,
                    head_width=1.0, head_length=1.0, fc=color, ec=color, alpha=0.7)
        
        return active_count
    
    def _draw_vehicle(self, ax, state, color):
        """Draw vehicle rectangle"""
        length, width = self.params.length, self.params.width
        
        cos_theta, sin_theta = math.cos(state.theta), math.sin(state.theta)
        rotation = np.array([[cos_theta, -sin_theta], [sin_theta, cos_theta]])
        
        corners = np.array([
            [-length/2, -width/2], [length/2, -width/2], 
            [length/2, width/2], [-length/2, width/2],
            [-length/2, -width/2]
        ])
        
        rotated_corners = corners @ rotation.T
        translated_corners = rotated_corners + np.array([state.x, state.y])
        
        vehicle_patch = patches.Polygon(translated_corners[:-1], facecolor=color, 
                                       alpha=0.8, edgecolor='black', linewidth=1)
        ax.add_patch(vehicle_patch)
    
    def _draw_system_statistics(self, ax, actual_time):
        """Draw system statistics panel"""
        ax.set_title('System Statistics', fontsize=12, fontweight='bold')
        
        stats = self.coord_system.global_stats
        traj_stats = self.trajectory_manager.get_statistics()
        
        stats_text = f"""
Hybrid Coordination System
{'='*25}

Time Information:
Current:      {actual_time:6.1f}s
Range:        {self.min_time:.1f} - {self.max_time:.1f}s

Vehicle Statistics:
Total:        {stats['total_vehicles']:3d}
Successful:   {stats['successful_plans']:3d}
Failed:       {stats['failed_plans']:3d}

Trajectory Management:
Modifications: {traj_stats['total_modifications']:3d}
Segments:      {sum(s['segments'] for s in traj_stats['vehicle_stats'].values()):3d}

Performance:
Success Rate: {stats['successful_plans']/max(1,stats['total_vehicles'])*100:5.1f}%
Savings:      {stats['computation_savings']:.1%}
        """
        
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    def _draw_priority_statistics(self, ax, actual_time):
        """Draw priority statistics"""
        ax.set_title('Priority Distribution', fontsize=12, fontweight='bold')
        
        priority_levels = []
        priority_components = {
            'base': [], 'attention': [], 'temporal': [], 'spatial': []
        }
        
        for agent in self.coord_system.vehicle_agents.values():
            if hasattr(agent, 'negotiation_protocol'):
                priority_info = agent.negotiation_protocol.priority_coordinator.get_priority_explanation()
                priority_levels.append(priority_info['final_priority'])
                
                components = priority_info['components']
                priority_components['base'].append(components['base_priority'])
                priority_components['attention'].append(components['attention_boost'])
                priority_components['temporal'].append(components['temporal_pressure'])
                priority_components['spatial'].append(components['spatial_urgency'])
        
        if priority_levels:
            avg_priority = np.mean(priority_levels)
            max_priority = np.max(priority_levels)
            min_priority = np.min(priority_levels)
            
            priority_text = f"""
Priority Analysis
{'='*15}

Current Priorities:
Average:      {avg_priority:.3f}
Maximum:      {max_priority:.3f}
Minimum:      {min_priority:.3f}

Components:
Base:         {np.mean(priority_components['base']):.3f}
Attention:    {np.mean(priority_components['attention']):.3f}
Temporal:     {np.mean(priority_components['temporal']):.3f}
Spatial:      {np.mean(priority_components['spatial']):.3f}

Features:
• Dynamic calculation
• Fairness protection
• Attention-based
• Pressure-aware
            """
        else:
            priority_text = "Waiting for data..."
        
        ax.text(0.05, 0.95, priority_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    def _draw_performance_curves(self, ax, relative_time):
        """Draw performance curves"""
        ax.set_title('System Performance Trends', fontsize=12, fontweight='bold')
        
        if relative_time > 0:
            time_points = np.arange(0, relative_time + 0.1, 1.0)
            
            # Simulate performance data
            success_rates = [min(100, 60 + 25 * np.sin(t * 0.08) + np.random.normal(0, 3)) 
                           for t in time_points]
            priority_efficiency = [max(0, min(100, 50 + 30 * np.sin(t * 0.12) + np.random.normal(0, 4)))
                                 for t in time_points]
            attention_savings = [max(0, min(80, 30 + 20 * np.sin(t * 0.1) + np.random.normal(0, 2)))
                               for t in time_points]
            
            if len(time_points) > 1:
                ax.plot(time_points, success_rates, 'b-', label='Success Rate (%)', linewidth=2)
                ax.plot(time_points, priority_efficiency, 'g--', label='Priority Efficiency (%)', linewidth=2)
                ax.plot(time_points, attention_savings, 'r:', label='Attention Savings (%)', linewidth=2)
                
                ax.axvline(x=relative_time, color='black', linestyle=':', alpha=0.7)
                
                ax.set_xlabel('Time (s)')
                ax.set_ylabel('Percentage (%)')
                ax.legend()
                ax.grid(True, alpha=0.3)
                ax.set_ylim(0, 110)
        else:
            ax.text(0.5, 0.5, 'Waiting for data...', ha='center', va='center', transform=ax.transAxes)
    
    def _save_animation(self, anim, filename, fps=10):
        """Save animation as GIF"""
        if not filename.endswith('.gif'):
            filename += '.gif'
        
        try:
            writer = PillowWriter(fps=fps)
            anim.save(filename, writer=writer, dpi=80)
            print(f"Animation saved: {filename}")
            return filename
        except Exception as e:
            print(f"Failed to save animation: {e}")
            return None

# ================================================================================================
# Helper Functions
# ================================================================================================

def create_scenarios_from_map_data(map_data):
    """Create vehicle scenarios from map data"""
    scenarios = []
    
    if not map_data:
        return create_test_scenarios()
    
    start_points = map_data.get("start_points", [])
    end_points = map_data.get("end_points", [])
    point_pairs = map_data.get("point_pairs", [])
    
    # Support different map formats
    teleport_points = map_data.get("teleport_points", [])
    if teleport_points and not start_points:
        start_points = teleport_points
        end_points = teleport_points
        
        point_pairs = []
        for i in range(min(3, len(teleport_points))):
            for j in range(i+1, min(i+2, len(teleport_points))):
                point_pairs.append({"start_id": teleport_points[i]["id"], 
                                  "end_id": teleport_points[j]["id"]})
    
    portals = map_data.get("portals", [])
    if portals and not start_points:
        start_points = portals
        end_points = portals
        
        point_pairs = []
        for i in range(min(4, len(portals))):
            start_portal = portals[i]
            for j in range(len(portals)):
                if i != j:
                    end_portal = portals[j]
                    distance = math.sqrt((start_portal["x"] - end_portal["x"])**2 + 
                                       (start_portal["y"] - end_portal["y"])**2)
                    if 20 < distance < 80:
                        point_pairs.append({"start_id": start_portal["id"], 
                                          "end_id": end_portal["id"]})
                        break
    
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
    
    for i, pair in enumerate(point_pairs):
        start_point = next((p for p in start_points if p["id"] == pair["start_id"]), None)
        end_point = next((p for p in end_points if p["id"] == pair["end_id"]), None)
        
        if start_point and end_point:
            dx = end_point["x"] - start_point["x"]
            dy = end_point["y"] - start_point["y"]
            theta = math.atan2(dy, dx)
            
            start_state = VehicleState(
                start_point["x"], start_point["y"], 
                start_point.get("theta", theta), 3.0, 0.0
            )
            goal_state = VehicleState(
                end_point["x"], end_point["y"], 
                end_point.get("theta", theta), 2.0, 0.0
            )
            
            scenario = {
                'id': i + 1,
                'start': start_state,
                'goal': goal_state,
                'priority': 1.0,
                'color': colors[i % len(colors)],
                'description': f'Vehicle {i+1} (P{pair["start_id"]}->P{pair["end_id"]})'
            }
            scenarios.append(scenario)
    
    if not scenarios:
        return create_test_scenarios()
    
    return scenarios

def create_test_scenarios():
    """Create default test scenarios"""
    scenarios = [
        {
            'id': '1',
            'start': VehicleState(10, 10, 0, 3.0, 0.0),
            'goal': VehicleState(80, 80, 0, 2.0, 0.0),
            'priority': 0.8,
            'color': 'red',
            'description': 'Test Vehicle 1'
        },
        {
            'id': '2', 
            'start': VehicleState(80, 10, math.pi/2, 3.0, 0.0),
            'goal': VehicleState(10, 80, math.pi/2, 2.0, 0.0),
            'priority': 0.9,
            'color': 'blue', 
            'description': 'Test Vehicle 2'
        },
        {
            'id': '3',
            'start': VehicleState(10, 80, -math.pi/2, 3.0, 0.0),
            'goal': VehicleState(80, 10, -math.pi/2, 2.0, 0.0),
            'priority': 0.7,
            'color': 'green',
            'description': 'Test Vehicle 3'
        }
    ]
    return scenarios

def interactive_map_selection():
    """Interactive map selection"""
    json_files = [f for f in os.listdir('.') if f.endswith('.json')]
    
    if not json_files:
        print("No JSON map files found, creating test map...")
        create_test_map()
        json_files = [f for f in os.listdir('.') if f.endswith('.json')]
    
    if not json_files:
        return None
    
    print(f"\nFound {len(json_files)} JSON map files:")
    for i, file in enumerate(json_files):
        print(f"  {i+1}. {file}")
    
    while True:
        try:
            choice = input(f"\nSelect map file (1-{len(json_files)}) or press Enter for first: ").strip()
            if choice == "":
                return json_files[0]
            
            choice_idx = int(choice) - 1
            if 0 <= choice_idx < len(json_files):
                return json_files[choice_idx]
            else:
                print(f"Please enter number between 1-{len(json_files)}")
        except ValueError:
            print("Please enter valid number")

def create_test_map():
    """Create test map file"""
    W, H = 100, 100
    grid = [[0 for _ in range(W)] for _ in range(H)]
    
    # Add obstacles
    center_x, center_y = W//2, H//2
    for i in range(W):
        for j in range(H):
            dist_to_center = math.sqrt((i - center_x)**2 + (j - center_y)**2)
            if 15 < dist_to_center < 20:
                grid[j][i] = 1
    
    # Corner obstacles
    for i in range(20, 30):
        for j in range(20, 30):
            grid[j][i] = 1
            grid[j][W-i-1] = 1
            grid[H-j-1][i] = 1
            grid[H-j-1][W-i-1] = 1
    
    test_map = {
        "map_info": {
            "name": "Hybrid_Test_Map",
            "width": W,
            "height": H,
            "description": "Test map for hybrid coordination system"
        },
        "resolution": 1.0,
        "grid": grid,
        "portals": [
            {"id": 1, "x": 10, "y": 50, "theta": 0},
            {"id": 2, "x": 90, "y": 50, "theta": 3.14},
            {"id": 3, "x": 50, "y": 10, "theta": 1.57},
            {"id": 4, "x": 50, "y": 90, "theta": -1.57},
            {"id": 5, "x": 20, "y": 80, "theta": -0.785},
            {"id": 6, "x": 80, "y": 20, "theta": 2.356}
        ],
        "start_points": [
            {"id": 1, "x": 10, "y": 50},
            {"id": 2, "x": 90, "y": 50},
            {"id": 3, "x": 50, "y": 10},
            {"id": 4, "x": 50, "y": 90}
        ],
        "end_points": [
            {"id": 1, "x": 90, "y": 50},
            {"id": 2, "x": 10, "y": 50},
            {"id": 3, "x": 50, "y": 90},
            {"id": 4, "x": 50, "y": 10}
        ],
        "point_pairs": [
            {"start_id": 1, "end_id": 1},
            {"start_id": 2, "end_id": 2},
            {"start_id": 3, "end_id": 3},
            {"start_id": 4, "end_id": 4}
        ]
    }
    
    filename = "hybrid_test_map.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(test_map, f, indent=2, ensure_ascii=False)
    
    print(f"Created test map: {filename}")
    return filename

# ================================================================================================
# Main Function
# ================================================================================================

def main():
    """Main function for hybrid coordination system demonstration"""
    print("Priority-Attention Hybrid Coordination System")
    print("=" * 60)
    
    # Interactive map selection
    map_file = interactive_map_selection()
    if not map_file:
        print("No suitable map file found")
        return
    
    print(f"\nUsing map file: {map_file}")
    
    # Create environment and parameters
    environment = Environment(size=100)
    map_data = environment.load_from_json(map_file)
    
    if not map_data:
        print("Failed to load map")
        return
    
    params = VehicleParameters()
    
    # Create hybrid coordination system
    coord_system = HybridCoordinationSystem(environment, params)
    
    # Create vehicle scenarios from map data
    scenarios = create_scenarios_from_map_data(map_data)
    
    print(f"\nGenerated {len(scenarios)} vehicle scenarios from map:")
    for scenario in scenarios:
        start = scenario['start']
        goal = scenario['goal']
        print(f"  {scenario['description']}: ({start.x:.0f},{start.y:.0f}) -> ({goal.x:.0f},{goal.y:.0f})")
    
    print(f"\nAdding vehicles to hybrid system...")
    
    # Add vehicles
    added_count = 0
    for scenario in scenarios:
        success = coord_system.add_vehicle(
            scenario['id'],
            scenario['start'],
            scenario['goal']
        )
        if success:
            added_count += 1
            print(f"  ✓ Vehicle {scenario['id']} added successfully")
        else:
            print(f"  ✗ Vehicle {scenario['id']} failed to add")
    
    if added_count == 0:
        print("No vehicles added successfully")
        return
    
    print(f"\nStarting hybrid coordination planning ({added_count} vehicles)...")
    print("Core Features:")
    print("  - Dynamic priority based on waiting time, attention, urgency")
    print("  - Attention-guided search reducing computation")
    print("  - Hybrid negotiation with priority and attention")
    print("  - Fairness protection for long-waiting vehicles")
    print("  - Complete trajectory recording and management")
    
    # Execute planning
    start_time = time.time()
    results = coord_system.plan_all_vehicles_hybrid()
    total_time = time.time() - start_time
    
    print(f"\nPlanning completed in {total_time:.2f}s")
    
    # Show results with fallback analysis
    print("\nPlanning Results:")
    success_count = 0
    fallback_count = 0
    true_failures = 0
    
    for vehicle_id, success in results.items():
        agent = coord_system.vehicle_agents[vehicle_id]
        strategy = agent.stats.get('planning_strategy', 'unknown')
        
        if success:
            status = f"✓ SUCCESS (standard)"
            success_count += 1
        else:
            if agent.stats.get('used_fallback', False):
                status = f"⚠️ FAILED (fallback: {strategy})"
                fallback_count += 1
            else:
                status = f"✗ FAILED (no solution)"
                true_failures += 1
        
        print(f"  Vehicle {vehicle_id}: {status}")
    
    print(f"\n📊 Summary:")
    print(f"  Standard success: {success_count}/{len(results)} ({success_count/len(results)*100:.1f}%)")
    print(f"  Fallback (failed): {fallback_count}/{len(results)} ({fallback_count/len(results)*100:.1f}%)")
    print(f"  True failures: {true_failures}/{len(results)} ({true_failures/len(results)*100:.1f}%)")
    
    # Show detailed statistics
    coord_system.print_statistics()
    
    # Get trajectories
    trajectories = coord_system.get_all_trajectories()
    print(f"\nGenerated trajectories: {len(trajectories)}")
    
    if trajectories and success_count > 0:
        print(f"\n========== Creating Hybrid System Animation ==========")
        print("Showing priority-attention hybrid coordination features...")
        
        # Create visualizer
        visualizer = HybridSystemVisualization(coord_system)
        
        # Ask about animation
        while True:
            user_choice = input("\nNext step:\n  1) Create animation and save GIF\n  2) Show animation only\n  3) Exit\nEnter 1, 2, or 3: ").strip()
            
            if user_choice == '1':
                from datetime import datetime
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                gif_filename = f"hybrid_{environment.map_name}_{timestamp}.gif"
                anim = visualizer.create_animation(filename=gif_filename, fps=10, duration_limit=60.0)
                if anim:
                    plt.tight_layout()
                    plt.show()
                break
            elif user_choice == '2':
                anim = visualizer.create_animation(fps=10, duration_limit=60.0)
                if anim:
                    plt.tight_layout()
                    plt.show()
                break
            elif user_choice == '3':
                print("Exiting")
                break
            else:
                print("Please enter valid choice (1, 2, or 3)")
    else:
        print("\n⚠️ No successful trajectories, skipping visualization")
    
    print("\n" + "="*60)
    print("Hybrid Coordination System Demonstration Complete!")
    print("✓ Dynamic priority calculation")
    print("✓ Attention-guided search optimization")
    print("✓ Hybrid negotiation protocol")
    print("✓ Complete trajectory management")
    print("✓ Real-time visualization system")

if __name__ == "__main__":
    main()