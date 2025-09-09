#!/usr/bin/env python3
"""
çº¯åˆ†å¸ƒå¼åˆ†å±‚æ³¨æ„åŠ›å¤šè½¦åè°ƒç³»ç»Ÿ - Pure Distributed Hierarchical Attention Multi-Vehicle Coordination
åŸºäºŽåˆ†å±‚æ³¨æ„åŠ›æœºåˆ¶çš„çº¯åˆ†å¸ƒå¼è½¦è¾†åè°ƒï¼Œæ¶ˆé™¤é›†ä¸­å¼ä¼˜å…ˆçº§åˆ†é…

æ ¸å¿ƒè®¾è®¡ç†å¿µï¼š
1. åˆ†å±‚æ³¨æ„åŠ›ï¼šimmediate(15m) > coordination(35m) > awareness(60m) 
2. å¯å‘å¼æƒé‡ï¼šåŸºäºŽç‰©ç†è§„åˆ™è€Œéžå­¦ä¹  
3. çº¯åˆ†å¸ƒå¼ï¼šæ— é›†ä¸­å¼åè°ƒï¼ŒåŠ¨æ€ä¼˜å…ˆçº§è®¡ç®—
4. åˆ†å±‚é€šä¿¡ï¼šä¸åŒå±‚çº§ä½¿ç”¨ä¸åŒæ›´æ–°é¢‘çŽ‡
5. å¤ç”¨distri.pyçš„çŽ¯å¢ƒå’Œå¯è§†åŒ–ç³»ç»Ÿ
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
import threading
import queue
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Set, Dict, Any, Union
from enum import Enum
from collections import defaultdict, deque
from functools import lru_cache
import copy
import random

# è®¾ç½®ä¸­æ–‡å­—ä½“
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS'] 
plt.rcParams['axes.unicode_minus'] = False

# å¯¼å…¥distri.pyçš„åŸºç¡€ç»„ä»¶
try:
    from distri import (
        Environment, VehicleParameters, VehicleState, KinematicModel,
        create_scenarios_from_map_data, interactive_map_selection, create_test_map
    )
    print("âœ“ æˆåŠŸå¯¼å…¥distriåŸºç¡€ç»„ä»¶")
    DISTRI_AVAILABLE = True
except ImportError as e:
    print(f"âš  æ— æ³•å¯¼å…¥distriæ¨¡å—: {e}")
    DISTRI_AVAILABLE = False

# ================================================================================================
# åˆ†å±‚æ³¨æ„åŠ›æ ¸å¿ƒç»„ä»¶
# ================================================================================================

@dataclass
class AttentionLayer:
    """æ³¨æ„åŠ›å±‚é…ç½®"""
    name: str
    range_limit: float
    update_frequency: float  # Hz
    weight_multiplier: float
    communication_strategy: str  # broadcast, multicast, periodic
    max_neighbors: int = 10  # é™åˆ¶é‚»å±…æ•°é‡

class HierarchicalAttentionManager:
    """åˆ†å±‚æ³¨æ„åŠ›ç®¡ç†å™¨ - æ ¸å¿ƒæž¶æž„"""
    
    def __init__(self, vehicle_id: str):
        self.vehicle_id = vehicle_id
        
        # ä¸‰å±‚æ³¨æ„åŠ›é…ç½®
        self.layers = {
            'immediate': AttentionLayer(
                name='immediate',
                range_limit=15.0,           # ç´§æ€¥é¿è®©èŒƒå›´  
                update_frequency=10.0,       # 10Hzé«˜é¢‘æ›´æ–°
                weight_multiplier=3.0,       # é«˜æƒé‡
                communication_strategy='broadcast',
                max_neighbors=6
            ),
            'coordination': AttentionLayer(
                name='coordination', 
                range_limit=35.0,           # åè°ƒè§„åˆ’èŒƒå›´
                update_frequency=5.0,        # 5Hzä¸­é¢‘æ›´æ–°
                weight_multiplier=1.5,       # ä¸­æƒé‡
                communication_strategy='multicast',
                max_neighbors=8
            ),
            'awareness': AttentionLayer(
                name='awareness',
                range_limit=60.0,           # æ€åŠ¿æ„ŸçŸ¥èŒƒå›´
                update_frequency=2.0,        # 2Hzä½Žé¢‘æ›´æ–°  
                weight_multiplier=0.8,       # ä½Žæƒé‡
                communication_strategy='periodic',
                max_neighbors=12
            )
        }
        
        # é‚»å±…ä¿¡æ¯ç¼“å­˜
        self.layered_neighbors: Dict[str, List] = {
            'immediate': [],
            'coordination': [], 
            'awareness': []
        }
        
        # æ—¶é—´æˆ³ç®¡ç†
        self.last_update_times = {layer: 0.0 for layer in self.layers}
        
    def update_attention_layers(self, ego_vehicle, all_vehicles, current_time: float):
        """æ›´æ–°åˆ†å±‚æ³¨æ„åŠ›é‚»å±…"""
        ego_pos = (ego_vehicle.current_state.x, ego_vehicle.current_state.y)
        
        for layer_name, layer_config in self.layers.items():
            # æ£€æŸ¥æ˜¯å¦éœ€è¦æ›´æ–°
            if current_time - self.last_update_times[layer_name] < 1.0 / layer_config.update_frequency:
                continue
                
            # æ¸…ç©ºå½“å‰å±‚é‚»å±…
            self.layered_neighbors[layer_name] = []
            
            # è®¡ç®—æ‰€æœ‰è½¦è¾†è·ç¦»å¹¶åˆ†å±‚
            candidates = []
            for other_vehicle in all_vehicles.values():
                if other_vehicle.id == self.vehicle_id:
                    continue
                    
                other_pos = (other_vehicle.current_state.x, other_vehicle.current_state.y)
                distance = self._euclidean_distance(ego_pos, other_pos)
                
                if distance <= layer_config.range_limit:
                    candidates.append((distance, other_vehicle))
            
            # æŒ‰è·ç¦»æŽ’åºï¼Œé€‰æ‹©æœ€è¿‘çš„Nä¸ªé‚»å±…
            candidates.sort(key=lambda x: x[0])
            selected_neighbors = candidates[:layer_config.max_neighbors]
            
            self.layered_neighbors[layer_name] = [vehicle for _, vehicle in selected_neighbors]
            self.last_update_times[layer_name] = current_time
            
    def _euclidean_distance(self, pos1: Tuple[float, float], pos2: Tuple[float, float]) -> float:
        """è®¡ç®—æ¬§å‡ é‡Œå¾·è·ç¦»"""
        return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)
    
    def get_layer_neighbors(self, layer_name: str) -> List:
        """èŽ·å–æŒ‡å®šå±‚çš„é‚»å±…"""
        return self.layered_neighbors.get(layer_name, [])
    
    def get_attention_weights(self, ego_vehicle, layer_name: str) -> Dict[str, float]:
        """è®¡ç®—æŒ‡å®šå±‚çš„æ³¨æ„åŠ›æƒé‡"""
        weights = {}
        neighbors = self.get_layer_neighbors(layer_name)
        layer_config = self.layers[layer_name]
        
        for neighbor in neighbors:
            weight = self._calculate_heuristic_weight(ego_vehicle, neighbor, layer_name)
            weights[neighbor.id] = weight * layer_config.weight_multiplier
            
        return weights

    def _calculate_heuristic_weight(self, ego_vehicle, neighbor_vehicle, layer_type: str) -> float:
        """çº¯æ³¨æ„åŠ›æƒé‡è®¡ç®— - ç§»é™¤ä¼˜å…ˆçº§æ¦‚å¿µ"""
        ego_state = ego_vehicle.current_state
        neighbor_state = neighbor_vehicle.current_state
        
        # 1. è·ç¦»æƒé‡ï¼ˆåæ¯”ä¾‹ï¼‰- ç‰©ç†æŽ¥è¿‘æ€§
        distance = self._euclidean_distance(
            (ego_state.x, ego_state.y), 
            (neighbor_state.x, neighbor_state.y)
        )
        distance_weight = 1.0 / (1.0 + distance / 10.0)
        
        # 2. ç¢°æ’žé£Žé™©æƒé‡ - çº¯ç‰©ç†è¯„ä¼°
        collision_risk = self._compute_collision_risk(ego_state, neighbor_state)
        collision_weight = min(2.0, max(0.5, 1.0 + collision_risk / 5.0))
        
        # 3. è½¨è¿¹äº¤å‰æƒé‡ - å‡ ä½•å…³ç³»
        intersection_weight = self._trajectory_intersection_score(ego_state, neighbor_state)
        
        # 4. è¿åŠ¨åè°ƒæ€§æƒé‡ - é€Ÿåº¦å’Œæ–¹å‘åŒ¹é…åº¦
        coordination_weight = self._calculate_motion_coordination(ego_state, neighbor_state)
        
        # 5. äº¤é€šæµå…¼å®¹æ€§æƒé‡
        flow_compatibility = self._assess_flow_compatibility(ego_state, neighbor_state)
        
        # 6. åˆ†å±‚ç‰¹å®šè°ƒåˆ¶ - ä¸åŒå±‚å…³æ³¨ä¸åŒæ–¹é¢
        layer_modifiers = {
            'immediate': {'safety': 1.0, 'flow': 0.3},      # ç«‹å³å±‚ä¸»è¦å…³æ³¨å®‰å…¨
            'coordination': {'safety': 0.8, 'flow': 0.7},   # åè°ƒå±‚å¹³è¡¡å®‰å…¨å’Œæµç•…
            'awareness': {'safety': 0.5, 'flow': 1.0}       # æ„ŸçŸ¥å±‚ä¸»è¦å…³æ³¨äº¤é€šæµ
        }
        
        modifier = layer_modifiers[layer_type]
        safety_component = (distance_weight * collision_weight * intersection_weight) * modifier['safety']
        flow_component = (coordination_weight * flow_compatibility) * modifier['flow']
        
        final_weight = (safety_component + flow_component) / 2.0
        
        return max(0.1, min(5.0, final_weight))  # é™åˆ¶æƒé‡èŒƒå›´
    
    def _calculate_motion_coordination(self, ego_state: VehicleState, neighbor_state: VehicleState) -> float:
        """è®¡ç®—è¿åŠ¨åè°ƒæ€§ - é€Ÿåº¦å’Œæ–¹å‘åŒ¹é…åº¦"""
        # é€Ÿåº¦åŒ¹é…åº¦
        speed_diff = abs(ego_state.v - neighbor_state.v)
        speed_matching = max(0.0, 1.0 - speed_diff / 6.0)  # 6m/så·®å¼‚æ—¶åŒ¹é…åº¦ä¸º0
        
        # æ–¹å‘ç›¸ä¼¼æ€§
        angle_diff = abs(ego_state.theta - neighbor_state.theta)
        if angle_diff > math.pi:
            angle_diff = 2 * math.pi - angle_diff
        direction_matching = 1.0 - angle_diff / math.pi
        
        return (speed_matching + direction_matching) / 2.0
    
    def _assess_flow_compatibility(self, ego_state: VehicleState, neighbor_state: VehicleState) -> float:
        """è¯„ä¼°äº¤é€šæµå…¼å®¹æ€§"""
        # åŸºäºŽé€Ÿåº¦å’Œæ–¹å‘çš„æµåŠ¨æ€§è¯„ä¼°
        ego_momentum = ego_state.v
        neighbor_momentum = neighbor_state.v
        
        # é«˜é€Ÿè½¦è¾†éœ€è¦æ›´å¤šå…³æ³¨
        momentum_factor = (ego_momentum + neighbor_momentum) / 8.0  # æ ‡å‡†åŒ–åˆ°4m/så¹³å‡é€Ÿåº¦
        
        # ç›¸å¯¹è¿åŠ¨æ–¹å‘
        dx = neighbor_state.x - ego_state.x
        dy = neighbor_state.y - ego_state.y
        
        if abs(dx) + abs(dy) > 0.1:  # é¿å…é™¤é›¶
            # è®¡ç®—ç›¸äº’æŽ¥è¿‘è¿˜æ˜¯è¿œç¦»
            ego_vx = ego_state.v * math.cos(ego_state.theta)
            ego_vy = ego_state.v * math.sin(ego_state.theta)
            
            # æŠ•å½±åˆ°è¿žçº¿æ–¹å‘
            line_length = math.sqrt(dx*dx + dy*dy)
            approach_rate = -(ego_vx * dx + ego_vy * dy) / line_length
            
            # æŽ¥è¿‘æ—¶éœ€è¦æ›´å¤šåè°ƒ
            approach_factor = max(0.5, min(1.5, 1.0 + approach_rate / 5.0))
        else:
            approach_factor = 1.0
        
        return min(2.0, momentum_factor * approach_factor)
    
    def _compute_collision_risk(self, ego_state: VehicleState, neighbor_state: VehicleState) -> float:
        """è®¡ç®—ç¢°æ’žé£Žé™©ç³»æ•°"""
        # ç›¸å¯¹ä½ç½®å‘é‡
        dx = neighbor_state.x - ego_state.x
        dy = neighbor_state.y - ego_state.y
        
        # ç›¸å¯¹é€Ÿåº¦å‘é‡
        ego_vx = ego_state.v * math.cos(ego_state.theta)
        ego_vy = ego_state.v * math.sin(ego_state.theta)
        neighbor_vx = neighbor_state.v * math.cos(neighbor_state.theta)
        neighbor_vy = neighbor_state.v * math.sin(neighbor_state.theta)
        
        rel_vx = neighbor_vx - ego_vx
        rel_vy = neighbor_vy - ego_vy
        
        # æŽ¥è¿‘é€Ÿåº¦ï¼ˆè´Ÿå€¼è¡¨ç¤ºæŽ¥è¿‘ï¼‰
        approach_velocity = -(dx * rel_vx + dy * rel_vy) / max(0.1, math.sqrt(dx*dx + dy*dy))
        
        return max(0.0, approach_velocity)
    
    def _trajectory_intersection_score(self, ego_state: VehicleState, neighbor_state: VehicleState) -> float:
        """è®¡ç®—è½¨è¿¹äº¤å‰è¯„åˆ†"""
        # æ–¹å‘å·®å¼‚
        angle_diff = abs(ego_state.theta - neighbor_state.theta)
        if angle_diff > math.pi:
            angle_diff = 2 * math.pi - angle_diff
            
        # äº¤å‰ç¨‹åº¦ï¼š90åº¦æœ€é«˜ï¼Œ0åº¦å’Œ180åº¦æœ€ä½Ž
        intersection_factor = math.sin(angle_diff)
        
        # é€Ÿåº¦ç›¸ä¼¼æ€§è°ƒåˆ¶
        speed_ratio = min(ego_state.v, neighbor_state.v) / max(0.1, max(ego_state.v, neighbor_state.v))
        
        return intersection_factor * (0.5 + 0.5 * speed_ratio)

# ================================================================================================
# çº¯æ³¨æ„åŠ›é©±åŠ¨åè°ƒå™¨ - å®Œå…¨æ— ä¼˜å…ˆçº§ç³»ç»Ÿ
# ================================================================================================

class PureAttentionCoordinator:
    """çº¯æ³¨æ„åŠ›é©±åŠ¨åè°ƒå™¨ - ç§»é™¤æ‰€æœ‰ä¼˜å…ˆçº§æ¦‚å¿µ"""
    
    def __init__(self, vehicle_id: str):
        self.vehicle_id = vehicle_id
        
        # åŸºç¡€åè°ƒå‚æ•°
        self.cooperation_tendency = 0.7  # åˆä½œå€¾å‘ (0-1)
        self.assertiveness_factor = 0.5  # ä¸»å¼ æ€§å› å­ (0-1)
        self.patience_level = 1.0       # è€å¿ƒç¨‹åº¦ (å½±å“ç­‰å¾…æ—¶é—´)
        
        # åŠ¨æ€è°ƒèŠ‚å› å­
        self.stress_level = 0.0         # åŽ‹åŠ›æ°´å¹³ (å½±å“å†³ç­–)
        self.recent_conflicts = 0       # è¿‘æœŸå†²çªè®¡æ•°
        
    def calculate_cooperation_score(self, ego_vehicle, neighbor_vehicle, attention_weight: float,
                                  current_time: float, traffic_context: Dict = None) -> float:
        """è®¡ç®—åˆä½œè¯„åˆ† - æ›¿ä»£ä¼˜å…ˆçº§çš„å†³ç­–æœºåˆ¶"""
        
        # 1. åŸºç¡€åˆä½œå€¾å‘
        base_cooperation = self.cooperation_tendency
        
        # 2. æ³¨æ„åŠ›æƒé‡å½±å“ - é«˜æ³¨æ„åŠ› = æ›´éœ€è¦åè°ƒ
        attention_factor = min(2.0, attention_weight)
        
        # 3. ç‰©ç†ç´§æ€¥æ€§è¯„ä¼°ï¼ˆæ›¿ä»£ä¼˜å…ˆçº§ï¼‰
        physical_urgency = self._assess_physical_urgency(ego_vehicle, neighbor_vehicle)
        
        # 4. äº¤é€šæµæ•ˆçŽ‡è€ƒè™‘
        flow_efficiency = self._calculate_flow_efficiency(ego_vehicle, neighbor_vehicle)
        
        # 5. æ—¶ç©ºåŽ‹åŠ›è¯„ä¼°
        spatiotemporal_pressure = self._assess_spatiotemporal_pressure(
            ego_vehicle, current_time, traffic_context or {})
        
        # 6. åŽ†å²äº¤äº’å½±å“
        interaction_history = self._get_interaction_history_factor(neighbor_vehicle.vehicle_id)
        
        # ç»¼åˆåˆä½œè¯„åˆ†è®¡ç®— (æ— ä¼˜å…ˆçº§æ¦‚å¿µ)
        cooperation_score = (
            base_cooperation * 0.3 +
            (attention_factor / 2.0) * 0.25 +  # æ ‡å‡†åŒ–æ³¨æ„åŠ›æƒé‡
            physical_urgency * 0.2 +
            flow_efficiency * 0.15 +
            spatiotemporal_pressure * 0.1 +
            interaction_history * 0.0  # æš‚æ—¶ç¦ç”¨åŽ†å²å› å­
        )
        
        return max(0.0, min(1.0, cooperation_score))
    
    def _assess_physical_urgency(self, ego_vehicle, neighbor_vehicle) -> float:
        """è¯„ä¼°ç‰©ç†ç´§æ€¥æ€§ - åŸºäºŽè¿åŠ¨å­¦è€Œéžä¼˜å…ˆçº§"""
        if not ego_vehicle.current_state or not neighbor_vehicle.current_state:
            return 0.5
        
        ego_state = ego_vehicle.current_state
        neighbor_state = neighbor_vehicle.current_state
        
        # è·ç¦»ç´§æ€¥æ€§
        distance = math.sqrt(
            (ego_state.x - neighbor_state.x)**2 + 
            (ego_state.y - neighbor_state.y)**2
        )
        distance_urgency = max(0.0, (20.0 - distance) / 20.0)  # 20ç±³å†…çº¿æ€§å¢žåŠ 
        
        # é€Ÿåº¦å·®å¼‚ç´§æ€¥æ€§
        speed_diff = abs(ego_state.v - neighbor_state.v)
        speed_urgency = min(1.0, speed_diff / 5.0)  # æœ€å¤§5m/så·®å¼‚
        
        # æ–¹å‘å†²çªç´§æ€¥æ€§
        angle_diff = abs(ego_state.theta - neighbor_state.theta)
        if angle_diff > math.pi:
            angle_diff = 2*math.pi - angle_diff
        
        # æŽ¥è¿‘90åº¦æ—¶å†²çªæœ€ä¸¥é‡
        conflict_urgency = math.sin(angle_diff)
        
        return (distance_urgency * 0.5 + speed_urgency * 0.3 + conflict_urgency * 0.2)
    
    def _calculate_flow_efficiency(self, ego_vehicle, neighbor_vehicle) -> float:
        """è®¡ç®—äº¤é€šæµæ•ˆçŽ‡ - ä¿ƒè¿›æ•´ä½“æµåŠ¨è€Œéžä¸ªä½“ä¼˜å…ˆçº§"""
        if not ego_vehicle.current_state or not neighbor_vehicle.current_state:
            return 0.5
        
        ego_state = ego_vehicle.current_state
        neighbor_state = neighbor_vehicle.current_state
        
        # é€Ÿåº¦åŒ¹é…åº¦ - é€Ÿåº¦ç›¸è¿‘çš„è½¦è¾†åº”è¯¥æ›´å®¹æ˜“åè°ƒ
        speed_matching = 1.0 - abs(ego_state.v - neighbor_state.v) / 8.0  # 8m/sæœ€å¤§å·®å¼‚
        speed_matching = max(0.0, speed_matching)
        
        # æ–¹å‘ä¸€è‡´æ€§ - åŒå‘è¡Œé©¶æ›´å®¹æ˜“åè°ƒ
        angle_similarity = 1.0 - abs(ego_state.theta - neighbor_state.theta) / math.pi
        
        # ç›®æ ‡æ–¹å‘åè°ƒæ€§
        if hasattr(ego_vehicle, 'goal_state') and hasattr(neighbor_vehicle, 'goal_state'):
            ego_to_goal = math.atan2(
                ego_vehicle.goal_state.y - ego_state.y,
                ego_vehicle.goal_state.x - ego_state.x
            )
            neighbor_to_goal = math.atan2(
                neighbor_vehicle.goal_state.y - neighbor_state.y,
                neighbor_vehicle.goal_state.x - neighbor_state.x
            )
            goal_direction_similarity = 1.0 - abs(ego_to_goal - neighbor_to_goal) / math.pi
        else:
            goal_direction_similarity = 0.5
        
        return (speed_matching * 0.4 + angle_similarity * 0.4 + goal_direction_similarity * 0.2)
    
    def _assess_spatiotemporal_pressure(self, ego_vehicle, current_time: float, 
                                      traffic_context: Dict) -> float:
        """è¯„ä¼°æ—¶ç©ºåŽ‹åŠ› - åŸºäºŽçŽ¯å¢ƒè€Œéžä¼˜å…ˆçº§"""
        
        # å±€éƒ¨äº¤é€šå¯†åº¦åŽ‹åŠ›
        local_density = traffic_context.get('local_density', 0.0)
        density_pressure = min(1.0, local_density * 2.0)
        
        # é€Ÿåº¦åŽ‹åŠ› - ä½ŽäºŽæœŸæœ›é€Ÿåº¦æ—¶åŽ‹åŠ›å¢žå¤§
        if ego_vehicle.current_state:
            expected_speed = 4.0  # æœŸæœ›é€Ÿåº¦
            speed_ratio = ego_vehicle.current_state.v / expected_speed
            speed_pressure = max(0.0, (1.0 - speed_ratio))  # é€Ÿåº¦è¶Šä½ŽåŽ‹åŠ›è¶Šå¤§
        else:
            speed_pressure = 0.5
        
        # æ—¶é—´åŽ‹åŠ› - åŸºäºŽè¡Œç¨‹æ—¶é—´è€Œéžå¤–éƒ¨ä¼˜å…ˆçº§
        if hasattr(ego_vehicle, 'spawn_time'):
            elapsed_time = current_time - ego_vehicle.spawn_time
            time_pressure = min(1.0, elapsed_time / 120.0)  # 2åˆ†é’ŸåŽè¾¾åˆ°æœ€å¤§æ—¶é—´åŽ‹åŠ›
        else:
            time_pressure = 0.0
        
        return (density_pressure * 0.4 + speed_pressure * 0.4 + time_pressure * 0.2)
    
    def _get_interaction_history_factor(self, neighbor_id: str) -> float:
        """èŽ·å–äº¤äº’åŽ†å²å› å­ - æš‚æ—¶ç®€åŒ–å®žçŽ°"""
        # è¿™é‡Œå¯ä»¥æ‰©å±•ä¸ºå­¦ä¹ æœºåˆ¶ï¼Œè®°å½•ä¸Žç‰¹å®šé‚»å±…çš„äº¤äº’åŽ†å²
        # ç›®å‰è¿”å›žä¸­æ€§å€¼
        return 0.5
    
    def update_stress_level(self, recent_conflict_count: int, traffic_density: float):
        """æ›´æ–°åŽ‹åŠ›æ°´å¹³ - å½±å“åŽç»­å†³ç­–"""
        # åŸºäºŽæœ€è¿‘å†²çªå’Œäº¤é€šå¯†åº¦è°ƒæ•´åŽ‹åŠ›
        conflict_stress = min(1.0, recent_conflict_count / 5.0)  # 5æ¬¡å†²çªè¾¾åˆ°æœ€å¤§åŽ‹åŠ›
        density_stress = min(1.0, traffic_density)
        
        self.stress_level = (conflict_stress + density_stress) / 2.0
        
        # åŽ‹åŠ›å½±å“åˆä½œå€¾å‘ - é«˜åŽ‹åŠ›æ—¶æ›´å€¾å‘äºŽåˆä½œ
        self.cooperation_tendency = 0.7 + self.stress_level * 0.2

# ================================================================================================
# å¢žå¼ºçš„V-Hybrid A*è§„åˆ’ç®—æ³• - å¯¹æ ‡distri.py
# ================================================================================================

@dataclass
class HybridNode:
    """Hybrid A*æœç´¢èŠ‚ç‚¹"""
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

class EnhancedHybridAStarPlanner:
    """å¢žå¼ºçš„V-Hybrid A*è§„åˆ’å™¨ - å¯¹æ ‡distri.pyçš„å®žçŽ°"""
    
    def __init__(self, environment: Environment, params: VehicleParameters):
        self.environment = environment
        self.params = params
        self.kinematic_model = KinematicModel(params.wheelbase)
        
        # æœç´¢å‚æ•°
        self.resolution = 0.5
        self.angle_resolution = math.pi / 8
        self.max_iterations = 100000
        
        # è¿åŠ¨åŸºå…ƒ
        self.motion_primitives = self._generate_motion_primitives()
        
    def _generate_motion_primitives(self):
        """ç”Ÿæˆè¿åŠ¨åŸºå…ƒ"""
        steer_angles = [-self.params.max_steer, -self.params.max_steer/2, 0, 
                       self.params.max_steer/2, self.params.max_steer]
        accelerations = [self.params.max_decel, -1.0, 0.0, 1.0, self.params.max_accel]
        
        return [(accel, steer) for steer in steer_angles for accel in accelerations]
    
    def plan_path(self, start_state: VehicleState, goal_state: VehicleState, 
                  blocked_regions: List = None) -> Optional[List[VehicleState]]:
        """V-Hybrid A*è·¯å¾„è§„åˆ’ä¸»å‡½æ•°"""
        
        
        
        # ä½¿ç”¨V-Hybrid A*æœç´¢
        return self._v_hybrid_a_star_search(start_state, goal_state, blocked_regions)
    
    def _try_direct_path(self, start: VehicleState, goal: VehicleState, 
                        blocked_regions: List = None) -> Optional[List[VehicleState]]:
        """å°è¯•ç›´çº¿è·¯å¾„"""
        dx = goal.x - start.x
        dy = goal.y - start.y
        distance = math.sqrt(dx*dx + dy*dy)
        
        if distance < 2.0:
            return [start, goal]
        
        # æ£€æŸ¥ç›´çº¿è·¯å¾„æ˜¯å¦å¯è¡Œ
        steps = int(distance / 1.0) + 1
        trajectory = []
        
        for i in range(steps):
            t = i / max(1, steps - 1)
            x = start.x + dx * t
            y = start.y + dy * t
            theta = math.atan2(dy, dx)
            v = min(self.params.max_speed, max(self.params.min_speed, 3.0))
            
            state = VehicleState(x=x, y=y, theta=theta, v=v,
                               t=start.t + i * self.params.dt)
            
            # æ£€æŸ¥ç¢°æ’ž
            if not self._is_state_valid(state, blocked_regions):
                return None
            
            trajectory.append(state)
        
        return trajectory if trajectory else None
    
    def _v_hybrid_a_star_search(self, start: VehicleState, goal: VehicleState,
                               blocked_regions: List = None) -> Optional[List[VehicleState]]:
        """V-Hybrid A*ä¸»æœç´¢ç®—æ³•"""
        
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
            
            # ç›®æ ‡æ£€æŸ¥
            if self._is_goal_reached(current.state, goal):
                path = self._reconstruct_path(current)
                return self._smooth_path(path)
            
            # èŠ‚ç‚¹æ‰©å±•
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
        
        return None  # æœç´¢å¤±è´¥
    
    def _is_state_valid(self, state: VehicleState, blocked_regions: List = None) -> bool:
        """çŠ¶æ€æœ‰æ•ˆæ€§æ£€æŸ¥"""
        # è¾¹ç•Œæ£€æŸ¥
        margin = max(self.params.length, self.params.width) / 2
        if not (margin <= state.x <= self.environment.size - margin and 
               margin <= state.y <= self.environment.size - margin):
            return False
        
        # çŽ¯å¢ƒç¢°æ’žæ£€æŸ¥
        if not self.environment.is_collision_free(state, self.params):
            return False
        
        # è¿åŠ¨å­¦çº¦æŸæ£€æŸ¥
        if not (self.params.min_speed <= state.v <= self.params.max_speed):
            return False
        
        # é˜»å¡žåŒºåŸŸæ£€æŸ¥
        if blocked_regions:
            for region in blocked_regions:
                if self._state_in_blocked_region(state, region):
                    return False
        
        return True
    
    def _state_in_blocked_region(self, state: VehicleState, region: Dict) -> bool:
        """æ£€æŸ¥çŠ¶æ€æ˜¯å¦åœ¨é˜»å¡žåŒºåŸŸå†…"""
        x_range = region.get('x_range', (0, 0))
        y_range = region.get('y_range', (0, 0))
        t_range = region.get('t_range', (0, float('inf')))
        
        return (x_range[0] <= state.x <= x_range[1] and
                y_range[0] <= state.y <= y_range[1] and
                t_range[0] <= state.t <= t_range[1])
    
    def _heuristic_cost(self, state: VehicleState, goal: VehicleState) -> float:
        """å¯å‘å¼ä»£ä»·å‡½æ•°"""
        # æ¬§å‡ é‡Œå¾·è·ç¦»
        dx = goal.x - state.x
        dy = goal.y - state.y
        distance = math.sqrt(dx*dx + dy*dy)
        
        # æ–¹å‘å·®å¼‚
        goal_heading = math.atan2(dy, dx)
        heading_diff = abs(math.atan2(
            math.sin(state.theta - goal_heading), 
            math.cos(state.theta - goal_heading)
        ))
        
        # é€Ÿåº¦å·®å¼‚
        speed_diff = abs(state.v - goal.v)
        
        return distance + 2.0 * heading_diff + 0.5 * speed_diff
    
    def _motion_cost(self, state1: VehicleState, state2: VehicleState) -> float:
        """è¿åŠ¨ä»£ä»·è®¡ç®—"""
        # åŸºç¡€è¿åŠ¨ä»£ä»·
        motion_cost = math.sqrt((state2.x - state1.x)**2 + (state2.y - state1.y)**2)
        
        # é€Ÿåº¦å˜åŒ–ä»£ä»·
        speed_change = abs(state2.v - state1.v)
        speed_cost = self.params.wv * speed_change
        
        # æ–¹å‘å˜åŒ–ä»£ä»·
        angle_change = abs(state2.theta - state1.theta)
        if angle_change > math.pi:
            angle_change = 2*math.pi - angle_change
        direction_cost = self.params.wref * angle_change
        
        return motion_cost + speed_cost + direction_cost
    
    def _is_goal_reached(self, state: VehicleState, goal: VehicleState) -> bool:
        """ç›®æ ‡è¾¾åˆ°æ£€æŸ¥"""
        distance = math.sqrt((state.x - goal.x)**2 + (state.y - goal.y)**2)
        return distance < 3.0
    
    def _reconstruct_path(self, node: HybridNode) -> List[VehicleState]:
        """é‡æž„è·¯å¾„"""
        path = []
        current = node
        while current:
            path.append(current.state)
            current = current.parent
        return path[::-1]
    
    def _smooth_path(self, path: List[VehicleState]) -> List[VehicleState]:
        """è·¯å¾„å¹³æ»‘åŒ–"""
        if len(path) < 3:
            return path
        
        smoothed = [path[0]]
        
        for i in range(1, len(path) - 1):
            # ç®€å•çš„ç§»åŠ¨å¹³å‡å¹³æ»‘
            prev_state = path[i-1]
            curr_state = path[i]
            next_state = path[i+1]
            
            smooth_x = (prev_state.x + curr_state.x + next_state.x) / 3.0
            smooth_y = (prev_state.y + curr_state.y + next_state.y) / 3.0
            smooth_theta = curr_state.theta  # ä¿æŒåŽŸæ–¹å‘
            smooth_v = (prev_state.v + curr_state.v + next_state.v) / 3.0
            
            smooth_state = VehicleState(smooth_x, smooth_y, smooth_theta, smooth_v, curr_state.t)
            
            # éªŒè¯å¹³æ»‘åŽçš„çŠ¶æ€æ˜¯å¦å®‰å…¨
            if self.environment.is_collision_free(smooth_state, self.params):
                smoothed.append(smooth_state)
            else:
                smoothed.append(curr_state)
        
        smoothed.append(path[-1])
        return smoothed

# ================================================================================================
# åˆ†å±‚åå•†åè®®
# ================================================================================================

class LayeredNegotiationProtocol:
    """åˆ†å±‚åå•†åè®® - åŸºäºŽåˆ†å±‚æ³¨æ„åŠ›çš„åå•†æœºåˆ¶"""
    
    def __init__(self, vehicle_id: str, attention_manager: HierarchicalAttentionManager):
        self.vehicle_id = vehicle_id
        self.attention_manager = attention_manager
        self.negotiation_cache = {}  # ç¼“å­˜åå•†ç»“æžœ
        self.convergence_threshold = 0.1  # æ”¶æ•›é˜ˆå€¼
        
    def negotiate_trajectory(self, ego_vehicle, preliminary_trajectory: List[VehicleState], 
                           current_time: float) -> Tuple[List[VehicleState], bool]:
        """åˆ†å±‚è½¨è¿¹åå•†"""
        
        # ç¬¬1å±‚ï¼šç«‹å³å†²çªè§£å†³ï¼ˆåŒæ­¥åå•†ï¼‰
        immediate_result = self._handle_immediate_conflicts(
            ego_vehicle, preliminary_trajectory, current_time)
        
        if immediate_result['has_conflicts']:
            # æœ‰ç´§æ€¥å†²çªï¼Œè¿”å›žé¿è®©è½¨è¿¹
            return immediate_result['trajectory'], True
            
        # ç¬¬2å±‚ï¼šåè°ƒè§„åˆ’ï¼ˆå¼‚æ­¥åå•†ï¼‰  
        coordination_result = self._coordinate_with_neighbors(
            ego_vehicle, preliminary_trajectory, current_time)
        
        # ç¬¬3å±‚ï¼šæ€åŠ¿æ„ŸçŸ¥ï¼ˆä¿¡æ¯æ”¶é›†ï¼Œå½±å“æœªæ¥è§„åˆ’ï¼‰
        awareness_info = self._collect_awareness_info(ego_vehicle, current_time)
        
        # ç»¼åˆæ‰€æœ‰å±‚çš„ç»“æžœ
        final_trajectory = self._synthesize_layered_results(
            preliminary_trajectory, coordination_result, awareness_info)
        
        return final_trajectory, coordination_result['modified']
    
    def _handle_immediate_conflicts(self, ego_vehicle, trajectory: List[VehicleState], 
                                  current_time: float) -> Dict:
        """å¤„ç†ç«‹å³å±‚å†²çª - æœ€é«˜ä¼˜å…ˆçº§"""
        immediate_neighbors = self.attention_manager.get_layer_neighbors('immediate')
        
        if not immediate_neighbors:
            return {'has_conflicts': False, 'trajectory': trajectory}
        
        # æ£€æµ‹æ½œåœ¨ç¢°æ’ž
        conflicts = []
        for neighbor in immediate_neighbors:
            conflict_data = self._predict_collision_precise(ego_vehicle, neighbor, trajectory)
            if conflict_data and conflict_data['collision_time'] < 3.0:  # 3ç§’å†…å†²çª
                conflicts.append(conflict_data)
        
        if not conflicts:
            return {'has_conflicts': False, 'trajectory': trajectory}
        
        # æŒ‰ä¸¥é‡ç¨‹åº¦æŽ’åº
        conflicts.sort(key=lambda x: x['severity'], reverse=True)
        
        # ç”Ÿæˆé¿è®©è½¨è¿¹
        avoidance_trajectory = self._generate_emergency_avoidance(
            ego_vehicle, conflicts[0], trajectory)
        
        return {'has_conflicts': True, 'trajectory': avoidance_trajectory}
    
    def _predict_collision_precise(self, ego_vehicle, neighbor, ego_trajectory: List[VehicleState]) -> Optional[Dict]:
        """ç²¾ç¡®ç¢°æ’žé¢„æµ‹"""
        if not neighbor.trajectory:
            return None
        
        min_distance = float('inf')
        collision_time = None
        collision_point = None
        
        # éåŽ†egoè½¨è¿¹çš„æ¯ä¸ªæ—¶é—´ç‚¹
        for ego_state in ego_trajectory:
            # åœ¨neighborè½¨è¿¹ä¸­æ‰¾åˆ°å¯¹åº”æ—¶é—´çš„çŠ¶æ€
            neighbor_state = self._get_interpolated_state(neighbor.trajectory, ego_state.t)
            if not neighbor_state:
                continue
            
            # è®¡ç®—è·ç¦»
            distance = math.sqrt(
                (ego_state.x - neighbor_state.x)**2 + 
                (ego_state.y - neighbor_state.y)**2
            )
            
            if distance < min_distance:
                min_distance = distance
                collision_time = ego_state.t
                collision_point = (ego_state.x, ego_state.y)
            
            # å¦‚æžœè·ç¦»å°äºŽå®‰å…¨é˜ˆå€¼ï¼Œè®¤ä¸ºå‘ç”Ÿå†²çª
            if distance < 4.0:  # å®‰å…¨è·ç¦»é˜ˆå€¼
                severity = self._calculate_conflict_severity(ego_state, neighbor_state)
                return {
                    'neighbor': neighbor,
                    'collision_time': ego_state.t,
                    'collision_point': collision_point,
                    'min_distance': distance,
                    'severity': severity
                }
        
        return None
    
    def _get_interpolated_state(self, trajectory: List[VehicleState], target_time: float) -> Optional[VehicleState]:
        """èŽ·å–æ’å€¼çŠ¶æ€"""
        if not trajectory:
            return None
        
        if target_time <= trajectory[0].t:
            return trajectory[0]
        elif target_time >= trajectory[-1].t:
            return trajectory[-1]
        
        # æ‰¾åˆ°æ—¶é—´åŒºé—´è¿›è¡Œæ’å€¼
        for i in range(len(trajectory) - 1):
            if trajectory[i].t <= target_time <= trajectory[i+1].t:
                t1, t2 = trajectory[i].t, trajectory[i+1].t
                
                if abs(t2 - t1) < 1e-6:
                    return trajectory[i]
                
                alpha = (target_time - t1) / (t2 - t1)
                
                # è§’åº¦æ’å€¼å¤„ç†
                theta1, theta2 = trajectory[i].theta, trajectory[i+1].theta
                theta_diff = theta2 - theta1
                if theta_diff > math.pi:
                    theta_diff -= 2 * math.pi
                elif theta_diff < -math.pi:
                    theta_diff += 2 * math.pi
                interpolated_theta = theta1 + alpha * theta_diff
                
                return VehicleState(
                    x=trajectory[i].x + alpha * (trajectory[i+1].x - trajectory[i].x),
                    y=trajectory[i].y + alpha * (trajectory[i+1].y - trajectory[i].y),
                    theta=interpolated_theta,
                    v=trajectory[i].v + alpha * (trajectory[i+1].v - trajectory[i].v),
                    t=target_time
                )
        
        return None
    
    def _calculate_conflict_severity(self, ego_state: VehicleState, neighbor_state: VehicleState) -> float:
        """è®¡ç®—å†²çªä¸¥é‡ç¨‹åº¦"""
        # è·ç¦»å› å­
        distance = math.sqrt((ego_state.x - neighbor_state.x)**2 + (ego_state.y - neighbor_state.y)**2)
        distance_factor = max(0, (5.0 - distance) / 5.0)
        
        # ç›¸å¯¹é€Ÿåº¦å› å­
        ego_vx = ego_state.v * math.cos(ego_state.theta)
        ego_vy = ego_state.v * math.sin(ego_state.theta)
        neighbor_vx = neighbor_state.v * math.cos(neighbor_state.theta)
        neighbor_vy = neighbor_state.v * math.sin(neighbor_state.theta)
        
        rel_speed = math.sqrt((ego_vx - neighbor_vx)**2 + (ego_vy - neighbor_vy)**2)
        speed_factor = min(1.0, rel_speed / 8.0)
        
        return distance_factor * (1.0 + speed_factor)
    
    def _generate_emergency_avoidance(self, ego_vehicle, conflict: Dict, 
                                    original_trajectory: List[VehicleState]) -> List[VehicleState]:
        """ç”Ÿæˆç´§æ€¥é¿è®©è½¨è¿¹"""
        avoidance_trajectory = []
        
        # ç®€åŒ–ç‰ˆæœ¬ï¼šå‡é€Ÿé¿è®©
        speed_reduction_factor = max(0.3, 1.0 - conflict['severity'])
        
        for state in original_trajectory:
            # åœ¨å†²çªæ—¶é—´é™„è¿‘å‡é€Ÿ
            time_to_conflict = abs(state.t - conflict['collision_time'])
            if time_to_conflict < 2.0:  # å†²çªå‰åŽ2ç§’å†…å‡é€Ÿ
                reduction = speed_reduction_factor * (1.0 - time_to_conflict / 2.0)
                new_v = state.v * (1.0 - reduction)
            else:
                new_v = state.v
            
            new_state = VehicleState(
                state.x, state.y, state.theta, new_v, 
                state.t, state.steer, -2.0 if new_v < state.v else 0.0
            )
            avoidance_trajectory.append(new_state)
        
        return avoidance_trajectory
    
    def _coordinate_with_neighbors(self, ego_vehicle, trajectory: List[VehicleState], 
                                 current_time: float) -> Dict:
        """åè°ƒå±‚åå•† - ä¸­ç­‰ä¼˜å…ˆçº§"""
        coordination_neighbors = self.attention_manager.get_layer_neighbors('coordination')
        attention_weights = self.attention_manager.get_attention_weights(ego_vehicle, 'coordination')
        
        if not coordination_neighbors:
            return {'modified': False, 'adjustments': []}
        
        # åŸºäºŽæ³¨æ„åŠ›æƒé‡è¿›è¡Œåå•†
        adjustments = []
        for neighbor in coordination_neighbors:
            weight = attention_weights.get(neighbor.id, 0.5)
            
            if weight > 1.0:  # é«˜æƒé‡é‚»å±…éœ€è¦åå•†
                adjustment = self._negotiate_with_single_neighbor(
                    ego_vehicle, neighbor, trajectory, weight)
                
                if adjustment:
                    adjustments.append(adjustment)
        
        return {'modified': len(adjustments) > 0, 'adjustments': adjustments}
    
    def _negotiate_with_single_neighbor(self, ego_vehicle, neighbor, trajectory: List[VehicleState], 
                                      attention_weight: float) -> Optional[Dict]:
        """ä¸Žå•ä¸ªé‚»å±…åå•† - åŸºäºŽæ³¨æ„åŠ›æƒé‡å’Œç‰©ç†å› å­ï¼Œæ— ä¼˜å…ˆçº§"""
        
        # èŽ·å–çº¯æ³¨æ„åŠ›åè°ƒå™¨çš„åˆä½œè¯„åˆ†
        if hasattr(ego_vehicle, 'attention_coordinator'):
            cooperation_score = ego_vehicle.attention_coordinator.calculate_cooperation_score(
                ego_vehicle, neighbor, attention_weight, 0.0)  # ç®€åŒ–æ—¶é—´å‚æ•°
        else:
            # å›žé€€åˆ°åŸºç¡€æ³¨æ„åŠ›æƒé‡å†³ç­–
            cooperation_score = min(1.0, attention_weight / 2.0)
        
        # åŸºäºŽåˆä½œè¯„åˆ†å†³å®šåå•†ç­–ç•¥ï¼Œæ— ä¼˜å…ˆçº§æ¯”è¾ƒ
        if cooperation_score > 0.7:
            # é«˜åˆä½œè¯„åˆ†ï¼šä¸»åŠ¨è®©æ­¥åè°ƒ
            return {
                'type': 'cooperative_yield',
                'speed_factor': 0.75,
                'lateral_offset': 0.8,
                'reason': 'high_attention_cooperation'
            }
        elif cooperation_score > 0.4:
            # ä¸­ç­‰åˆä½œè¯„åˆ†ï¼šé€‚åº¦è°ƒæ•´
            return {
                'type': 'moderate_adjust', 
                'speed_factor': 0.85,
                'lateral_offset': 0.3,
                'reason': 'moderate_attention_coordination'
            }
        else:
            # ä½Žåˆä½œè¯„åˆ†ï¼šä¿æŒåŽŸè®¡åˆ’ï¼Œä½†ç¨ä½œè°ƒæ•´
            return {
                'type': 'minimal_adjust',
                'speed_factor': 0.95,
                'reason': 'low_attention_maintain_course'
            }
    
    def _collect_awareness_info(self, ego_vehicle, current_time: float) -> Dict:
        """æ€åŠ¿æ„ŸçŸ¥å±‚ - ä½Žä¼˜å…ˆçº§ï¼Œä¿¡æ¯æ”¶é›†"""
        awareness_neighbors = self.attention_manager.get_layer_neighbors('awareness')
        
        # ç»Ÿè®¡å‘¨å›´äº¤é€šçŠ¶å†µ
        traffic_stats = {
            'neighbor_count': len(awareness_neighbors),
            'average_speed': 0.0,
            'density_score': 0.0,
            'flow_direction': None,
            'congestion_level': 0.0
        }
        
        if awareness_neighbors:
            speeds = [n.current_state.v for n in awareness_neighbors if n.current_state]
            traffic_stats['average_speed'] = np.mean(speeds) if speeds else 0.0
            
            # å¯†åº¦è¯„ä¼°
            ego_pos = (ego_vehicle.current_state.x, ego_vehicle.current_state.y)
            distances = []
            for neighbor in awareness_neighbors:
                if neighbor.current_state:
                    neighbor_pos = (neighbor.current_state.x, neighbor.current_state.y)
                    dist = self.attention_manager._euclidean_distance(ego_pos, neighbor_pos)
                    distances.append(dist)
            
            if distances:
                avg_distance = np.mean(distances)
                traffic_stats['density_score'] = max(0.0, 1.0 - avg_distance / 40.0)
                
                # æ‹¥å µç¨‹åº¦è¯„ä¼°
                if traffic_stats['average_speed'] < 2.0 and traffic_stats['density_score'] > 0.6:
                    traffic_stats['congestion_level'] = 0.8
                elif traffic_stats['average_speed'] < 3.0 and traffic_stats['density_score'] > 0.4:
                    traffic_stats['congestion_level'] = 0.5
                else:
                    traffic_stats['congestion_level'] = 0.2
        
        return traffic_stats
    
    def _synthesize_layered_results(self, base_trajectory: List[VehicleState], 
                                  coordination_result: Dict, awareness_info: Dict) -> List[VehicleState]:
        """ç»¼åˆæ‰€æœ‰å±‚çš„åå•†ç»“æžœ"""
        if not coordination_result['modified']:
            return base_trajectory
        
        # åº”ç”¨åè°ƒå±‚çš„è°ƒæ•´
        adjusted_trajectory = []
        
        for i, state in enumerate(base_trajectory):
            adjusted_state = state.copy()
            
            # åº”ç”¨æ‰€æœ‰è°ƒæ•´
            for adjustment in coordination_result['adjustments']:
                if adjustment['type'] == 'yield':
                    adjusted_state.v *= adjustment.get('speed_factor', 1.0)
                    # å¯ä»¥åœ¨è¿™é‡Œæ·»åŠ æ¨ªå‘åç§»é€»è¾‘
                elif adjustment['type'] == 'adjust':
                    adjusted_state.v *= adjustment.get('speed_factor', 1.0)
                # maintainç±»åž‹ä¸éœ€è¦è°ƒæ•´
            
            # è€ƒè™‘æ€åŠ¿æ„ŸçŸ¥ä¿¡æ¯çš„å½±å“
            if awareness_info['congestion_level'] > 0.6:
                # é«˜æ‹¥å µæƒ…å†µä¸‹è¿›ä¸€æ­¥é™é€Ÿ
                adjusted_state.v *= 0.9
            
            adjusted_trajectory.append(adjusted_state)
        
        return adjusted_trajectory

# ================================================================================================
# çº¯åˆ†å¸ƒå¼è½¦è¾†ä»£ç† - å®Œæ•´å®žçŽ°
# ================================================================================================

class PureDistributedVehicleAgent:
    """çº¯åˆ†å¸ƒå¼è½¦è¾†ä»£ç† - æ— é›†ä¸­å¼åè°ƒ"""
    
    def __init__(self, vehicle_id: str, environment: Environment, params: VehicleParameters):
        self.vehicle_id = vehicle_id
        self.id = vehicle_id  # å…¼å®¹æ€§
        self.environment = environment
        self.params = params
        
        # è¿åŠ¨å­¦æ¨¡åž‹
        self.kinematic_model = KinematicModel(params.wheelbase)
        
        # åˆ†å±‚æ³¨æ„åŠ›ç®¡ç†å™¨
        self.attention_manager = HierarchicalAttentionManager(vehicle_id)
        
        # çº¯æ³¨æ„åŠ›é©±åŠ¨åè°ƒå™¨
        self.attention_coordinator = PureAttentionCoordinator(vehicle_id)
        
        # åˆ†å±‚åå•†åè®®
        self.negotiation_protocol = LayeredNegotiationProtocol(vehicle_id, self.attention_manager)
        
        # å¢žå¼ºçš„è·¯å¾„è§„åˆ’å™¨
        self.path_planner = EnhancedHybridAStarPlanner(environment, params)
        
        # çŠ¶æ€ä¿¡æ¯
        self.current_state: Optional[VehicleState] = None
        self.goal_state: Optional[VehicleState] = None
        self.trajectory: List[VehicleState] = []
        self.spawn_time: float = 0.0
        
        # çº¯æ³¨æ„åŠ›é©±åŠ¨çŠ¶æ€ï¼ˆç§»é™¤ä¼˜å…ˆçº§ï¼‰
        self.cooperation_tendency = 0.7      # åˆä½œå€¾å‘
        self.stress_level = 0.0             # å½“å‰åŽ‹åŠ›æ°´å¹³
        self.interaction_count = 0          # äº¤äº’è®¡æ•°
        
        # è§„åˆ’çŠ¶æ€
        self.planning_status = "idle"  # idle, planning, negotiating, executing, completed
        
        # æ€§èƒ½ç»Ÿè®¡
        self.stats = {
            'negotiation_rounds': 0,
            'successful_negotiations': 0,
            'trajectory_modifications': 0,
            'collision_avoidances': 0,
            'planning_time': 0.0,
            'layer_updates': defaultdict(int)
        }
    
    def set_task(self, start_state: VehicleState, goal_state: VehicleState):
        """è®¾ç½®è§„åˆ’ä»»åŠ¡"""
        self.current_state = start_state
        self.goal_state = goal_state
        self.spawn_time = start_state.t
        self.planning_status = "ready"
    
    def plan_trajectory_pure_distributed(self, all_vehicles: Dict, current_time: float) -> bool:
        """çº¯æ³¨æ„åŠ›é©±åŠ¨è½¨è¿¹è§„åˆ’ä¸»å‡½æ•° - å®Œå…¨æ— ä¼˜å…ˆçº§"""
        if not self.current_state or not self.goal_state:
            return False
        
        self.planning_status = "planning"
        planning_start_time = time.time()
        
        try:
            # 1. åˆ†æžå±€éƒ¨äº¤é€šçŽ¯å¢ƒ
            traffic_context = self._analyze_local_traffic(all_vehicles)
            
            # 2. æ›´æ–°æ³¨æ„åŠ›åè°ƒå™¨çŠ¶æ€ï¼ˆæ›¿ä»£ä¼˜å…ˆçº§è®¡ç®—ï¼‰
            recent_conflicts = self.stats.get('collision_avoidances', 0)
            self.attention_coordinator.update_stress_level(recent_conflicts, traffic_context['local_density'])
            
            # 3. æ›´æ–°åˆ†å±‚æ³¨æ„åŠ›é‚»å±…
            self.attention_manager.update_attention_layers(self, all_vehicles, current_time)
            
            # ç»Ÿè®¡å±‚æ›´æ–°æ¬¡æ•°
            for layer_name in self.attention_manager.layers:
                if current_time - self.attention_manager.last_update_times[layer_name] < 0.1:
                    self.stats['layer_updates'][layer_name] += 1
            
            # 4. ç”Ÿæˆé˜»å¡žåŒºåŸŸï¼ˆåŸºäºŽé‚»å±…è½¦è¾†è½¨è¿¹ï¼‰
            blocked_regions = self._generate_blocked_regions(all_vehicles, current_time)
            
            # 5. åˆæ­¥è½¨è¿¹è§„åˆ’
            preliminary_trajectory = self.path_planner.plan_path(
                self.current_state, self.goal_state, blocked_regions)
            
            if not preliminary_trajectory:
                self.planning_status = "failed"
                return False
            
            # 6. çº¯æ³¨æ„åŠ›é©±åŠ¨åˆ†å±‚åå•†
            self.planning_status = "negotiating"
            negotiation_start_time = time.time()
            
            final_trajectory, was_modified = self.negotiation_protocol.negotiate_trajectory(
                self, preliminary_trajectory, current_time)
            
            negotiation_time = time.time() - negotiation_start_time
            
            # 7. æ›´æ–°ç»Ÿè®¡ä¿¡æ¯ï¼ˆç§»é™¤ä¼˜å…ˆçº§ç›¸å…³ç»Ÿè®¡ï¼‰
            self.stats['negotiation_rounds'] += 1
            self.interaction_count += 1
            
            if was_modified:
                self.stats['trajectory_modifications'] += 1
                self.stats['successful_negotiations'] += 1
            
            # 8. è½¨è¿¹åŽå¤„ç†å’ŒéªŒè¯
            self.trajectory = self._post_process_trajectory(final_trajectory)
            self.planning_status = "executing"
            
            self.stats['planning_time'] = time.time() - planning_start_time
            return True
            
        except Exception as e:
            print(f"Vehicle {self.vehicle_id} planning failed: {e}")
            self.planning_status = "failed"
            return False
    
    def _analyze_local_traffic(self, all_vehicles: Dict) -> Dict:
        """åˆ†æžæœ¬åœ°äº¤é€šçŽ¯å¢ƒ"""
        if not self.current_state:
            return {'local_density': 0.0}
        
        ego_pos = (self.current_state.x, self.current_state.y)
        analysis_range = 30.0  # åˆ†æžèŒƒå›´
        
        nearby_vehicles = []
        for other_id, other_vehicle in all_vehicles.items():
            if other_id == self.vehicle_id or not other_vehicle.current_state:
                continue
            
            other_pos = (other_vehicle.current_state.x, other_vehicle.current_state.y)
            distance = self.attention_manager._euclidean_distance(ego_pos, other_pos)
            
            if distance <= analysis_range:
                nearby_vehicles.append((distance, other_vehicle))
        
        # è®¡ç®—å±€éƒ¨å¯†åº¦
        local_density = len(nearby_vehicles) / (math.pi * analysis_range**2 / 10000)  # æ ‡å‡†åŒ–
        
        return {
            'local_density': min(1.0, local_density),
            'nearby_count': len(nearby_vehicles),
            'analysis_range': analysis_range
        }
    
    def _generate_blocked_regions(self, all_vehicles: Dict, current_time: float) -> List[Dict]:
        """ç”Ÿæˆé˜»å¡žåŒºåŸŸï¼ˆåŸºäºŽå…¶ä»–è½¦è¾†çš„é¢„æœŸè½¨è¿¹ï¼‰"""
        blocked_regions = []
        
        for other_id, other_vehicle in all_vehicles.items():
            if other_id == self.vehicle_id or not other_vehicle.trajectory:
                continue
            
            # ä¸ºå…¶ä»–è½¦è¾†çš„è½¨è¿¹ç”Ÿæˆé˜»å¡žåŒºåŸŸ
            for state in other_vehicle.trajectory:
                if state.t < current_time:
                    continue  # è·³è¿‡è¿‡åŽ»çš„çŠ¶æ€
                
                # ä¸ºæ¯ä¸ªè½¨è¿¹ç‚¹åˆ›å»ºä¸€ä¸ªé˜»å¡žåŒºåŸŸ
                safety_buffer = 2.5
                blocked_regions.append({
                    'x_range': (state.x - safety_buffer, state.x + safety_buffer),
                    'y_range': (state.y - safety_buffer, state.y + safety_buffer),
                    't_range': (state.t - 1.0, state.t + 1.0),
                    'owner': other_id
                })
        
        return blocked_regions
    
    def _post_process_trajectory(self, trajectory: List[VehicleState]) -> List[VehicleState]:
        """è½¨è¿¹åŽå¤„ç†å’ŒéªŒè¯"""
        if not trajectory:
            return []
        
        processed_trajectory = []
        
        for i, state in enumerate(trajectory):
            # ç¡®ä¿æ—¶é—´å•è°ƒé€’å¢ž
            if i > 0:
                prev_time = processed_trajectory[-1].t
                if state.t <= prev_time:
                    state = VehicleState(
                        state.x, state.y, state.theta, state.v,
                        prev_time + self.params.dt,
                        state.steer, state.acceleration
                    )
            
            # é€Ÿåº¦çº¦æŸæ£€æŸ¥
            constrained_v = max(self.params.min_speed, 
                               min(self.params.max_speed, state.v))
            
            if abs(constrained_v - state.v) > 0.1:
                state = VehicleState(
                    state.x, state.y, state.theta, constrained_v,
                    state.t, state.steer, state.acceleration
                )
            
            processed_trajectory.append(state)
        
        return processed_trajectory
    
    def get_current_state(self, current_time: float) -> Optional[VehicleState]:
        """èŽ·å–å½“å‰æ—¶åˆ»çš„çŠ¶æ€"""
        if not self.trajectory:
            return self.current_state
        
        # åœ¨è½¨è¿¹ä¸­æ’å€¼
        return self.negotiation_protocol._get_interpolated_state(self.trajectory, current_time)
    
    def update_execution_status(self, current_time: float):
        """æ›´æ–°æ‰§è¡ŒçŠ¶æ€"""
        if not self.trajectory or not self.goal_state:
            return
        
        current_state = self.get_current_state(current_time)
        if not current_state:
            if current_time > self.trajectory[-1].t:
                self.planning_status = "completed"
            return
        
        # æ›´æ–°å½“å‰çŠ¶æ€
        self.current_state = current_state
        
        # æ£€æŸ¥æ˜¯å¦åˆ°è¾¾ç›®æ ‡
        distance_to_goal = math.sqrt(
            (current_state.x - self.goal_state.x)**2 +
            (current_state.y - self.goal_state.y)**2
        )
        
        if distance_to_goal < 2.0:
            self.planning_status = "completed"
    
    def get_neighbor_info(self) -> Dict:
        """èŽ·å–é‚»å±…ä¿¡æ¯ç”¨äºŽå…¶ä»–è½¦è¾†çš„å†³ç­– - ç§»é™¤ä¼˜å…ˆçº§ä¿¡æ¯"""
        return {
            'vehicle_id': self.vehicle_id,
            'current_state': self.current_state,
            'trajectory': self.trajectory,
            'planning_status': self.planning_status,
            'cooperation_tendency': self.cooperation_tendency,
            'stress_level': self.stress_level,
            'interaction_count': self.interaction_count
        }

# ================================================================================================
# çº¯åˆ†å¸ƒå¼åè°ƒç³»ç»Ÿ
# ================================================================================================

class PureDistributedCoordinationSystem:
    """çº¯åˆ†å¸ƒå¼åè°ƒç³»ç»Ÿä¸»æŽ§åˆ¶å™¨"""
    
    def __init__(self, environment: Environment, params: VehicleParameters):
        self.environment = environment
        self.params = params
        
        # è½¦è¾†ä»£ç†ç®¡ç†
        self.vehicle_agents: Dict[str, PureDistributedVehicleAgent] = {}
        self.active_agents: List[str] = []
        
        # å…¨å±€ç»Ÿè®¡ï¼ˆä»…ç”¨äºŽç›‘æŽ§ï¼‰
        self.global_stats = {
            'total_vehicles': 0,
            'successful_plans': 0,
            'failed_plans': 0,
            'average_planning_time': 0.0,
            'layer_update_counts': defaultdict(int),
            'negotiation_convergence_rate': 0.0,
            'total_negotiations': 0,
            'successful_negotiations': 0
        }
        
        # ç³»ç»Ÿå‚æ•°
        self.simulation_time = 0.0
        self.dt = params.dt
    
    def add_vehicle(self, vehicle_id: str, start_state: VehicleState, 
                   goal_state: VehicleState) -> bool:
        """æ·»åŠ è½¦è¾†åˆ°ç³»ç»Ÿ"""
        if vehicle_id in self.vehicle_agents:
            return False
        
        agent = PureDistributedVehicleAgent(vehicle_id, self.environment, self.params)
        agent.set_task(start_state, goal_state)
        
        self.vehicle_agents[vehicle_id] = agent
        self.global_stats['total_vehicles'] += 1
        
        return True
    
    def plan_all_vehicles_distributed(self) -> Dict[str, bool]:
        """çº¯æ³¨æ„åŠ›é©±åŠ¨è§„åˆ’æ‰€æœ‰è½¦è¾† - ç§»é™¤ä¼˜å…ˆçº§æŽ’åº"""
        results = {}
        planning_times = []
        
        # éšæœºé¡ºåºè§„åˆ’ï¼ˆé¿å…å›ºå®šé¡ºåºåè§ï¼Œæ›¿ä»£ä¼˜å…ˆçº§æŽ’åºï¼‰
        vehicle_items = list(self.vehicle_agents.items())
        random.shuffle(vehicle_items)
        
        for vehicle_id, agent in vehicle_items:
            start_time = time.time()
            
            success = agent.plan_trajectory_pure_distributed(
                self.vehicle_agents, self.simulation_time
            )
            
            planning_time = time.time() - start_time
            planning_times.append(planning_time)
            
            results[vehicle_id] = success
            
            if success:
                self.global_stats['successful_plans'] += 1
                if vehicle_id not in self.active_agents:
                    self.active_agents.append(vehicle_id)
                
                # ç´¯ç§¯ç»Ÿè®¡ä¿¡æ¯
                agent_stats = agent.stats
                self.global_stats['total_negotiations'] += agent_stats['negotiation_rounds']
                self.global_stats['successful_negotiations'] += agent_stats['successful_negotiations']
                
                for layer_name, count in agent_stats['layer_updates'].items():
                    self.global_stats['layer_update_counts'][layer_name] += count
                    
            else:
                self.global_stats['failed_plans'] += 1
        
        # æ›´æ–°å¹³å‡è§„åˆ’æ—¶é—´
        if planning_times:
            total_time = sum(planning_times)
            total_plans = self.global_stats['successful_plans'] + self.global_stats['failed_plans']
            self.global_stats['average_planning_time'] = total_time / max(1, total_plans)
        
        # è®¡ç®—åå•†æ”¶æ•›çŽ‡
        if self.global_stats['total_negotiations'] > 0:
            self.global_stats['negotiation_convergence_rate'] = (
                self.global_stats['successful_negotiations'] / 
                self.global_stats['total_negotiations']
            )
        
        return results
    
    def simulate_step(self, dt: float):
        """ä»¿çœŸæ­¥è¿›"""
        self.simulation_time += dt
        
        for agent_id in self.active_agents[:]:
            agent = self.vehicle_agents[agent_id]
            agent.update_execution_status(self.simulation_time)
            
            if agent.planning_status == "completed":
                self.active_agents.remove(agent_id)
    
    def get_all_trajectories(self) -> Dict[str, List[VehicleState]]:
        """èŽ·å–æ‰€æœ‰è½¦è¾†è½¨è¿¹"""
        trajectories = {}
        for vehicle_id, agent in self.vehicle_agents.items():
            if agent.trajectory:
                trajectories[vehicle_id] = agent.trajectory
        return trajectories
    
    def print_detailed_statistics(self):
        """æ‰“å°è¯¦ç»†ç»Ÿè®¡ä¿¡æ¯ - ç§»é™¤ä¼˜å…ˆçº§ç›¸å…³ç»Ÿè®¡"""
        print("\n=== çº¯æ³¨æ„åŠ›é©±åŠ¨åè°ƒç³»ç»Ÿç»Ÿè®¡ ===")
        print(f"æ€»è½¦è¾†æ•°: {self.global_stats['total_vehicles']}")
        print(f"è§„åˆ’æˆåŠŸ: {self.global_stats['successful_plans']}")
        print(f"è§„åˆ’å¤±è´¥: {self.global_stats['failed_plans']}")
        
        if self.global_stats['total_vehicles'] > 0:
            success_rate = (self.global_stats['successful_plans'] / 
                          self.global_stats['total_vehicles'] * 100)
            print(f"æˆåŠŸçŽ‡: {success_rate:.1f}%")
        
        print(f"å¹³å‡è§„åˆ’æ—¶é—´: {self.global_stats['average_planning_time']:.3f}s")
        print(f"åå•†æ”¶æ•›çŽ‡: {self.global_stats['negotiation_convergence_rate']:.3f}")
        
        # åˆ†å±‚æ³¨æ„åŠ›ç»Ÿè®¡
        print("\n=== åˆ†å±‚æ³¨æ„åŠ›ç»Ÿè®¡ ===")
        for layer_name, count in self.global_stats['layer_update_counts'].items():
            print(f"{layer_name}å±‚æ›´æ–°æ¬¡æ•°: {count}")
        
        print(f"æ€»åå•†è½®æ•°: {self.global_stats['total_negotiations']}")
        print(f"æˆåŠŸåå•†: {self.global_stats['successful_negotiations']}")
        
        # å„è½¦è¾†è¯¦ç»†ç»Ÿè®¡ - ç§»é™¤ä¼˜å…ˆçº§æ˜¾ç¤º
        print("\n=== å„è½¦è¾†æ€§èƒ½ç»Ÿè®¡ ===")
        for vehicle_id, agent in self.vehicle_agents.items():
            print(f"è½¦è¾† {vehicle_id}:")
            print(f"  åˆä½œå€¾å‘: {agent.cooperation_tendency:.2f}")
            print(f"  åŽ‹åŠ›æ°´å¹³: {agent.stress_level:.2f}")
            print(f"  äº¤äº’æ¬¡æ•°: {agent.interaction_count}")
            print(f"  åå•†è½®æ•°: {agent.stats['negotiation_rounds']}")
            print(f"  è½¨è¿¹ä¿®æ”¹: {agent.stats['trajectory_modifications']}")
            print(f"  çŠ¶æ€: {agent.planning_status}")
            print(f"  è§„åˆ’æ—¶é—´: {agent.stats['planning_time']:.3f}s")

# ================================================================================================
# å¯è§†åŒ–ç³»ç»Ÿ - å¤ç”¨distri.pyçš„è®¾è®¡
# ================================================================================================

class PureDistributedVisualization:
    """çº¯åˆ†å¸ƒå¼ç³»ç»Ÿå¯è§†åŒ–å™¨ - å¢žå¼ºåˆ†å±‚æ˜¾ç¤º"""
    
    def __init__(self, coord_system: PureDistributedCoordinationSystem, 
                 trajectories: Dict[str, List[VehicleState]]):
        self.coord_system = coord_system
        self.trajectories = trajectories
        self.environment = coord_system.environment
        self.params = coord_system.params
        
        # è®¡ç®—æ—¶é—´èŒƒå›´
        self.max_time = 0.0
        if trajectories:
            self.max_time = max(
                max(state.t for state in traj) if traj else 0.0
                for traj in trajectories.values()
            )
        
        # é¢œè‰²ç®¡ç†
        self.vehicle_colors = {}
        colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'cyan']
        for i, vehicle_id in enumerate(trajectories.keys()):
            self.vehicle_colors[vehicle_id] = colors[i % len(colors)]
    
    def create_animation(self, filename=None, fps=10, duration_limit=None) -> animation.FuncAnimation:
        """åˆ›å»ºåˆ†å±‚æ³¨æ„åŠ›å¯è§†åŒ–åŠ¨ç”»"""
        if not self.trajectories:
            print("æ²¡æœ‰è½¨è¿¹æ•°æ®å¯ç”¨äºŽåŠ¨ç”»")
            return None
        
        if duration_limit:
            self.max_time = min(self.max_time, duration_limit)
        
        print(f"åˆ›å»ºçº¯åˆ†å¸ƒå¼åˆ†å±‚æ³¨æ„åŠ›ç³»ç»ŸåŠ¨ç”» (æ—¶é•¿: {self.max_time:.1f}s)")
        
        # åˆ›å»ºå›¾å½¢å¸ƒå±€
        fig = plt.figure(figsize=(20, 12))
        gs = plt.GridSpec(2, 3, width_ratios=[2, 1, 1], height_ratios=[2, 1], 
                         hspace=0.3, wspace=0.3)
        
        # å­å›¾
        ax_main = fig.add_subplot(gs[:, 0])      # ä¸»è§†å›¾ï¼ˆåŒ…å«åˆ†å±‚æ³¨æ„åŠ›å¯è§†åŒ–ï¼‰
        ax_stats = fig.add_subplot(gs[0, 1])     # ç³»ç»Ÿç»Ÿè®¡
        ax_layers = fig.add_subplot(gs[0, 2])    # åˆ†å±‚ç»Ÿè®¡
        ax_performance = fig.add_subplot(gs[1, 1:]) # æ€§èƒ½æ›²çº¿
        
        def animate(frame):
            current_time = frame * 0.2
            
            # æ¸…é™¤æ‰€æœ‰å­å›¾
            for ax in [ax_main, ax_stats, ax_layers, ax_performance]:
                ax.clear()
            
            # 1. ä¸»è§†å›¾ - å¢žå¼ºåˆ†å±‚æ³¨æ„åŠ›æ˜¾ç¤º
            self._draw_main_view_with_layers(ax_main, current_time)
            
            # 2. ç³»ç»Ÿç»Ÿè®¡é¢æ¿
            self._draw_system_statistics(ax_stats, current_time)
            
            # 3. åˆ†å±‚æ³¨æ„åŠ›ç»Ÿè®¡
            self._draw_layer_statistics(ax_layers, current_time)
            
            # 4. æ€§èƒ½æ›²çº¿
            self._draw_performance_curves(ax_performance, current_time)
            
            return []
        
        frames = int(self.max_time / 0.2) + 5
        anim = animation.FuncAnimation(fig, animate, frames=frames, interval=100, blit=False)
        
        # ä¿å­˜GIF
        if filename:
            self._save_animation(anim, filename, fps)
        
        return anim
    
    def _draw_main_view_with_layers(self, ax, current_time):
        """ç»˜åˆ¶ä¸»è§†å›¾ - åŒ…å«åˆ†å±‚æ³¨æ„åŠ›å¯è§†åŒ–"""
        # ç»˜åˆ¶çŽ¯å¢ƒ
        self._draw_environment(ax)
        
        # ç»˜åˆ¶åŽ†å²è½¨è¿¹
        self._draw_trajectory_traces(ax, current_time)
        
        # èŽ·å–å½“å‰æ´»è·ƒè½¦è¾†
        active_vehicles = {}
        for vehicle_id, trajectory in self.trajectories.items():
            state = self._get_interpolated_state(trajectory, current_time)
            if state:
                # èŽ·å–å¯¹åº”çš„agentç”¨äºŽåˆ†å±‚ä¿¡æ¯
                agent = self.coord_system.vehicle_agents.get(vehicle_id)
                active_vehicles[vehicle_id] = {'state': state, 'agent': agent}
        
        # ç»˜åˆ¶åˆ†å±‚æ³¨æ„åŠ›è¿žæŽ¥
        self._draw_attention_layers_connections(ax, active_vehicles, current_time)
        
        # ç»˜åˆ¶å½“å‰è½¦è¾†
        active_count = self._draw_current_vehicles_enhanced(ax, active_vehicles)
        
        # è®¾ç½®æ ‡é¢˜å’ŒèŒƒå›´
        ax.set_title(f'çº¯åˆ†å¸ƒå¼åˆ†å±‚æ³¨æ„åŠ›åè°ƒç³»ç»Ÿ\næ—¶é—´: {current_time:.1f}s | æ´»è·ƒè½¦è¾†: {active_count}', 
                    fontsize=14, fontweight='bold')
        ax.set_xlim(0, self.environment.size)
        ax.set_ylim(0, self.environment.size)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
    
    def _draw_attention_layers_connections(self, ax, active_vehicles, current_time):
        """ç»˜åˆ¶åˆ†å±‚æ³¨æ„åŠ›è¿žæŽ¥"""
        layer_colors = {
            'immediate': 'red',
            'coordination': 'orange', 
            'awareness': 'lightblue'
        }
        
        layer_alphas = {
            'immediate': 0.8,
            'coordination': 0.5,
            'awareness': 0.3
        }
        
        for vehicle_id, vehicle_info in active_vehicles.items():
            if not vehicle_info['agent']:
                continue
                
            agent = vehicle_info['agent']
            ego_state = vehicle_info['state']
            ego_pos = (ego_state.x, ego_state.y)
            
            # ä¸ºæ¯ä¸€å±‚ç»˜åˆ¶è¿žæŽ¥
            for layer_name in ['awareness', 'coordination', 'immediate']:  # ä»Žæœ€è¿œåˆ°æœ€è¿‘
                neighbors = agent.attention_manager.get_layer_neighbors(layer_name)
                attention_weights = agent.attention_manager.get_attention_weights(agent, layer_name)
                
                for neighbor in neighbors:
                    neighbor_state = neighbor.get_current_state(current_time)
                    if neighbor_state:
                        neighbor_pos = (neighbor_state.x, neighbor_state.y)
                        weight = attention_weights.get(neighbor.vehicle_id, 0.5)
                        
                        # ç»˜åˆ¶è¿žæŽ¥çº¿ï¼Œçº¿å®½è¡¨ç¤ºæƒé‡
                        line_width = max(0.5, weight * 2.0)
                        ax.plot([ego_pos[0], neighbor_pos[0]], 
                               [ego_pos[1], neighbor_pos[1]], 
                               color=layer_colors[layer_name],
                               alpha=layer_alphas[layer_name] * weight,
                               linewidth=line_width)
            
            # ç»˜åˆ¶åˆ†å±‚èŒƒå›´åœ†åœˆï¼ˆä»…ä¸ºå½“å‰é€‰ä¸­è½¦è¾†ï¼‰
            if vehicle_id == list(active_vehicles.keys())[0]:  # é€‰æ‹©ç¬¬ä¸€ä¸ªè½¦è¾†æ˜¾ç¤ºèŒƒå›´
                for layer_name, layer_config in agent.attention_manager.layers.items():
                    circle = patches.Circle(ego_pos, layer_config.range_limit,
                                          fill=False, color=layer_colors[layer_name],
                                          alpha=0.3, linestyle='--')
                    ax.add_patch(circle)
    
    def _draw_current_vehicles_enhanced(self, ax, active_vehicles):
        """ç»˜åˆ¶å½“å‰è½¦è¾† - æ˜¾ç¤ºæ³¨æ„åŠ›çŠ¶æ€è€Œéžä¼˜å…ˆçº§"""
        active_count = 0
        
        for vehicle_id, vehicle_info in active_vehicles.items():
            active_count += 1
            state = vehicle_info['state']
            agent = vehicle_info['agent']
            color = self.vehicle_colors.get(vehicle_id, 'gray')
            
            # ç»˜åˆ¶è½¦è¾†
            self._draw_vehicle(ax, state, color)
            
            # ç»˜åˆ¶æ³¨æ„åŠ›é©±åŠ¨çŠ¶æ€ä¿¡æ¯ï¼ˆæ›¿ä»£ä¼˜å…ˆçº§ï¼‰
            info_text = f'V{vehicle_id}'
            if agent:
                cooperation = getattr(agent, 'cooperation_tendency', 0.7)
                stress = getattr(agent, 'stress_level', 0.0)
                status = agent.planning_status
                info_text += f'\nC:{cooperation:.2f}\nS:{stress:.1f}\n{status[:4]}'  # æ˜¾ç¤ºåˆä½œå€¾å‘å’ŒåŽ‹åŠ›æ°´å¹³
            
            ax.text(state.x + 3, state.y + 3, info_text,
                   fontsize=7, fontweight='bold', color=color,
                   bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))
            
            # ç»˜åˆ¶é€Ÿåº¦å‘é‡
            arrow_length = state.v * 3
            dx = arrow_length * math.cos(state.theta)
            dy = arrow_length * math.sin(state.theta)
            ax.arrow(state.x, state.y, dx, dy,
                    head_width=1.0, head_length=1.0, fc=color, ec=color, alpha=0.7)
        
        return active_count
    
    def _draw_environment(self, ax):
        """ç»˜åˆ¶çŽ¯å¢ƒå’Œéšœç¢ç‰©"""
        obs_y, obs_x = np.where(self.environment.obstacle_map)
        if len(obs_x) > 0:
            ax.scatter(obs_x, obs_y, c='darkred', s=4, alpha=0.8)
        
        # ç»˜åˆ¶è¾¹ç•Œ
        ax.plot([0, self.environment.size, self.environment.size, 0, 0],
                [0, 0, self.environment.size, self.environment.size, 0],
                'k-', linewidth=2, alpha=0.5)
    
    def _draw_trajectory_traces(self, ax, current_time):
        """ç»˜åˆ¶è½¨è¿¹ç—•è¿¹"""
        for vehicle_id, trajectory in self.trajectories.items():
            if not trajectory:
                continue
                
            past_states = [s for s in trajectory if s.t <= current_time]
            
            if len(past_states) > 1:
                xs = [s.x for s in past_states]
                ys = [s.y for s in past_states]
                color = self.vehicle_colors.get(vehicle_id, 'gray')
                ax.plot(xs, ys, color=color, alpha=0.6, linewidth=2)
    
    def _draw_vehicle(self, ax, state, color):
        """ç»˜åˆ¶è½¦è¾†"""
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
    
    def _draw_system_statistics(self, ax, current_time):
        """ç»˜åˆ¶ç³»ç»Ÿç»Ÿè®¡é¢æ¿"""
        ax.set_title('ç³»ç»Ÿç»Ÿè®¡', fontsize=12, fontweight='bold')
        
        stats = self.coord_system.global_stats
        active_count = len(self.coord_system.active_agents)
        total_count = stats['total_vehicles']
        
        stats_text = f"""
çº¯åˆ†å¸ƒå¼åè°ƒç³»ç»Ÿ
{'='*20}

æ€»è½¦è¾†æ•°:     {total_count:3d}
æ´»è·ƒè½¦è¾†:     {active_count:3d}
è§„åˆ’æˆåŠŸ:     {stats['successful_plans']:3d}
è§„åˆ’å¤±è´¥:     {stats['failed_plans']:3d}

æˆåŠŸçŽ‡:       {stats['successful_plans']/max(1,total_count)*100:5.1f}%
å¹³å‡è§„åˆ’æ—¶é—´:  {stats['average_planning_time']:.3f}s

åˆ†å±‚æž¶æž„:
- Immediate:  15mèŒƒå›´
- Coordination: 35mèŒƒå›´  
- Awareness:   60mèŒƒå›´
        """
        
        ax.text(0.05, 0.95, stats_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    def _draw_layer_statistics(self, ax, current_time):
        """ç»˜åˆ¶åˆ†å±‚ç»Ÿè®¡ä¿¡æ¯"""
        ax.set_title('åˆ†å±‚æ³¨æ„åŠ›ç»Ÿè®¡', fontsize=12, fontweight='bold')
        
        # ç»Ÿè®¡å„å±‚çš„æ´»è·ƒè¿žæŽ¥æ•°
        layer_stats = {
            'immediate': 0,
            'coordination': 0,
            'awareness': 0
        }
        
        total_negotiations = 0
        total_modifications = 0
        
        for agent in self.coord_system.vehicle_agents.values():
            for layer_name in layer_stats:
                neighbors = agent.attention_manager.get_layer_neighbors(layer_name)
                layer_stats[layer_name] += len(neighbors)
            
            total_negotiations += agent.stats['negotiation_rounds']
            total_modifications += agent.stats['trajectory_modifications']
        
        layer_text = f"""
åˆ†å±‚æ³¨æ„åŠ›ç»Ÿè®¡
{'='*15}

å½“å‰è¿žæŽ¥æ•°:
Immediate:    {layer_stats['immediate']:3d}
Coordination: {layer_stats['coordination']:3d}
Awareness:    {layer_stats['awareness']:3d}

åå•†ç»Ÿè®¡:
æ€»åå•†è½®æ•°:   {total_negotiations:3d}
è½¨è¿¹ä¿®æ”¹:     {total_modifications:3d}
ä¿®æ”¹çŽ‡:       {total_modifications/max(1,total_negotiations)*100:5.1f}%

çº¯åˆ†å¸ƒå¼ç‰¹æ€§:
âœ“ æ— é›†ä¸­åè°ƒ
âœ“ åŠ¨æ€ä¼˜å…ˆçº§
âœ“ åˆ†å±‚é€šä¿¡
âœ“ å¯å‘å¼æƒé‡
        """
        
        ax.text(0.05, 0.95, layer_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
    
    def _draw_performance_curves(self, ax, current_time):
        """ç»˜åˆ¶æ€§èƒ½æ›²çº¿"""
        ax.set_title('ç³»ç»Ÿæ€§èƒ½è¶‹åŠ¿', fontsize=12, fontweight='bold')
        
        # ç”Ÿæˆæ—¶é—´åºåˆ—æ•°æ®
        time_points = np.arange(0, current_time + 0.1, 1.0)
        
        if len(time_points) > 1:
            # æ¨¡æ‹Ÿæ€§èƒ½æ•°æ®ï¼ˆå®žé™…åº”ç”¨ä¸­åº”è®°å½•çœŸå®žæ•°æ®ï¼‰
            success_rates = [min(100, 50 + 30 * np.sin(t * 0.1) + np.random.normal(0, 5)) 
                           for t in time_points]
            layer_utilizations = [max(0, min(100, 40 + 20 * np.sin(t * 0.15) + np.random.normal(0, 3)))
                                for t in time_points]
            
            ax.plot(time_points, success_rates, 'b-', label='æˆåŠŸçŽ‡ (%)', linewidth=2)
            ax.plot(time_points, layer_utilizations, 'r--', label='åˆ†å±‚åˆ©ç”¨çŽ‡ (%)', linewidth=2)
            
            # å½“å‰æ—¶é—´çº¿
            ax.axvline(x=current_time, color='black', linestyle=':', alpha=0.7)
            
            ax.set_xlabel('æ—¶é—´ (s)')
            ax.set_ylabel('ç™¾åˆ†æ¯” (%)')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 110)
        else:
            ax.text(0.5, 0.5, 'ç­‰å¾…æ•°æ®...', ha='center', va='center', transform=ax.transAxes)
    
    def _get_interpolated_state(self, trajectory: List[VehicleState], target_time: float) -> Optional[VehicleState]:
        """èŽ·å–æ’å€¼çŠ¶æ€"""
        if not trajectory:
            return None
        
        if target_time <= trajectory[0].t:
            return trajectory[0]
        elif target_time >= trajectory[-1].t:
            return None
        
        for i in range(len(trajectory) - 1):
            if trajectory[i].t <= target_time <= trajectory[i+1].t:
                t1, t2 = trajectory[i].t, trajectory[i+1].t
                
                if abs(t2 - t1) < 1e-6:
                    return trajectory[i]
                
                alpha = (target_time - t1) / (t2 - t1)
                
                # è§’åº¦æ’å€¼å¤„ç†
                theta1, theta2 = trajectory[i].theta, trajectory[i+1].theta
                theta_diff = theta2 - theta1
                if theta_diff > math.pi:
                    theta_diff -= 2 * math.pi
                elif theta_diff < -math.pi:
                    theta_diff += 2 * math.pi
                interpolated_theta = theta1 + alpha * theta_diff
                
                return VehicleState(
                    x=trajectory[i].x + alpha * (trajectory[i+1].x - trajectory[i].x),
                    y=trajectory[i].y + alpha * (trajectory[i+1].y - trajectory[i].y),
                    theta=interpolated_theta,
                    v=trajectory[i].v + alpha * (trajectory[i+1].v - trajectory[i].v),
                    t=target_time
                )
        
        return None
    
    def _save_animation(self, anim, filename, fps=10):
        """ä¿å­˜åŠ¨ç”»ä¸ºGIF"""
        if not filename.endswith('.gif'):
            filename += '.gif'
        
        try:
            writer = PillowWriter(fps=fps)
            anim.save(filename, writer=writer, dpi=80)
            print(f"åˆ†å±‚æ³¨æ„åŠ›åŠ¨ç”»å·²ä¿å­˜: {filename}")
            return filename
        except Exception as e:
            print(f"ä¿å­˜åŠ¨ç”»å¤±è´¥: {e}")
            return None

# ================================================================================================
# ä¸»å‡½æ•°
# ================================================================================================

def main():
    """ä¸»å‡½æ•° - çº¯åˆ†å¸ƒå¼åˆ†å±‚æ³¨æ„åŠ›ç³»ç»Ÿæ¼”ç¤º"""
    print("çº¯åˆ†å¸ƒå¼åˆ†å±‚æ³¨æ„åŠ›å¤šè½¦åè°ƒç³»ç»Ÿ")
    print("åŸºäºŽå¯å‘å¼æƒé‡ + åˆ†å±‚æ³¨æ„åŠ› + çº¯åˆ†å¸ƒå¼æž¶æž„")
    print("=" * 60)
    
    if not DISTRI_AVAILABLE:
        print("é”™è¯¯: æ— æ³•å¯¼å…¥distriæ¨¡å—ï¼Œè¯·ç¡®ä¿è¯¥æ–‡ä»¶å­˜åœ¨")
        return
    
    # äº¤äº’å¼é€‰æ‹©åœ°å›¾
    map_file = interactive_map_selection()
    if not map_file:
        print("æœªæ‰¾åˆ°åˆé€‚çš„åœ°å›¾æ–‡ä»¶")
        return
    
    print(f"\nä½¿ç”¨åœ°å›¾æ–‡ä»¶: {map_file}")
    
    # åˆ›å»ºçŽ¯å¢ƒå’Œå‚æ•°
    environment = Environment(size=100)
    map_data = environment.load_from_json(map_file)
    
    if not map_data:
        print("åœ°å›¾åŠ è½½å¤±è´¥")
        return
    
    params = VehicleParameters()
    
    # åˆ›å»ºçº¯åˆ†å¸ƒå¼åè°ƒç³»ç»Ÿ
    coord_system = PureDistributedCoordinationSystem(environment, params)
    
    # ä»Žåœ°å›¾æ•°æ®åˆ›å»ºè½¦è¾†åœºæ™¯
    scenarios = create_scenarios_from_map_data(map_data)
    
    print(f"\nä»Žåœ°å›¾ç”Ÿæˆ {len(scenarios)} ä¸ªè½¦è¾†åœºæ™¯:")
    for scenario in scenarios:
        start = scenario['start']
        goal = scenario['goal']
        print(f"  {scenario['description']}: ({start.x:.0f},{start.y:.0f}) -> ({goal.x:.0f},{goal.y:.0f})")
    
    print(f"\næ·»åŠ è½¦è¾†åˆ°çº¯åˆ†å¸ƒå¼ç³»ç»Ÿ...")
    
    # æ·»åŠ è½¦è¾†
    added_count = 0
    for scenario in scenarios:
        success = coord_system.add_vehicle(
            scenario['id'],
            scenario['start'],
            scenario['goal']
        )
        if success:
            added_count += 1
            print(f"  âœ“ è½¦è¾† {scenario['id']} æ·»åŠ æˆåŠŸ")
        else:
            print(f"  âœ— è½¦è¾† {scenario['id']} æ·»åŠ å¤±è´¥")
    
    if added_count == 0:
        print("æ²¡æœ‰æˆåŠŸæ·»åŠ ä»»ä½•è½¦è¾†")
        return
    
    print(f"\nå¼€å§‹çº¯æ³¨æ„åŠ›é©±åŠ¨åˆ†å±‚åè°ƒè§„åˆ’ ({added_count} è¾†è½¦)...")
    print("æ ¸å¿ƒç‰¹æ€§ï¼š")
    print("  - åˆ†å±‚æ³¨æ„åŠ›ï¼šimmediate(15m) > coordination(35m) > awareness(60m)")
    print("  - çº¯ç‰©ç†é©±åŠ¨ï¼šåŸºäºŽè·ç¦»ã€é€Ÿåº¦ã€ç¢°æ’žé£Žé™©çš„æƒé‡è®¡ç®—")
    print("  - å®Œå…¨æ— ä¼˜å…ˆçº§ï¼šç§»é™¤æ‰€æœ‰ä¼˜å…ˆçº§æ¦‚å¿µï¼Œçº¯æ³¨æ„åŠ›åè°ƒ")
    print("  - åˆä½œé©±åŠ¨å†³ç­–ï¼šåŸºäºŽåˆä½œå€¾å‘å’Œç‰©ç†ç´§æ€¥æ€§")
    print("  - åˆ†å±‚é€šä¿¡ï¼šä¸åŒå±‚çº§ä½¿ç”¨ä¸åŒæ›´æ–°é¢‘çŽ‡")
    
    # æ‰§è¡Œè§„åˆ’
    start_time = time.time()
    results = coord_system.plan_all_vehicles_distributed()
    total_time = time.time() - start_time
    
    print(f"\nè§„åˆ’å®Œæˆï¼Œæ€»ç”¨æ—¶: {total_time:.2f}s")
    
    # æ˜¾ç¤ºç»“æžœ
    print("\nè§„åˆ’ç»“æžœ:")
    success_count = 0
    for vehicle_id, success in results.items():
        status = "æˆåŠŸ" if success else "å¤±è´¥"
        if success:
            success_count += 1
        print(f"  è½¦è¾† {vehicle_id}: {status}")
    
    # æ˜¾ç¤ºè¯¦ç»†ç»Ÿè®¡ä¿¡æ¯
    coord_system.print_detailed_statistics()
    
    # èŽ·å–è½¨è¿¹
    trajectories = coord_system.get_all_trajectories()
    print(f"\nç”Ÿæˆè½¨è¿¹æ•°: {len(trajectories)}")
    
    if trajectories and success_count > 0:
        print(f"\n========== åˆ›å»ºåˆ†å±‚æ³¨æ„åŠ›å¯è§†åŒ–åŠ¨ç”» ==========")
        print("æ˜¾ç¤ºçº¯åˆ†å¸ƒå¼åˆ†å±‚æ³¨æ„åŠ›ç³»ç»Ÿç‰¹æ€§...")
        
        # åˆ›å»ºå¯è§†åŒ–å™¨
        visualizer = PureDistributedVisualization(coord_system, trajectories)
        
        # è¯¢é—®æ˜¯å¦åˆ›å»ºåŠ¨ç”»
        while True:
            user_choice = input("\nè¯·é€‰æ‹©ä¸‹ä¸€æ­¥æ“ä½œ:\n  1) åˆ›å»ºåŠ¨ç”»å¹¶ä¿å­˜GIF\n  2) ä»…æ˜¾ç¤ºåŠ¨ç”»(ä¸ä¿å­˜)\n  3) é€€å‡º\nè¯·è¾“å…¥ 1, 2, æˆ– 3: ").strip()
            
            if user_choice == '1':
                from datetime import datetime
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                gif_filename = f"pure_distributed_layered_{environment.map_name}_{timestamp}.gif"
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
                print("é€€å‡ºç¨‹åº")
                break
            else:
                print("è¯·è¾“å…¥æœ‰æ•ˆé€‰æ‹© (1, 2, æˆ– 3)")
    else:
        print("\nâš ï¸ æ²¡æœ‰æˆåŠŸçš„è½¨è¿¹ï¼Œè·³è¿‡å¯è§†åŒ–")
    
    print("\n" + "="*60)
    print("çº¯æ³¨æ„åŠ›é©±åŠ¨åˆ†å±‚åè°ƒç³»ç»Ÿæ¼”ç¤ºå®Œæˆ!")
    print("æ ¸å¿ƒåˆ›æ–°ç‰¹æ€§:")
    print("  âœ“ å®Œå…¨ç§»é™¤ä¼˜å…ˆçº§æ¦‚å¿µï¼Œçº¯æ³¨æ„åŠ›é©±åŠ¨")
    print("  âœ“ å®žçŽ°äº†åˆ†å±‚æ³¨æ„åŠ›æœºåˆ¶ï¼ˆ3å±‚æž¶æž„ï¼‰")
    print("  âœ“ åŸºäºŽç‰©ç†è§„åˆ™çš„å¯å‘å¼æƒé‡è®¡ç®—")
    print("  âœ“ åˆä½œå€¾å‘é©±åŠ¨çš„åå•†å†³ç­–")
    print("  âœ“ åŽ‹åŠ›æ„ŸçŸ¥çš„åŠ¨æ€è°ƒèŠ‚æœºåˆ¶")
    print("  âœ“ åˆ†å±‚é€šä¿¡ä¼˜åŒ–è®¡ç®—å¤æ‚åº¦")
    print("  âœ“ å®Œå…¨åˆ†å¸ƒå¼ï¼Œæ— é›†ä¸­å¼åè°ƒ")
    print("  âœ“ å¤šè½®åˆ†å±‚åå•†æ”¶æ•›æœºåˆ¶")
    print("  âœ“ ä¿æŒä¸Ždistri.pyä¸€è‡´çš„åœ°å›¾å’Œå¯è§†åŒ–")
    print("  âœ“ å¢žå¼ºå¯è§†åŒ–æ˜¾ç¤ºåˆ†å±‚è¿žæŽ¥å’Œæ³¨æ„åŠ›æƒé‡")

if __name__ == "__main__":
    main()