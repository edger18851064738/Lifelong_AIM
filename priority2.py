#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
优先级分配（吞吐量友好版）
==========================
- 多因子打分（距离/复杂度/紧急度/冲突密度/安全/交通流）
- 吞吐量导向的“两阶段定序”：
  1) 基于 start→goal 直线构造冲突图，做一次贪心 MIS（最大独立集近似）
     ——把低相互冲突、可并行的一批车放在最前
  2) 在各批内部按多因子权重分数降序
- 与 `lifelong_order` 的最小接入方式：
  from priority import IntelligentPriorityAssigner, PriorityFactor
  scenarios = [...]  # [{'id': int, 'start': VehicleState/tuple/dict, 'goal': ... , 'priority': float(optional)}]
  assigner = IntelligentPriorityAssigner(environment=env)  # env 可为 None
  scenarios_sorted = assigner.assign_intelligent_priorities(scenarios, prefer_mis_batch=True)

返回的每个场景会被就地填充：
  - s['score']:   连续分数（越大越优）
  - s['priority']:1~10 的等级（整型）
  - s['reason']:  可读性说明
  - s['mis_first_batch']: 是否在首批 MIS 中（True/False）

注意：
- 本文件**不强依赖**具体环境类；仅用到 env 的宽高/分辨率（若可用）来自适应阈值；
- `start/goal` 可为：
    * 具备属性 .x/.y/.theta 的对象（如 order.VehicleState）
    * (x, y) 元组
    * {'x': float, 'y': float, 'theta': float(optional)} 字典
"""

from __future__ import annotations
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

# ----------------------------
# 枚举与数据结构
# ----------------------------

class PriorityFactor(str, Enum):
    DISTANCE = "distance"            # 越短越好（SPT 近似）
    COMPLEXITY = "complexity"        # 方向对齐/转向复杂度等，越低越好
    URGENCY = "urgency"              # 订单时效/等待时长，越急越好
    CONFLICT_DENSITY = "conflict"    # 与他车潜在冲突密度，越低越好
    SAFETY_CRITICALITY = "safety"    # 安全关键性（默认中性，保留接口）
    TRAFFIC_FLOW = "traffic_flow"    # 起终点门户拥挤度，越低越好

@dataclass
class PriorityProfile:
    vehicle_id: int
    base_priority: float
    # 各因子 ∈ [0,1]，越大越优
    distance_factor: float
    complexity_factor: float
    urgency_factor: float
    conflict_factor: float
    safety_factor: float
    traffic_factor: float
    score: float
    reason: str = ""


# ----------------------------
# 工具函数（几何与容错取值）
# ----------------------------

def _get_xy(obj: Any) -> Tuple[float, float]:
    """兼容 VehicleState / (x,y) / {'x':..,'y':..}"""
    if obj is None:
        return (0.0, 0.0)
    # 对象属性
    if hasattr(obj, "x") and hasattr(obj, "y"):
        return (float(getattr(obj, "x")), float(getattr(obj, "y")))
    # 元组
    if isinstance(obj, (tuple, list)) and len(obj) >= 2:
        return (float(obj[0]), float(obj[1]))
    # 字典
    if isinstance(obj, dict) and "x" in obj and "y" in obj:
        return (float(obj["x"]), float(obj["y"]))
    raise ValueError(f"Unsupported start/goal type: {type(obj)}")

def _get_theta(obj: Any) -> float:
    """容错角度（可无），返回 [-pi,pi]"""
    theta = 0.0
    if obj is None:
        return 0.0
    if hasattr(obj, "theta"):
        theta = float(getattr(obj, "theta"))
    elif isinstance(obj, dict) and "theta" in obj:
        theta = float(obj["theta"])
    return _normalize_angle(theta)

def _normalize_angle(a: float) -> float:
    a = (a + math.pi) % (2 * math.pi) - math.pi
    return a

def _euclidean(a: Tuple[float,float], b: Tuple[float,float]) -> float:
    return math.hypot(a[0]-b[0], a[1]-b[1])

def _bearing(a: Tuple[float,float], b: Tuple[float,float]) -> float:
    return math.atan2(b[1]-a[1], b[0]-a[0])

def _seg_intersect(a1, a2, b1, b2) -> bool:
    """线段相交（含端点/共线重叠的宽松判定）"""
    def cross(o, p, q):
        return (p[0]-o[0])*(q[1]-o[1]) - (p[1]-o[1])*(q[0]-o[0])
    def on_segment(a,b,p):
        return min(a[0],b[0]) - 1e-9 <= p[0] <= max(a[0],b[0]) + 1e-9 and \
               min(a[1],b[1]) - 1e-9 <= p[1] <= max(a[1],b[1]) + 1e-9
    d1 = cross(a1, a2, b1); d2 = cross(a1, a2, b2)
    d3 = cross(b1, b2, a1); d4 = cross(b1, b2, a2)
    if (d1 == 0 and on_segment(a1,a2,b1)) or (d2 == 0 and on_segment(a1,a2,b2)) or \
       (d3 == 0 and on_segment(b1,b2,a1)) or (d4 == 0 and on_segment(b1,b2,a2)):
        return True
    return (d1 > 0) != (d2 > 0) and (d3 > 0) != (d4 > 0)

def _seg_min_distance(a1, a2, b1, b2) -> float:
    """两线段最小距离（参数化最近点）"""
    def dot(u,v): return u[0]*v[0] + u[1]*v[1]
    def sub(u,v): return (u[0]-v[0], u[1]-v[1])
    def clamp(x): return max(0.0, min(1.0, x))
    u = sub(a2, a1); v = sub(b2, b1); w = sub(a1, b1)
    uu, vv, uv = dot(u,u), dot(v,v), dot(u,v)
    if uu <= 1e-12 and vv <= 1e-12:
        return _euclidean(a1, b1)
    if uu <= 1e-12:
        t = clamp(dot(sub(a1,b1), v) / (vv + 1e-12))
        pb = (b1[0] + t*v[0], b1[1] + t*v[1])
        return _euclidean(a1, pb)
    if vv <= 1e-12:
        s = clamp(dot(w, u) / (uu + 1e-12))
        pa = (a1[0] + s*u[0], a1[1] + s*u[1])
        return _euclidean(pa, b1)
    D = uu*vv - uv*uv
    s = 0.0 if D < 1e-12 else clamp((uv*dot(w,v) - vv*dot(w,u)) / (D + 1e-12))
    t = 0.0 if D < 1e-12 else clamp((uu*dot(w,v) - uv*dot(w,u)) / (D + 1e-12))
    pa = (a1[0] + s*u[0], a1[1] + s*u[1])
    pb = (b1[0] + t*v[0], b1[1] + t*v[1])
    return _euclidean(pa, pb)


# ----------------------------
# 核心类
# ----------------------------

class IntelligentPriorityAssigner:
    """
    智能优先级分配器（吞吐量友好）
    - 通过 MIS 先挑可并行首批，再按多因子分数排序
    - 允许无 env 工作；若提供 env.width/height/resolution，将用于阈值自适应
    """

    def __init__(
        self,
        environment: Optional[Any] = None,
        factor_weights: Optional[Dict[PriorityFactor, float]] = None,
        prefer_mis_batch: bool = True,
        proximity_scale: float = 0.03,   # 近距冲突阈值 ~ 地图对角线的 3%
        min_proximity: float = 6.0,      # 阈值下限（米/格）
        max_proximity: float = 25.0      # 阈值上限
    ) -> None:
        self.env = environment
        self.prefer_mis_batch = prefer_mis_batch

        # 默认权重（总和=1）
        self.factor_weights: Dict[PriorityFactor, float] = factor_weights or {
            PriorityFactor.DISTANCE: 0.22,
            PriorityFactor.COMPLEXITY: 0.15,
            PriorityFactor.URGENCY: 0.12,
            PriorityFactor.CONFLICT_DENSITY: 0.30,   # 关键：冲突越低越优（因子越大）
            PriorityFactor.SAFETY_CRITICALITY: 0.06,
            PriorityFactor.TRAFFIC_FLOW: 0.15
        }
        s = sum(self.factor_weights.values())
        if abs(s - 1.0) > 1e-6:
            self.factor_weights = {k: v/s for k, v in self.factor_weights.items()}

        # 近距冲突阈值（自适应地图尺度）
        self.proximity_threshold = self._compute_proximity_threshold(
            proximity_scale, min_proximity, max_proximity
        )

    # ---------- 对外主函数 ----------

    def assign_intelligent_priorities(
        self,
        scenarios: List[Dict[str, Any]],
        prefer_mis_batch: Optional[bool] = None
    ) -> List[Dict[str, Any]]:
        """
        就地为 scenarios 添加优先级字段，并按“首批 MIS → 组内分数降序 → 其余降序”排序返回。
        每个场景会新增：
            - 'score': float           连续分数
            - 'priority': int          1~10
            - 'reason': str
            - 'mis_first_batch': bool  是否在首批 MIS 中
        """
        if prefer_mis_batch is None:
            prefer_mis_batch = self.prefer_mis_batch

        # 1) 预解析几何、构造冲突图（基于直线路径）
        infos = [self._build_vehicle_info(s) for s in scenarios]
        graph, degrees = self._build_conflict_graph(infos)

        # 2) 计算每辆车的多因子分数
        profiles = [self._build_profile(i, infos, degrees) for i in range(len(infos))]
        scores = [p.score for p in profiles]
        # 用秩映射到 1~10 的 priority（稳定 tie-break by id）
        ranks = _stable_argsort([-sc for sc in scores], key_ids=[inf["id"] for inf in infos])
        priorities = _map_rank_to_level(ranks, level_max=10)

        # 写回 scenarios
        for i, s in enumerate(scenarios):
            s["score"] = profiles[i].score
            s["priority"] = priorities[i]
            s["reason"] = profiles[i].reason

        # 3) 若启用 MIS，先选首批可并行车辆
        mis_first: List[int] = []
        if prefer_mis_batch:
            mis_first = self._greedy_mis(graph, degrees, infos)
        mis_set = set(mis_first)

        # 标记 MIS 首批
        for idx, s in enumerate(scenarios):
            s["mis_first_batch"] = (idx in mis_set)

        # 4) 生成最终顺序：MIS 首批（内部按 score↓）+ 其余（score↓）
        def sort_key(idx: int):
            return (
                0 if idx in mis_set else 1,             # MIS 批优先
                -scenarios[idx]["score"],               # 分数高优
                infos[idx]["id"]                        # 稳定
            )
        order = sorted(range(len(scenarios)), key=sort_key)
        return [scenarios[i] for i in order]

    # ---------- 内部：信息建模 & 因子 ----------

    def _build_vehicle_info(self, scenario: Dict[str, Any]) -> Dict[str, Any]:
        vid = int(scenario.get("id", len(str(id(scenario)))))
        start = scenario.get("start")
        goal  = scenario.get("goal")
        sx, sy = _get_xy(start)
        gx, gy = _get_xy(goal)
        theta_s = _get_theta(start)
        theta_goal_bearing = _bearing((sx, sy), (gx, gy))
        heading_misalignment = abs(_normalize_angle(theta_s - theta_goal_bearing))
        dist = _euclidean((sx, sy), (gx, gy))
        base_p = float(scenario.get("priority", 1.0))
        # 门户/路口 id（若 start/goal 有 .pid/.portal_id，可被 traffic_flow 使用）
        pid_s = getattr(start, "pid", getattr(start, "portal_id", None)) if hasattr(start, "__dict__") else None
        pid_g = getattr(goal, "pid", getattr(goal, "portal_id", None)) if hasattr(goal, "__dict__") else None
        return {
            "id": vid,
            "start": (sx, sy),
            "goal":  (gx, gy),
            "theta_s": theta_s,
            "bearing_sg": theta_goal_bearing,
            "heading_misalignment": heading_misalignment,
            "distance": dist,
            "base_priority": base_p,
            "portal_start": pid_s,
            "portal_goal": pid_g,
        }

    def _build_profile(
        self,
        idx: int,
        infos: List[Dict[str, Any]],
        degrees: List[int]
    ) -> PriorityProfile:
        me = infos[idx]
        # 距离：短更优 —— 归一化成 [0,1]（使用秩的稳健版本）
        dist_rank = _stable_argsort([inf["distance"] for inf in infos], key_ids=[inf["id"] for inf in infos])[idx]
        distance_factor = 1.0 - (dist_rank / max(1, len(infos)-1))

        # 复杂度：朝向对齐越好越优（错位越大越劣）
        # 将错位 ∈ [0,pi] 线性映射为 [1,0]
        mis = min(abs(me["heading_misalignment"]), math.pi)
        complexity_factor = 1.0 - mis / math.pi

        # 紧急度：若场景提供 'urgency'（0~1，越大越急）则使用；否则给中性值 0.5
        urgency_factor = float(infos[idx].get("urgency", 0.5))

        # 冲突密度：度数越小越优（度=在直线冲突图上的连接数）
        if len(infos) <= 1:
            conflict_factor = 1.0
        else:
            deg_max = max(degrees) if degrees else 0
            conflict_factor = 1.0 if deg_max <= 0 else 1.0 - (degrees[idx] / float(deg_max))

        # 安全关键性：留接口（如危险区/载重等），默认中性 0.5
        safety_factor = float(infos[idx].get("safety", 0.5))

        # 交通流：门户拥挤度（起点/终点排队越多越劣）
        traffic_factor = self._traffic_flow_factor(idx, infos)

        # 汇总打分
        w = self.factor_weights
        score = (
            w[PriorityFactor.DISTANCE] * distance_factor +
            w[PriorityFactor.COMPLEXITY] * complexity_factor +
            w[PriorityFactor.URGENCY] * urgency_factor +
            w[PriorityFactor.CONFLICT_DENSITY] * conflict_factor +
            w[PriorityFactor.SAFETY_CRITICALITY] * safety_factor +
            w[PriorityFactor.TRAFFIC_FLOW] * traffic_factor
        )

        reason = (
            f"[vid={me['id']}] dist={distance_factor:.2f} "
            f"cmp={complexity_factor:.2f} urg={urgency_factor:.2f} "
            f"conf={conflict_factor:.2f} safe={safety_factor:.2f} flow={traffic_factor:.2f} "
            f"=> score={score:.3f}"
        )

        return PriorityProfile(
            vehicle_id=me["id"],
            base_priority=me["base_priority"],
            distance_factor=distance_factor,
            complexity_factor=complexity_factor,
            urgency_factor=urgency_factor,
            conflict_factor=conflict_factor,
            safety_factor=safety_factor,
            traffic_factor=traffic_factor,
            score=score,
            reason=reason
        )

    def _traffic_flow_factor(self, idx: int, infos: List[Dict[str, Any]]) -> float:
        """简单地统计相同起点/终点门户的数量，越拥挤越劣"""
        me = infos[idx]
        ps, pg = me["portal_start"], me["portal_goal"]
        if ps is None and pg is None:
            # 无门户信息时，采用“距离分位数”的温和代理，避免偏置
            dist = [inf["distance"] for inf in infos]
            rank = _stable_argsort(dist, key_ids=[inf["id"] for inf in infos])[idx]
            return 0.6 + 0.4 * (1.0 - rank / max(1, len(dist)-1))
        # 统计同起/同终
        same_s = sum(1 for inf in infos if inf["portal_start"] == ps) if ps is not None else 1
        same_g = sum(1 for inf in infos if inf["portal_goal"] == pg) if pg is not None else 1
        # 数量越多越拥挤 -> 因子越低
        crowd = max(same_s, same_g)
        return 1.0 / float(1.0 + (crowd - 1))

    # ---------- 内部：冲突图与 MIS ----------

    def _compute_proximity_threshold(self, scale: float, min_v: float, max_v: float) -> float:
        """根据 env 尺度自适应近距冲突阈值"""
        W = getattr(self.env, "width", None)
        H = getattr(self.env, "height", None)
        res = getattr(self.env, "resolution", 1.0)
        if W and H:
            diag = res * math.hypot(W, H)
            th = diag * float(scale)
        else:
            th = 15.0  # 无环境时的保守默认
        return max(min_v, min(max_v, th))

    def _build_conflict_graph(self, infos: List[Dict[str, Any]]) -> Tuple[List[List[bool]], List[int]]:
        """基于 start→goal 直线路径的冲突：相交或最近距离 < 阈值"""
        n = len(infos)
        g = [[False] * n for _ in range(n)]
        for i in range(n):
            a1, a2 = infos[i]["start"], infos[i]["goal"]
            for j in range(i+1, n):
                b1, b2 = infos[j]["start"], infos[j]["goal"]
                inter = _seg_intersect(a1, a2, b1, b2)
                close = (_seg_min_distance(a1, a2, b1, b2) < self.proximity_threshold)
                if inter or close:
                    g[i][j] = g[j][i] = True
        degrees = [sum(row) for row in g]
        return g, degrees

    def _greedy_mis(
        self,
        graph: List[List[bool]],
        degrees: List[int],
        infos: List[Dict[str, Any]]
    ) -> List[int]:
        """
        贪心 MIS：优先选度小的点（tie-break: 距离短、id 小），
        选入后“禁用”其邻居，返回入选索引列表
        """
        n = len(graph)
        idxs = list(range(n))
        idxs.sort(key=lambda i: (degrees[i], infos[i]["distance"], infos[i]["id"]))
        chosen: List[int] = []
        banned = [False] * n
        for i in idxs:
            if banned[i]:
                continue
            chosen.append(i)
            # 禁用邻居
            for j in range(n):
                if graph[i][j]:
                    banned[j] = True
        return chosen


# ----------------------------
# 辅助：稳定排序与优先级映射
# ----------------------------

def _stable_argsort(values: List[float], key_ids: Optional[List[int]] = None) -> List[int]:
    """返回秩（rank）：第 i 个元素在升序中的名次（0-based），相等按 key_ids 稳定打破"""
    order = sorted(range(len(values)), key=lambda i: (values[i], key_ids[i] if key_ids else i))
    ranks = [0] * len(values)
    for r, i in enumerate(order):
        ranks[i] = r
    return ranks

def _map_rank_to_level(ranks: List[int], level_max: int = 10) -> List[int]:
    """将秩线性映射到 [1, level_max] 的整数等级（越靠前等级越高）"""
    n = len(ranks)
    if n <= 1:
        return [level_max]
    out = [0] * n
    for i, r in enumerate(ranks):
        # 0 -> level_max, (n-1) -> 1
        lv = level_max - int(round((level_max - 1) * (r / (n - 1))))
        out[i] = max(1, min(level_max, lv))
    return out


# ----------------------------
# 可选：极简演示
# ----------------------------

if __name__ == "__main__":
    # 仅演示：无 env 情况下的使用
    class VS:
        def __init__(self, x, y, theta=0.0, pid=None):
            self.x, self.y, self.theta, self.pid = x, y, theta, pid

    scenarios = [
        {"id": 1, "start": VS(0, 0, 0.0, pid="P0"), "goal": VS(50,  0, 0.0, pid="P1")},
        {"id": 2, "start": VS(0, 5, 0.2, pid="P0"), "goal": VS(50, 50, 0.0, pid="P2")},
        {"id": 3, "start": VS(0,10, 0.2, pid="P2"), "goal": VS( 0, 50, 0.0, pid="P3")},
        {"id": 4, "start": VS(5,50,-1.0, pid="P3"), "goal": VS(45,  5, 0.0, pid="P1")},
        {"id": 5, "start": VS(5,45,-1.0, pid="P2"), "goal": VS(45, 45, 0.0, pid="P2")},
    ]

    assigner = IntelligentPriorityAssigner(environment=None)
    out = assigner.assign_intelligent_priorities(scenarios, prefer_mis_batch=True)

    print("=== sorted scenarios ===")
    for s in out:
        print(f"id={s['id']:>2}  score={s['score']:.3f}  priority={s['priority']}  "
              f"MIS={s['mis_first_batch']}  reason: {s['reason']}")
