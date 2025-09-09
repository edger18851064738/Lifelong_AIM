#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试时间管理修复效果
"""

from lifelong_hybrid import ImprovedLifelongHybridSystem, ImprovedHybridConfig
from PureECBS import EfficientSIPPSpaceTimeMap, Agent, Node
import json

def create_simple_test_scenario():
    """创建简单测试场景"""
    # 创建10x10简单地图
    st_map = EfficientSIPPSpaceTimeMap(10, 10, resolution=1.0)
    
    # 定义portals
    portals = [
        {'x': 1, 'y': 1},
        {'x': 8, 'y': 1}, 
        {'x': 8, 'y': 8},
        {'x': 1, 'y': 8}
    ]
    
    return st_map, portals

def test_time_management():
    """测试时间管理修复"""
    print("🧪 测试时间管理修复效果")
    print("=" * 50)
    
    # 创建测试场景
    st_map, portals = create_simple_test_scenario()
    
    # 配置系统
    config = ImprovedHybridConfig(
        sim_end=30.0,           # 短时仿真
        target_total_vehicles=5,  # 小目标
        max_active_vehicles=3,   # 少车辆
        spawn_initial=2,         # 少初始车辆
        keepalive_H=0.5,        # 小步长更频繁检查
        lease_duration=3.0,     # 较长租期
        enable_visualization=False,  # 禁用可视化加快测试
        respawn_delay=2.0
    )
    
    # 创建系统
    system = ImprovedLifelongHybridSystem(st_map, portals, config)
    
    # 运行测试
    try:
        print("🚀 开始运行...")
        system.run()
        
        # 检查结果
        print("\n📊 测试结果分析:")
        print(f"总生成车辆: {system.total_spawned}")
        print(f"成功到达: {system.total_arrived}")
        print(f"当前活跃: {len(system.active_agents)}")
        print(f"故障车辆: {system.total_failures}")
        print(f"规划版本: {system.current_plan_version}")
        
        # 分析车辆状态
        for aid, runtime in system.vehicle_runtimes.items():
            status = runtime.state.status.value
            progress = runtime.state.trajectory_progress
            replans = runtime.state.total_local_replans
            renewals = runtime.state.total_renewals
            
            print(f"Agent {aid}: 状态={status}, 进度={progress:.1%}, "
                  f"重规划={replans}, 续租={renewals}")
        
        # 成功率检查
        if system.total_spawned > 0:
            success_rate = system.total_arrived / system.total_spawned
            print(f"\n✅ 成功率: {success_rate:.1%}")
            
            if success_rate >= 0.8:
                print("🎉 时间管理修复效果良好！")
                return True
            elif success_rate >= 0.5:
                print("⚠️ 时间管理有改善，但仍需优化")
                return False
            else:
                print("❌ 时间管理问题仍然存在")
                return False
        else:
            print("❌ 没有车辆生成，系统异常")
            return False
            
    except Exception as e:
        print(f"❌ 测试异常: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_time_management()
    if success:
        print("\n🎯 修复验证成功！")
    else:
        print("\n🔧 需要进一步调试")
