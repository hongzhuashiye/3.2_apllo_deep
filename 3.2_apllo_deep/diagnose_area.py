#!/usr/bin/env python
# diagnose_area.py - 诊断面积计算问题

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from env.agents import Agent
from algorithms.apollonius import compute_all_circles
from algorithms.area_calc import dominant_region_area

def test_area_calculation():
    """测试面积计算是否正常"""
    print("="*60)
    print("诊断面积计算")
    print("="*60)
    
    # 创建测试场景
    alpha = 0.5
    evader = Agent(0, 0, 3)
    
    scenarios = [
        ("2v1", 2, 8),   # 2个pursuer，距离evader约8
        ("4v1", 4, 10),  # 4个pursuer，距离evader约10
        ("6v1", 6, 12),  # 6个pursuer，距离evader约12
    ]
    
    for name, n_pursuers, radius in scenarios:
        print(f"\n{name} 场景:")
        
        # 创建pursuers
        angles = np.linspace(0, 2*np.pi, n_pursuers, endpoint=False)
        pursuers = []
        for i in range(n_pursuers):
            x = radius * np.cos(angles[i])
            y = radius * np.sin(angles[i])
            pursuers.append(Agent(x, y, 6))
        
        # 计算阿波罗尼斯圆
        circles = compute_all_circles(pursuers, evader, alpha)
        
        # 计算面积
        area = dominant_region_area(pursuers, evader, alpha, circles)
        
        # 理论最大面积（最小圆的面积）
        min_r = min(c.r for c in circles)
        max_possible_area = np.pi * min_r**2
        
        print(f"  最小圆半径: {min_r:.2f}")
        print(f"  计算得到的主导区域面积: {area:.2f}")
        print(f"  理论最大面积: {max_possible_area:.2f}")
        print(f"  面积占比: {area/max_possible_area*100:.1f}%")
        
        # 判断是否异常
        if area > max_possible_area * 1.2:
            print(f"  ⚠️  警告：面积异常偏大！")
        elif area < 0.01:
            print(f"  ⚠️  警告：面积接近0，可能计算有误")
        else:
            print(f"  ✓ 面积正常")
    
    print("\n" + "="*60)
    print("诊断完成")
    print("="*60)

def estimate_reward_range():
    """估算合理的奖励范围"""
    print("\n预期奖励范围估算:")
    print("-"*60)
    
    scenarios = [
        ("2v1", 8, 2),
        ("4v1", 10, 4),
        ("6v1", 12, 6),
    ]
    
    for name, radius, n_pursuers in scenarios:
        # 估算面积
        alpha = 0.5
        r_circle = alpha / (1 - alpha**2) * radius
        approx_area = np.pi * r_circle**2 * 0.3  # 假设交集约为30%
        
        # 估算单步奖励（假设所有pursuer都是邻居）
        movement = 6.0  # 最大移动距离
        utility = -(0 * movement + approx_area)  # delta=1时movement不计入
        
        # 估算episode奖励（假设收敛后约15-30步）
        min_steps = 15
        max_steps = 35
        min_reward = utility * min_steps
        max_reward = utility * max_steps
        
        print(f"{name}:")
        print(f"  估算面积: {approx_area:.1f}")
        print(f"  单步奖励约: {utility:.1f}")
        print(f"  Episode奖励范围: {max_reward:.0f} 到 {min_reward:.0f}")
    
    print("-"*60)

if __name__ == '__main__':
    try:
        test_area_calculation()
        estimate_reward_range()
        
        print("\n建议:")
        print("1. 如果面积异常大（>1000），请安装shapely: pip install shapely")
        print("2. 替换 algorithms/area_calc.py 为修复版本")
        print("3. 重新运行训练")
        
    except Exception as e:
        print(f"\n错误: {e}")
        print("\n请确保在项目根目录运行此脚本")
