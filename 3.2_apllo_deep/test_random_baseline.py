# test_random_baseline.py - 验证修复是否正确
"""
根据文档第四节，随机策略应该在25-45步之间
如果<20，说明捕获条件过松
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from env.pursuit_env import PursuitEvasionEnv
from utils.config import Config

def test_random_baseline(n_pursuers=2, n_tests=100):
    """
    测试随机策略的平均步数
    
    预期结果（根据文档）:
    - 2v1: 25-45步
    - 4v1: 20-35步
    - 6v1: 15-30步
    """
    print("="*70)
    print(f"测试 {n_pursuers}v1 场景的随机策略基线")
    print("="*70)
    
    config = Config()
    env = PursuitEvasionEnv(n_pursuers=n_pursuers, config=config)
    
    steps_list = []
    rewards_list = []
    
    for episode in range(n_tests):
        obs = env.reset()
        done = False
        step = 0
        episode_reward = 0
        
        while not done and step < 100:
            # 随机动作
            actions = [np.random.randint(0, 15) for _ in range(n_pursuers)]
            obs, reward, done, info = env.step(actions)
            episode_reward += reward
            step += 1
        
        steps_list.append(step)
        rewards_list.append(episode_reward)
        
        if (episode + 1) % 20 == 0:
            print(f"  完成 {episode+1}/{n_tests} episodes...")
    
    # 统计结果
    avg_steps = np.mean(steps_list)
    std_steps = np.std(steps_list)
    avg_reward = np.mean(rewards_list)
    std_reward = np.std(rewards_list)
    
    min_steps = np.min(steps_list)
    max_steps = np.max(steps_list)
    
    print("\n" + "="*70)
    print("测试结果")
    print("="*70)
    print(f"平均步数: {avg_steps:.2f} ± {std_steps:.2f}")
    print(f"步数范围: {min_steps} - {max_steps}")
    print(f"平均奖励: {avg_reward:.2f} ± {std_reward:.2f}")
    
    # 验证是否在预期范围
    print("\n" + "="*70)
    print("验证结果")
    print("="*70)
    
    if n_pursuers == 2:
        expected_range = (25, 45)
    elif n_pursuers == 4:
        expected_range = (20, 35)
    elif n_pursuers == 6:
        expected_range = (15, 30)
    else:
        expected_range = (20, 40)
    
    print(f"预期范围: {expected_range[0]}-{expected_range[1]} 步")
    
    if expected_range[0] <= avg_steps <= expected_range[1]:
        print(f"✅ 通过! 平均步数 {avg_steps:.2f} 在预期范围内")
        status = "PASS"
    elif avg_steps < expected_range[0]:
        print(f"❌ 失败! 平均步数 {avg_steps:.2f} 过少（<{expected_range[0]}）")
        print("   可能原因: 捕获半径过大 或 初始距离过小")
        status = "FAIL_TOO_EASY"
    else:
        print(f"⚠️  警告! 平均步数 {avg_steps:.2f} 过多（>{expected_range[1]}）")
        print("   可能原因: 捕获半径过小 或 evader策略过强")
        status = "WARNING_TOO_HARD"
    
    # 奖励验证（文档建议: -15 to -25）
    print(f"\n奖励验证:")
    if -35 <= avg_reward <= -10:
        print(f"✅ 奖励范围正常: {avg_reward:.2f}")
    else:
        print(f"⚠️  奖励异常: {avg_reward:.2f} (预期 -35 到 -10)")
    
    print("="*70)
    
    return {
        'avg_steps': avg_steps,
        'std_steps': std_steps,
        'avg_reward': avg_reward,
        'status': status
    }

def test_all_scenarios():
    """测试所有场景"""
    print("\n" + "🎯 完整基线测试")
    print("="*70)
    
    results = {}
    for n in [2, 4, 6]:
        result = test_random_baseline(n_pursuers=n, n_tests=100)
        results[f'{n}v1'] = result
        print("\n")
    
    # 总结
    print("\n" + "📊 总结")
    print("="*70)
    for scenario, result in results.items():
        status_icon = "✅" if result['status'] == "PASS" else "❌"
        print(f"{status_icon} {scenario}: {result['avg_steps']:.1f}步, {result['avg_reward']:.1f}奖励")
    
    all_pass = all(r['status'] == "PASS" for r in results.values())
    if all_pass:
        print("\n🎉 所有测试通过! 可以开始训练。")
    else:
        print("\n⚠️  部分测试未通过，建议检查代码。")
    
    return results

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', type=int, default=0, help='2, 4, 6 or 0(all)')
    parser.add_argument('--tests', type=int, default=100, help='Number of test episodes')
    args = parser.parse_args()
    
    if args.scenario == 0:
        test_all_scenarios()
    else:
        test_random_baseline(n_pursuers=args.scenario, n_tests=args.tests)
