# experiments/train_qmix_fixed.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import matplotlib.pyplot as plt
from env.pursuit_env import PursuitEvasionEnv
from rl.qmix import QMIX
from utils.config import Config

def smooth_curve(data, window=50):
    """使用移动平均平滑曲线"""
    if len(data) < window:
        return data
    smoothed = []
    for i in range(len(data)):
        start = max(0, i - window + 1)
        smoothed.append(np.mean(data[start:i+1]))
    return smoothed

def train_scenario(n_pursuers, n_episodes=20000, save_interval=1):
    """
    训练单个场景
    save_interval: 每隔多少episode记录一次（设为1以记录每个episode）
    """
    config = Config()
    config.N_PURSUERS = n_pursuers
    env = PursuitEvasionEnv(n_pursuers=n_pursuers, config=config)

    obs_dim = env.get_obs().shape[1]
    state_dim = env.get_state().shape[0]
    action_dim = 15

    qmix = QMIX(n_pursuers, state_dim, obs_dim, action_dim, config)

    # 记录每个episode的数据
    all_steps = []
    all_rewards = []

    for episode in range(1, n_episodes+1):
        obs = env.reset()
        done = False
        episode_reward = 0
        step = 0

        while not done and step < config.MAX_STEPS:
            # 选择动作
            actions = qmix.select_actions(obs)
            # 执行动作
            next_obs, reward, done, info = env.step(actions)
            next_state = env.get_state()

            # 存储transition
            transition = (obs, actions, reward, next_obs, next_state, done)
            qmix.store_transition(transition)

            # 学习
            if len(qmix.buffer) >= config.BATCH_SIZE:
                qmix.learn()

            obs = next_obs
            episode_reward += reward
            step += 1

        # 更新epsilon
        if qmix.epsilon > config.EPSILON_END:
            qmix.epsilon -= qmix.epsilon_decay

        # 记录数据
        if episode % save_interval == 0:
            all_steps.append(step)
            all_rewards.append(episode_reward)

        if episode % 100 == 0:
            print(f"Episode {episode}/{n_episodes}, Steps: {step}, Reward: {episode_reward:.2f}, Epsilon: {qmix.epsilon:.3f}")

    return all_steps, all_rewards

def plot_multiple_scenarios():
    """训练并绘制2v1, 4v1, 6v1的结果"""
    scenarios = [2, 4, 6]
    colors = ['blue', 'orange', 'green']
    labels = ['2V1', '4V1', '6V1']
    
    all_results = {}
    
    # 训练所有场景
    for n in scenarios:
        print(f"\n{'='*50}")
        print(f"Training {n}v1 scenario")
        print(f"{'='*50}")
        steps, rewards = train_scenario(n, n_episodes=20000, save_interval=1)
        all_results[n] = {'steps': steps, 'rewards': rewards}
    
    # 绘制图8: Episode Steps
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, n in enumerate(scenarios):
        steps = all_results[n]['steps']
        episodes = list(range(1, len(steps)+1))
        
        # 平滑曲线
        smoothed_steps = smooth_curve(steps, window=100)
        
        ax.plot(episodes, smoothed_steps, color=colors[i], label=labels[i], linewidth=1.5, alpha=0.8)
    
    ax.set_xlabel('Episodes', fontsize=12)
    ax.set_ylabel('Steps', fontsize=12)
    ax.set_title('Episode steps of backbone QMIX algorithm during training', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.set_xlim(0, 20000)
    plt.tight_layout()
    plt.savefig('fig8_episode_steps.png', dpi=300, bbox_inches='tight')
    print("\nFig 8 saved as 'fig8_episode_steps.png'")
    
    # 绘制图9: Reward
    fig, ax = plt.subplots(figsize=(10, 6))
    for i, n in enumerate(scenarios):
        rewards = all_results[n]['rewards']
        episodes = list(range(1, len(rewards)+1))
        
        # 平滑曲线
        smoothed_rewards = smooth_curve(rewards, window=100)
        
        ax.plot(episodes, smoothed_rewards, color=colors[i], label=labels[i], linewidth=1.5, alpha=0.8)
    
    ax.set_xlabel('Episodes', fontsize=12)
    ax.set_ylabel('Reward', fontsize=12)
    ax.set_title('Reward of backbone QMIX algorithm during training', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, linestyle='--', alpha=0.3)
    ax.set_xlim(0, 20000)
    plt.tight_layout()
    plt.savefig('fig9_rewards.png', dpi=300, bbox_inches='tight')
    print("Fig 9 saved as 'fig9_rewards.png'")
    
    plt.show()

def quick_test_random_policy():
    """快速测试随机策略的性能"""
    print("Testing random policy baseline...")
    scenarios = [2, 4, 6]
    for n in scenarios:
        env = PursuitEvasionEnv(n_pursuers=n)
        steps_list = []
        for ep in range(100):
            obs = env.reset()
            done = False
            steps = 0
            while not done and steps < 100:
                actions = [np.random.randint(15) for _ in range(n)]
                obs, r, done, info = env.step(actions)
                steps += 1
            steps_list.append(steps)
        print(f"{n}v1 random policy - avg steps: {np.mean(steps_list):.2f}, std: {np.std(steps_list):.2f}")
    print()

if __name__ == '__main__':
    # 先测试随机策略作为baseline
    quick_test_random_policy()
    
    # 训练并绘制所有场景
    plot_multiple_scenarios()
