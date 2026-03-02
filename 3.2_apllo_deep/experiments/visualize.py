# experiments/visualize.py
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import matplotlib.pyplot as plt
from env.pursuit_env import PursuitEvasionEnv
from utils.config import Config

# 颜色定义
PURSUER_COLORS = ['blue', 'green', 'purple', 'black', 'cyan', 'magenta']
EVADER_COLOR = 'red'
DOMINANT_BOUNDARY_COLOR = 'magenta'

def plot_frame(ax, env, step, show_trajectory=True, trajectory_length=20):
    """
    绘制单个时间步的环境状态
    env: PursuitEvasionEnv对象
    step: 当前步数（用于标题）
    """
    ax.clear()
    ax.set_aspect('equal')

    # 绘制阿波罗尼斯圆
    for i, circle in enumerate(env.circles):
        color = PURSUER_COLORS[i % len(PURSUER_COLORS)]
        circ = plt.Circle((circle.cx, circle.cy), circle.r, fill=False, edgecolor=color, linestyle='--', linewidth=1, alpha=0.7)
        ax.add_patch(circ)

    # 绘制pursuers
    for i, pursuer in enumerate(env.pursuers):
        color = PURSUER_COLORS[i % len(PURSUER_COLORS)]
        ax.plot(pursuer.x, pursuer.y, 'o', color=color, markersize=8, label=f'P{i+1}' if i==0 else "")
        if show_trajectory and len(pursuer.trajectory) > 1:
            traj = np.array(pursuer.trajectory[-trajectory_length:])
            ax.plot(traj[:,0], traj[:,1], color=color, linewidth=1, alpha=0.5)

    # 绘制evader
    ax.plot(env.evader.x, env.evader.y, 'o', color=EVADER_COLOR, markersize=10, label='E')
    if show_trajectory and len(env.evader.trajectory) > 1:
        traj = np.array(env.evader.trajectory[-trajectory_length:])
        ax.plot(traj[:,0], traj[:,1], color=EVADER_COLOR, linewidth=1, alpha=0.5)

    # 标记邻居（可选项）
    # for i in env.Nep:
    #     ax.plot(env.pursuers[i].x, env.pursuers[i].y, 's', color='gold', markersize=12, fillstyle='none')

    ax.legend(loc='upper right', fontsize=8)
    ax.set_title(f'Step {step}')
    ax.grid(True, linestyle=':', alpha=0.6)

def visualize_4v1_motion(use_trained_policy=False, model_path=None):
    """生成图10：4v1三阶段运动过程"""
    env = PursuitEvasionEnv(n_pursuers=4)
    if use_trained_policy and model_path:
        # 加载模型并设置eval模式
        from rl.qmix import QMIX
        config = Config()
        obs_dim = env.get_obs().shape[1]
        state_dim = env.get_state().shape[0]
        qmix = QMIX(4, state_dim, obs_dim, 15, config)
        qmix.load_models(model_path)
        qmix.epsilon = 0.0  # 确定策略
    else:
        qmix = None

    obs = env.reset()
    frames = []
    steps = []
    done = False
    step = 0
    # 运行一个完整episode，记录关键帧
    while not done and step < 50:
        if qmix:
            actions = qmix.select_actions(obs, eval_mode=True)
        else:
            # 随机策略（用于演示）
            actions = [np.random.randint(15) for _ in range(4)]
        obs, reward, done, info = env.step(actions)
        frames.append(env)  # 存储环境引用（注意是浅拷贝，但轨迹已记录）
        steps.append(step)
        step += 1

    # 选择三个典型帧：初始、中间、接近捕获
    idx1 = 0
    idx2 = len(frames) // 2
    idx3 = len(frames) - 1

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for i, idx in enumerate([idx1, idx2, idx3]):
        plot_frame(axes[i], frames[idx], steps[idx])
    plt.tight_layout()
    plt.savefig('fig10_4v1_motion.png', dpi=150)
    plt.show()

def plot_single_episode_reward():
    """生成图11：单episode奖励变化"""
    env = PursuitEvasionEnv(n_pursuers=4)
    obs = env.reset()
    done = False
    rewards = []
    steps = []
    step = 0
    while not done and step < 30:
        actions = [np.random.randint(15) for _ in range(4)]  # 随机策略
        obs, r, done, info = env.step(actions)
        rewards.append(r)
        steps.append(step)
        step += 1

    plt.figure(figsize=(8,5))
    plt.plot(steps, rewards, marker='o', linestyle='-', color='blue')
    plt.xlabel('Time step')
    plt.ylabel('Reward')
    plt.title('Single Episode Reward (4v1)')
    plt.grid(True)
    plt.savefig('fig11_single_episode_reward.png', dpi=150)
    plt.show()

def visualize_6v1_motion():
    """图7：6v1过程（可选）"""
    env = PursuitEvasionEnv(n_pursuers=6)
    obs = env.reset()
    frames = []
    steps = []
    done = False
    step = 0
    while not done and step < 30:
        actions = [np.random.randint(15) for _ in range(6)]
        obs, reward, done, info = env.step(actions)
        frames.append(env)
        steps.append(step)
        step += 1
    # 绘制几个关键帧
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    for i, ax in enumerate(axes.flat):
        if i < len(frames):
            plot_frame(ax, frames[i], steps[i])
    plt.tight_layout()
    plt.savefig('fig7_6v1_motion.png', dpi=150)
    plt.show()

if __name__ == '__main__':
    # 运行图10
    visualize_4v1_motion(use_trained_policy=False)  # 先随机演示，训练后可加载模型
    # 运行图11
    plot_single_episode_reward()
    # 运行图7
    visualize_6v1_motion()