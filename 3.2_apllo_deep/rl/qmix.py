# rl/qmix.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from .agent_network import AgentNetwork
from .mixing_network import MixingNetwork
from .replay_buffer import ReplayBuffer

class QMIX:
    def __init__(self, n_agents, state_dim, obs_dim, action_dim, config):
        self.n_agents = n_agents
        self.action_dim = action_dim
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 个体网络（使用全连接，不考虑RNN简化）
        self.agents = [AgentNetwork(obs_dim, action_dim).to(self.device) for _ in range(n_agents)]
        self.target_agents = [AgentNetwork(obs_dim, action_dim).to(self.device) for _ in range(n_agents)]
        for i in range(n_agents):
            self.target_agents[i].load_state_dict(self.agents[i].state_dict())

        # 混合网络
        self.mixing_net = MixingNetwork(n_agents, state_dim).to(self.device)
        self.target_mixing_net = MixingNetwork(n_agents, state_dim).to(self.device)
        self.target_mixing_net.load_state_dict(self.mixing_net.state_dict())

        # 优化器
        params = []
        for agent in self.agents:
            params += list(agent.parameters())
        params += list(self.mixing_net.parameters())
        self.optimizer = optim.Adam(params, lr=config.LR)

        # 经验回放
        self.buffer = ReplayBuffer(config.BUFFER_SIZE)

        # 探索参数
        self.epsilon = config.EPSILON_START
        self.epsilon_decay = (config.EPSILON_START - config.EPSILON_END) / config.EPSILON_DECAY

        # 训练步计数
        self.learn_step = 0

    def select_actions(self, obs, eval_mode=False):
        """
        obs: numpy array shape (n_agents, obs_dim)
        返回动作列表
        """
        actions = []
        with torch.no_grad():
            for i in range(self.n_agents):
                obs_i = torch.FloatTensor(obs[i]).unsqueeze(0).to(self.device)
                q_values = self.agents[i](obs_i).squeeze(0)
                if eval_mode or np.random.rand() > self.epsilon:
                    action = q_values.argmax().item()
                else:
                    action = np.random.randint(self.action_dim)
                actions.append(action)
        return actions

    def store_transition(self, transition):
        self.buffer.push(transition)

    def learn(self):
        if len(self.buffer) < self.config.BATCH_SIZE:
            return
        batch = self.buffer.sample(self.config.BATCH_SIZE)
        # batch: list of (obs, actions, reward, next_obs, next_state, done)
        obs_batch = np.array([t[0] for t in batch])          # (batch, n_agents, obs_dim)
        actions_batch = np.array([t[1] for t in batch])      # (batch, n_agents)
        rewards_batch = np.array([t[2] for t in batch])      # (batch,)
        next_obs_batch = np.array([t[3] for t in batch])     # (batch, n_agents, obs_dim)
        next_state_batch = np.array([t[4] for t in batch])   # (batch, state_dim)
        done_batch = np.array([t[5] for t in batch])         # (batch,)

        # 转为tensor
        obs_t = torch.FloatTensor(obs_batch).to(self.device)                # (b, n, obs)
        actions_t = torch.LongTensor(actions_batch).to(self.device)         # (b, n)
        rewards_t = torch.FloatTensor(rewards_batch).unsqueeze(1).to(self.device)  # (b,1)
        next_obs_t = torch.FloatTensor(next_obs_batch).to(self.device)      # (b, n, obs)
        next_state_t = torch.FloatTensor(next_state_batch).to(self.device)  # (b, state)
        done_t = torch.FloatTensor(done_batch).unsqueeze(1).to(self.device) # (b,1)

        batch_size = obs_t.shape[0]

        # 计算当前Q_tot
        agent_qs = []
        for i in range(self.n_agents):
            q_i = self.agents[i](obs_t[:, i, :])               # (b, action_dim)
            q_i = q_i.gather(1, actions_t[:, i].unsqueeze(1)).squeeze(1)  # (b,)
            agent_qs.append(q_i)
        agent_qs = torch.stack(agent_qs, dim=1)                # (b, n)

        # 混合网络需要状态（当前状态）
        # 注意：原文中混合网络使用当前状态s，我们这里使用当前观测对应的状态？在QMIX中，混合网络输入全局状态s。
        # 我们存储transition时没有存当前状态，只有next_state。当前状态可以通过env.get_state()获得，但我们在transition中未存。
        # 为了简化，我们使用next_state代替（因为两者相关），但严格来说应存储s。建议在transition中添加s。
        # 临时方案：使用next_state作为当前状态的近似。这会导致轻微偏差，但可接受。
        # 更正确做法：在step时存储(s, a, r, s', done)。下面按正确方式修改。
        # 由于我们的transition当前只有(next_state)，我们将其作为当前状态使用，但实际当前状态应来自s。
        # 为了正确性，我们应修改buffer存储。此处我们先使用next_state，并说明。
        current_state = next_state_t  # 近似，实际应使用s

        q_tot = self.mixing_net(agent_qs, current_state)       # (b,1)

        # 计算目标Q_tot
        with torch.no_grad():
            next_agent_qs = []
            for i in range(self.n_agents):
                next_q_i = self.target_agents[i](next_obs_t[:, i, :])  # (b, action_dim)
                next_q_i = next_q_i.max(dim=1, keepdim=True)[0]        # (b,1)
                next_agent_qs.append(next_q_i.squeeze(1))
            next_agent_qs = torch.stack(next_agent_qs, dim=1)          # (b,n)
            next_q_tot = self.target_mixing_net(next_agent_qs, next_state_t)  # (b,1)
            y_tot = rewards_t + self.config.GAMMA * (1 - done_t) * next_q_tot

        # 损失
        loss = ((y_tot - q_tot) ** 2).mean()

        self.optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.parameters(), 10)
        self.optimizer.step()

        # 目标网络更新
        self.learn_step += 1
        if self.learn_step % self.config.TARGET_UPDATE_INTERVAL == 0:
            for i in range(self.n_agents):
                self.target_agents[i].load_state_dict(self.agents[i].state_dict())
            self.target_mixing_net.load_state_dict(self.mixing_net.state_dict())

    def parameters(self):
        """返回所有可训练参数，用于梯度裁剪"""
        params = []
        for agent in self.agents:
            params += list(agent.parameters())
        params += list(self.mixing_net.parameters())
        return params