# rl/mixing_network.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class MixingNetwork(nn.Module):
    def __init__(self, n_agents, state_dim, mixing_hidden_dim=32, hyper_hidden_dim=64):
        super(MixingNetwork, self).__init__()
        self.n_agents = n_agents
        self.state_dim = state_dim

        # 超网络生成权重和偏置
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, hyper_hidden_dim),
            nn.ReLU(),
            nn.Linear(hyper_hidden_dim, n_agents * mixing_hidden_dim)
        )
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, hyper_hidden_dim),
            nn.ReLU(),
            nn.Linear(hyper_hidden_dim, mixing_hidden_dim)
        )
        self.hyper_b1 = nn.Linear(state_dim, mixing_hidden_dim)
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, mixing_hidden_dim),
            nn.ReLU(),
            nn.Linear(mixing_hidden_dim, 1)
        )

    def forward(self, agent_qs, states):
        """
        agent_qs: (batch_size, n_agents)
        states:   (batch_size, state_dim)
        """
        batch_size = agent_qs.shape[0]
        states = states.reshape(batch_size, -1)

        w1 = self.hyper_w1(states).view(batch_size, self.n_agents, -1)   # (b, n, mix_hidden)
        b1 = self.hyper_b1(states).view(batch_size, -1, 1)                # (b, mix_hidden, 1)
        w2 = self.hyper_w2(states).view(batch_size, -1, 1)                # (b, mix_hidden, 1)
        b2 = self.hyper_b2(states).view(batch_size, 1, 1)                 # (b, 1, 1)

        agent_qs = agent_qs.view(batch_size, 1, self.n_agents)            # (b, 1, n)

        hidden = F.elu(torch.bmm(agent_qs, w1) + b1)                      # (b, 1, mix_hidden)
        q_tot = torch.bmm(hidden, w2) + b2                                # (b, 1, 1)
        q_tot = q_tot.view(batch_size, -1)                                # (b, 1)

        return q_tot