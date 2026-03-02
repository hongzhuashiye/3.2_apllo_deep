# env/pursuit_env.py - 最终版本（只调整奖励）
import numpy as np
from .agents import Agent
from algorithms.apollonius import compute_all_circles
from algorithms.neighbor_id import neighbor_identifying
from algorithms.aimpoint_select import aimpoint_selection
from algorithms.area_calc import dominant_region_area
from utils.config import Config

class PursuitEvasionEnv:
    def __init__(self, n_pursuers=4, config=Config):
        self.n_pursuers = n_pursuers
        self.config = config
        self.step_count = 0
        self.pursuers = []
        self.evader = None
        self.Nep = []
        self.last_positions = []
        self.circles = []
        self.initial_area = 0
        self._rng = np.random.RandomState(config.SEED)
        
        self.vp = 6.0
        self.ve = 3.0
        self.alpha = 0.5
        self.capture_radius = 1.5
        self.map_size = 30.0
        self.min_init_dist = 15.0
        
        self.reset()

    def reset(self):
        max_attempts = 100
        for attempt in range(max_attempts):
            self.evader = Agent(
                np.random.uniform(-10, 10),
                np.random.uniform(-10, 10),
                self.ve,
                agent_type='evader'
            )
            
            self.pursuers = []
            valid = True
            
            for i in range(self.n_pursuers):
                x = np.random.uniform(-self.map_size, self.map_size)
                y = np.random.uniform(-self.map_size, self.map_size)
                pursuer = Agent(x, y, self.vp, agent_type='pursuer')
                
                dist = pursuer.distance_to(self.evader)
                if dist < self.min_init_dist:
                    valid = False
                    break
                
                self.pursuers.append(pursuer)
            
            if valid:
                break
        
        if not valid:
            self.evader = Agent(0.0, 0.0, self.ve, agent_type='evader')
            angles = np.linspace(0, 2*np.pi, self.n_pursuers, endpoint=False)
            self.pursuers = []
            for i in range(self.n_pursuers):
                radius = self.min_init_dist + np.random.uniform(0, 5)
                x = radius * np.cos(angles[i])
                y = radius * np.sin(angles[i])
                self.pursuers.append(Agent(x, y, self.vp, agent_type='pursuer'))

        self.step_count = 0
        self.last_positions = [p.get_pos() for p in self.pursuers]
        self._update_dominant_region()
        
        self.initial_area = dominant_region_area(
            self.pursuers, self.evader, self.alpha, self.circles
        )
        
        return self.get_obs()

    def _update_dominant_region(self):
        self.circles = compute_all_circles(self.pursuers, self.evader, self.alpha)
        self.Nep = [i for i in range(self.n_pursuers) if neighbor_identifying(i, self.circles)]

    def step(self, actions):
        prev_pos = [p.get_pos() for p in self.pursuers]

        aim = aimpoint_selection(self.pursuers, self.evader, self.alpha, self.circles)
        dx = aim[0] - self.evader.x
        dy = aim[1] - self.evader.y
        dist = np.hypot(dx, dy)
        if dist > 1e-6:
            move_dist = self.ve * self.config.DT
            if dist > move_dist:
                self.evader.x += (dx / dist) * move_dist
                self.evader.y += (dy / dist) * move_dist
            else:
                self.evader.x = aim[0]
                self.evader.y = aim[1]
        self.evader.trajectory.append((self.evader.x, self.evader.y))

        self._update_dominant_region()

        for i, pursuer in enumerate(self.pursuers):
            if i in self.Nep:
                angle = self.action_to_angle(actions[i], pursuer, self.evader)
                dx = self.vp * np.cos(angle) * self.config.DT
                dy = self.vp * np.sin(angle) * self.config.DT
                pursuer.x += dx
                pursuer.y += dy
                pursuer.trajectory.append((pursuer.x, pursuer.y))

        St = dominant_region_area(self.pursuers, self.evader, self.alpha, self.circles)
        reward = self.compute_reward(prev_pos, St)

        done = self.check_done(St)

        if done and self._is_captured():
            reward += 50.0

        self.step_count += 1
        return self.get_obs(), reward, done, {'St': St, 'Nep': self.Nep.copy()}

    def action_to_angle(self, action, pursuer, evader):
        dx = evader.x - pursuer.x
        dy = evader.y - pursuer.y
        angle_to_evader = np.arctan2(dy, dx)

        if -np.pi/4 <= angle_to_evader < np.pi/4:
            k = 0
        elif np.pi/4 <= angle_to_evader < 3*np.pi/4:
            k = 1
        elif -3*np.pi/4 <= angle_to_evader < -np.pi/4:
            k = 3
        else:
            k = 2

        theta_deg = 90 * k + 6 * action
        theta_rad = np.deg2rad(theta_deg)
        return theta_rad

    def compute_reward(self, prev_positions, St):
        """
        ⭐⭐⭐ 最终奖励公式
        
        测试发现仍然偏大5-10倍，再次缩小
        
        最终方案:
        - movement系数: 0.5 → 0.1 (缩小5倍)
        - St除数: 15 → 80 (缩小5倍)
        - 预期单步: -1.5，20步累积: -30 ✅
        """
        utilities = []
        for i, pursuer in enumerate(self.pursuers):
            delta = 1 if i in self.Nep else 0
            movement = np.linalg.norm(pursuer.get_pos() - prev_positions[i])
            
            # 最终公式：再缩小5倍
            # movement*0.1 ≈ 0.3, St/80 ≈ 0.75-1.5
            # 单步总计 ≈ -1 到 -2
            utility = -((1 - delta) * movement * 0.1 + St / 39.0)
            utilities.append(utility)
        
        reward = max(utilities)
        
        # 合理范围裁剪
        reward = np.clip(reward, -35, 50)
        
        return reward

    def check_done(self, St):
        if self._is_captured():
            return True
        if St < self.config.AREA_THRESHOLD:
            return True
        if self.step_count >= self.config.MAX_STEPS:
            return True
        return False

    def _is_captured(self):
        for pursuer in self.pursuers:
            dist = pursuer.distance_to(self.evader)
            if dist < self.capture_radius:
                return True
        return False

    def get_obs(self):
        obs = []
        for pursuer in self.pursuers:
            obs_i = np.array([
                pursuer.x, pursuer.y,
                self.evader.x, self.evader.y,
                pursuer.x - self.evader.x,
                pursuer.y - self.evader.y
            ])
            obs.append(obs_i)
        return np.array(obs)

    def get_state(self):
        state = []
        for p in self.pursuers:
            state.extend([p.x, p.y])
        state.extend([self.evader.x, self.evader.y])
        return np.array(state)
