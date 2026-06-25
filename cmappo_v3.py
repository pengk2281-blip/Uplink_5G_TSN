"""
CMA-PPO算法 (V3完整版)
严格按照论文Algorithm 4实现
- 多智能体架构：每个CG是一个独立Agent
- 集中训练分布式执行 (CTDE)
- 完整的PPO训练循环
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
from typing import List, Dict, Tuple
from dataclasses import dataclass
from collections import deque
import random


@dataclass
class PPOConfig:
    """PPO配置"""
    # 网络参数
    state_dim: int = 20         # 状态维度 (5维×4步历史)
    action_dim: int = 4         # 动作维度
    hidden_dim: int = 128       # 隐藏层维度
    num_layers: int = 2         # 网络层数
    num_agents: int = 4         # Agent数量（CG数量）

    # PPO参数 (论文Section V-D)
    gamma: float = 0.99         # 折扣因子 ξ
    epsilon: float = 0.2        # 裁剪参数 ε
    learning_rate: float = 3e-4 # 学习率
    value_loss_coef: float = 0.5
    entropy_coef: float = 0.01
    max_grad_norm: float = 0.5

    # 训练参数
    batch_size: int = 64
    n_epochs: int = 10
    gae_lambda: float = 0.95

    # CG配置参数范围
    ctu_range: Tuple[int, int] = (1, 16)
    offset_range: Tuple[int, int] = (0, 3)
    repetition_range: Tuple[int, int] = (1, 4)
    gb_range: Tuple[int, int] = (0, 4)


class ActorNetwork(nn.Module):
    """Actor网络（策略网络）- 每个Agent一个"""

    def __init__(self, config: PPOConfig):
        super().__init__()

        layers = []
        input_dim = config.state_dim

        for _ in range(config.num_layers):
            layers.extend([
                nn.Linear(input_dim, config.hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(config.hidden_dim)
            ])
            input_dim = config.hidden_dim

        self.feature_net = nn.Sequential(*layers)

        # 输出层：4个动作维度
        self.ctu_head = nn.Linear(config.hidden_dim,
                                   config.ctu_range[1] - config.ctu_range[0] + 1)
        self.offset_head = nn.Linear(config.hidden_dim,
                                      config.offset_range[1] - config.offset_range[0] + 1)
        self.repetition_head = nn.Linear(config.hidden_dim,
                                          config.repetition_range[1] - config.repetition_range[0] + 1)
        self.gb_head = nn.Linear(config.hidden_dim,
                                  config.gb_range[1] - config.gb_range[0] + 1)

    def forward(self, state: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        features = self.feature_net(state)
        return (self.ctu_head(features),
                self.offset_head(features),
                self.repetition_head(features),
                self.gb_head(features))

    def get_action(self, state: torch.Tensor,
                    deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """获取动作"""
        ctu_logits, offset_logits, rep_logits, gb_logits = self.forward(state)

        ctu_dist = Categorical(logits=ctu_logits)
        offset_dist = Categorical(logits=offset_logits)
        rep_dist = Categorical(logits=rep_logits)
        gb_dist = Categorical(logits=gb_logits)

        if deterministic:
            ctu_action = ctu_logits.argmax(dim=-1)
            offset_action = offset_logits.argmax(dim=-1)
            rep_action = rep_logits.argmax(dim=-1)
            gb_action = gb_logits.argmax(dim=-1)
        else:
            ctu_action = ctu_dist.sample()
            offset_action = offset_dist.sample()
            rep_action = rep_dist.sample()
            gb_action = gb_dist.sample()

        log_prob = (ctu_dist.log_prob(ctu_action) +
                    offset_dist.log_prob(offset_action) +
                    rep_dist.log_prob(rep_action) +
                    gb_dist.log_prob(gb_action))

        action = torch.stack([ctu_action, offset_action, rep_action, gb_action], dim=-1)
        return action, log_prob

    def evaluate_action(self, state: torch.Tensor,
                         action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """评估动作"""
        ctu_logits, offset_logits, rep_logits, gb_logits = self.forward(state)

        ctu_dist = Categorical(logits=ctu_logits)
        offset_dist = Categorical(logits=offset_logits)
        rep_dist = Categorical(logits=rep_logits)
        gb_dist = Categorical(logits=gb_logits)

        log_prob = (ctu_dist.log_prob(action[:, 0]) +
                    offset_dist.log_prob(action[:, 1]) +
                    rep_dist.log_prob(action[:, 2]) +
                    gb_dist.log_prob(action[:, 3]))

        entropy = (ctu_dist.entropy() + offset_dist.entropy() +
                   rep_dist.entropy() + gb_dist.entropy())

        return log_prob, entropy


class CriticNetwork(nn.Module):
    """Critic网络（价值网络）- 全局共享"""

    def __init__(self, config: PPOConfig):
        super().__init__()

        # 输入是所有Agent观测的拼接
        input_dim = config.state_dim * config.num_agents

        layers = []
        for _ in range(config.num_layers):
            layers.extend([
                nn.Linear(input_dim, config.hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(config.hidden_dim)
            ])
            input_dim = config.hidden_dim

        self.feature_net = nn.Sequential(*layers)
        self.value_head = nn.Linear(config.hidden_dim, 1)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """
        输入: 所有Agent的状态拼接 [batch_size, state_dim * num_agents]
        输出: 状态价值 [batch_size, 1]
        """
        features = self.feature_net(states)
        return self.value_head(features)


class ExperienceBuffer:
    """经验回放缓冲区（支持索引访问）"""

    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, log_prob, value):
        self.buffer.append((state, action, reward, next_state, done, log_prob, value))

    def sample(self, batch_size: int):
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))

    def sample_by_indices(self, indices: List[int]):
        """按指定索引抽样（用于跨智能体对齐）"""
        buf = list(self.buffer)
        return [buf[i] for i in indices]

    def get_all(self) -> list:
        """按插入顺序返回全部经验（用于GAE计算，需要保持时序）"""
        return list(self.buffer)

    def clear(self):
        self.buffer.clear()

    def __len__(self):
        return len(self.buffer)


class CMAPPOAgent:
    """
    CMA-PPO智能体 (Algorithm 4)
    实现多智能体架构：每个CG是一个独立Agent
    集中训练分布式执行 (CTDE)
    """

    def __init__(self, config: PPOConfig, device: str = "cpu"):
        self.config = config
        self.device = torch.device(device)

        # 创建多个Actor网络（每个Agent一个）
        self.actors = [ActorNetwork(config).to(self.device)
                       for _ in range(config.num_agents)]

        # 创建一个全局Critic网络
        self.critic = CriticNetwork(config).to(self.device)

        # 优化器
        self.actor_optimizers = [optim.Adam(actor.parameters(), lr=config.learning_rate)
                                  for actor in self.actors]
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=config.learning_rate)

        # 经验缓冲区（每个Agent一个）
        self.buffers = [ExperienceBuffer() for _ in range(config.num_agents)]

        # 训练统计
        self.training_stats = {
            'actor_loss': [],
            'critic_loss': [],
            'entropy': [],
            'total_reward': []
        }

    def select_actions(self, observations: List[np.ndarray],
                        deterministic: bool = False) -> Tuple[List[np.ndarray], List[float], float]:
        """
        每个Agent基于局部观测选择动作

        参数:
            observations: 每个Agent的局部观测 [num_agents, state_dim]

        返回:
            actions: 每个Agent的动作 [num_agents, action_dim]
            log_probs: 每个Agent的动作对数概率 [num_agents]
            value: 全局状态价值
        """
        actions = []
        log_probs = []

        # 每个Agent独立选择动作
        for i, (actor, obs) in enumerate(zip(self.actors, observations)):
            state_tensor = torch.FloatTensor(obs).unsqueeze(0).to(self.device)

            with torch.no_grad():
                action, log_prob = actor.get_action(state_tensor, deterministic)

            actions.append(action.cpu().numpy().flatten())
            log_probs.append(log_prob.cpu().item())

        # 全局Critic评估价值
        global_state = np.concatenate(observations)
        global_state_tensor = torch.FloatTensor(global_state).unsqueeze(0).to(self.device)

        with torch.no_grad():
            value = self.critic(global_state_tensor).cpu().item()

        return actions, log_probs, value

    def store_experiences(self, observations: List[np.ndarray],
                           actions: List[np.ndarray],
                           reward: float,
                           next_observations: List[np.ndarray],
                           done: bool,
                           log_probs: List[float],
                           value: float):
        """存储经验到每个Agent的缓冲区"""
        for i in range(self.config.num_agents):
            self.buffers[i].push(
                observations[i],
                actions[i],
                reward,
                next_observations[i],
                done,
                log_probs[i],
                value
            )

    def update(self) -> Dict[str, float]:
        """
        更新网络 (Algorithm 4 Line 11-14)
        使用全局奖励更新所有Agent的策略

        实现要点:
        1. GAE (λ=0.95) 计算优势估计 — 按时间倒序累积TD误差
        2. 跨智能体经验对齐：所有智能体共享全局奖励/done/优势
        3. 先计算GAE，再shuffle成mini-batch进行多epoch PPO更新
        4. Entropy bonus (coef=0.01) 鼓励探索
        5. Critic每epoch只更新一次
        """
        min_buffer_size = min(len(b) for b in self.buffers)
        if min_buffer_size < self.config.batch_size:
            return {}

        traj_len = min_buffer_size
        total_actor_loss = 0
        total_critic_loss = 0
        total_entropy = 0

        # === Phase 1: GAE 计算（保持时序） ===
        # 按插入顺序获取全部经验
        all_traj = [buf.get_all() for buf in self.buffers]

        # 构建全局状态序列
        all_states_list = []
        all_next_states_list = []
        for aid in range(self.config.num_agents):
            s = torch.FloatTensor(np.array([e[0] for e in all_traj[aid]])).to(self.device)
            ns = torch.FloatTensor(np.array([e[3] for e in all_traj[aid]])).to(self.device)
            all_states_list.append(s)
            all_next_states_list.append(ns)
        global_states_all = torch.cat(all_states_list, dim=1)
        global_next_states_all = torch.cat(all_next_states_list, dim=1)

        # 共享全局奖励和done（所有Agent相同）
        rewards_all = torch.FloatTensor(
            [all_traj[0][t][2] for t in range(traj_len)]).to(self.device)
        dones_all = torch.FloatTensor(
            [all_traj[0][t][4] for t in range(traj_len)]).to(self.device)

        # 计算价值估计
        with torch.no_grad():
            values_all = self.critic(global_states_all).squeeze(-1)
            next_values_all = self.critic(global_next_states_all).squeeze(-1)

        # 按时间倒序计算 GAE
        # δ_t = r_t + γ * V(s_{t+1}) * (1 - done_t) - V(s_t)
        # A_t = δ_t + (γλ) * δ_{t+1} + (γλ)² * δ_{t+2} + ...
        gae_advantages = torch.zeros(traj_len, device=self.device)
        gae_running = 0.0
        for t in reversed(range(traj_len)):
            if t == traj_len - 1:
                next_val = next_values_all[t]
            else:
                next_val = values_all[t + 1]
            delta = (rewards_all[t]
                     + self.config.gamma * next_val * (1 - dones_all[t])
                     - values_all[t])
            gae_running = delta + self.config.gamma * self.config.gae_lambda \
                * (1 - dones_all[t]) * gae_running
            gae_advantages[t] = gae_running

        gae_returns = gae_advantages + values_all

        # === Phase 2: PPO mini-batch 更新 ===
        indices_all = list(range(traj_len))

        for epoch in range(self.config.n_epochs):
            random.shuffle(indices_all)
            batch_size = min(self.config.batch_size, traj_len)
            batch_idx = indices_all[:batch_size]

            # 从预计算的GAE结果中提取mini-batch
            mb_global_states = global_states_all[batch_idx]
            mb_advantages = gae_advantages[batch_idx]
            mb_returns = gae_returns[batch_idx]

            # Critic loss（使用GAE returns作为目标）
            current_values = self.critic(mb_global_states).squeeze(-1)
            critic_loss = nn.MSELoss()(current_values, mb_returns)

            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            nn.utils.clip_grad_norm_(self.critic.parameters(),
                                      self.config.max_grad_norm)
            self.critic_optimizer.step()

            # 标准化优势（detach：actor不需要通过critic反向传播）
            adv = mb_advantages.detach()
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            # --- 更新每个Actor ---
            for agent_id in range(self.config.num_agents):
                exp = [all_traj[agent_id][i] for i in batch_idx]
                states = torch.FloatTensor(
                    np.array([e[0] for e in exp])).to(self.device)
                actions = torch.LongTensor(
                    np.array([e[1] for e in exp])).to(self.device)
                old_log_probs = torch.FloatTensor(
                    [e[5] for e in exp]).to(self.device)

                # Actor前向
                new_log_probs, entropy = \
                    self.actors[agent_id].evaluate_action(states, actions)
                ratio = torch.exp(new_log_probs - old_log_probs)
                surr1 = ratio * adv
                surr2 = torch.clamp(ratio, 1 - self.config.epsilon,
                                    1 + self.config.epsilon) * adv
                # PPO clipped objective + entropy bonus (鼓励探索)
                actor_loss = (-torch.min(surr1, surr2).mean()
                              - self.config.entropy_coef * entropy.mean())

                self.actor_optimizers[agent_id].zero_grad()
                actor_loss.backward()
                nn.utils.clip_grad_norm_(
                    self.actors[agent_id].parameters(),
                    self.config.max_grad_norm)
                self.actor_optimizers[agent_id].step()

                total_actor_loss += actor_loss.item()
                total_entropy += entropy.mean().item()

            total_critic_loss += critic_loss.item()

        # 清空缓冲区
        for buffer in self.buffers:
            buffer.clear()

        n_updates = self.config.n_epochs * self.config.num_agents
        stats = {
            'actor_loss': total_actor_loss / n_updates,
            'critic_loss': total_critic_loss / self.config.n_epochs,
            'entropy': total_entropy / n_updates
        }

        self.training_stats['actor_loss'].append(stats['actor_loss'])
        self.training_stats['critic_loss'].append(stats['critic_loss'])
        self.training_stats['entropy'].append(stats['entropy'])

        return stats

    def decode_action(self, action: np.ndarray) -> Dict[str, int]:
        """解码动作到CG配置参数"""
        return {
            'ctu': int(action[0]) + self.config.ctu_range[0],
            'offset': int(action[1]) + self.config.offset_range[0],
            'repetition': int(action[2]) + self.config.repetition_range[0],
            'gb': int(action[3]) + self.config.gb_range[0]
        }

    def decode_actions(self, actions: List[np.ndarray]) -> List[Dict[str, int]]:
        """解码所有Agent的动作"""
        return [self.decode_action(action) for action in actions]

    def save(self, path: str):
        """保存模型权重"""
        torch.save({
            'actors': [actor.state_dict() for actor in self.actors],
            'critic': self.critic.state_dict(),
            'config': self.config
        }, path)

    def load(self, path: str):
        """加载模型权重"""
        try:
            from torch.serialization import safe_globals
            with safe_globals([PPOConfig]):
                checkpoint = torch.load(path, map_location=self.device)
        except (ImportError, TypeError):
            checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        for i, actor in enumerate(self.actors):
            actor.load_state_dict(checkpoint['actors'][i])
        self.critic.load_state_dict(checkpoint['critic'])


class CDDQNAgent:
    """
    CMA-DDQN智能体 (用于对比)
    实现标准的Double DQN
    动作空间: ctu(1-16) * offset(0-3) * repetition(1-4) * gb(0-4) = 1280
    """

    def __init__(self, state_dim: int, action_dim: int = 1280,
                 hidden_dim: int = 128, learning_rate: float = 1e-3,
                 gamma: float = 0.99, epsilon_start: float = 1.0,
                 epsilon_end: float = 0.01, epsilon_decay: float = 0.995):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # 动作空间维度 (与PPO对齐)
        self.ctu_size = 16      # ctu: 1-16
        self.offset_size = 4    # offset: 0-3
        self.rep_size = 4       # repetition: 1-4
        self.gb_size = 5        # gb: 0-4
        # 总动作数 = 16*4*4*5 = 1280

        # Q网络
        self.q_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

        # 目标网络
        self.target_network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        self.target_network.load_state_dict(self.q_network.state_dict())

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.buffer = ExperienceBuffer(capacity=10000)
        self.update_count = 0

    def select_action(self, state: np.ndarray) -> int:
        """ε-贪心策略"""
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)

        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_network(state_tensor)
        return q_values.argmax().item()

    def decode_action(self, action_idx: int) -> Dict[str, int]:
        """
        将整数动作索引解码为4维动作字典
        编码: action_idx = ctu_idx * (offset_size*rep_size*gb_size)
              + offset_idx * (rep_size*gb_size)
              + rep_idx * gb_size
              + gb_idx
        """
        gb_idx = action_idx % self.gb_size
        action_idx //= self.gb_size
        rep_idx = action_idx % self.rep_size
        action_idx //= self.rep_size
        offset_idx = action_idx % self.offset_size
        ctu_idx = action_idx // self.offset_size

        return {
            'ctu': ctu_idx + 1,       # 1-16
            'offset': offset_idx,      # 0-3
            'repetition': rep_idx + 1, # 1-4
            'gb': gb_idx               # 0-4
        }

    def decode_actions(self, action_indices: List[int]) -> List[Dict[str, int]]:
        """批量解码动作"""
        return [self.decode_action(idx) for idx in action_indices]

    def update(self, batch_size: int = 32) -> float:
        """Double DQN更新"""
        if len(self.buffer) < batch_size:
            return 0.0

        experiences = self.buffer.sample(batch_size)

        states = torch.FloatTensor(np.array([e[0] for e in experiences]))
        actions = torch.LongTensor([e[1] for e in experiences])
        rewards = torch.FloatTensor([e[2] for e in experiences])
        next_states = torch.FloatTensor(np.array([e[3] for e in experiences]))
        dones = torch.FloatTensor([e[4] for e in experiences])

        # 当前Q值
        current_q = self.q_network(states).gather(1, actions.unsqueeze(1))

        # Double DQN: 使用Q网络选择动作，使用目标网络评估
        with torch.no_grad():
            next_actions = self.q_network(next_states).argmax(1)
            next_q = self.target_network(next_states).gather(1, next_actions.unsqueeze(1))
            target_q = rewards + self.gamma * next_q.squeeze() * (1 - dones)

        # 计算损失
        loss = nn.MSELoss()(current_q.squeeze(), target_q)

        # 更新
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 衰减epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        # 定期更新目标网络
        self.update_count += 1
        if self.update_count % 100 == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())

        return loss.item()


class DDQNNetwork(nn.Module):
    """Double DQN单智能体Q网络"""

    def __init__(self, state_dim: int, action_dim: int = 1280, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultiAgentDDQN:
    """
    多智能体Double DQN（每个智能体独立Q网络）
    用于与CMA-PPO对比的baseline
    """

    def __init__(self, config: PPOConfig,
                 learning_rate: float = 1e-3,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.01,
                 epsilon_decay: float = 0.995,
                 buffer_capacity: int = 10000,
                 target_update_freq: int = 100):
        self.config = config
        self.num_agents = config.num_agents
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.update_count = 0

        # 动作空间
        self.ctu_size = config.ctu_range[1] - config.ctu_range[0] + 1
        self.offset_size = config.offset_range[1] - config.offset_range[0] + 1
        self.rep_size = config.repetition_range[1] - config.repetition_range[0] + 1
        self.gb_size = config.gb_range[1] - config.gb_range[0] + 1
        self.action_dim = self.ctu_size * self.offset_size * self.rep_size * self.gb_size

        # 每个智能体独立的Q网络、目标网络、buffer、optimizer
        self.q_networks = [DDQNNetwork(config.state_dim, self.action_dim, config.hidden_dim)
                           for _ in range(self.num_agents)]
        self.target_networks = [DDQNNetwork(config.state_dim, self.action_dim, config.hidden_dim)
                                for _ in range(self.num_agents)]
        for i in range(self.num_agents):
            self.target_networks[i].load_state_dict(self.q_networks[i].state_dict())

        self.optimizers = [optim.Adam(net.parameters(), lr=learning_rate)
                           for net in self.q_networks]
        self.buffers = [ExperienceBuffer(capacity=buffer_capacity)
                        for _ in range(self.num_agents)]

    def select_action(self, agent_id: int, state: np.ndarray) -> int:
        """ε-贪心策略"""
        if random.random() < self.epsilon:
            return random.randint(0, self.action_dim - 1)
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.q_networks[agent_id](state_tensor)
        return q_values.argmax().item()

    def decode_action(self, action_idx: int) -> Dict[str, int]:
        gb_idx = action_idx % self.gb_size
        action_idx //= self.gb_size
        rep_idx = action_idx % self.rep_size
        action_idx //= self.rep_size
        offset_idx = action_idx % self.offset_size
        ctu_idx = action_idx // self.offset_size
        return {
            'ctu': ctu_idx + self.config.ctu_range[0],
            'offset': offset_idx + self.config.offset_range[0],
            'repetition': rep_idx + self.config.repetition_range[0],
            'gb': gb_idx + self.config.gb_range[0]
        }

    def decode_actions(self, action_indices: List[int]) -> List[Dict[str, int]]:
        return [self.decode_action(idx) for idx in action_indices]

    def update(self, batch_size: int = 32) -> float:
        """每个智能体独立Double DQN更新"""
        total_loss = 0
        updated = 0
        for agent_id in range(self.num_agents):
            if len(self.buffers[agent_id]) < batch_size:
                continue
            experiences = self.buffers[agent_id].sample(batch_size)
            states = torch.FloatTensor(np.array([e[0] for e in experiences]))
            actions = torch.LongTensor([e[1] for e in experiences])
            rewards = torch.FloatTensor([e[2] for e in experiences])
            next_states = torch.FloatTensor(np.array([e[3] for e in experiences]))
            dones = torch.FloatTensor([e[4] for e in experiences])

            current_q = self.q_networks[agent_id](states).gather(1, actions.unsqueeze(1))
            with torch.no_grad():
                next_actions = self.q_networks[agent_id](next_states).argmax(1)
                next_q = self.target_networks[agent_id](next_states).gather(
                    1, next_actions.unsqueeze(1))
                target_q = rewards + self.config.gamma * next_q.squeeze() * (1 - dones)

            loss = nn.MSELoss()(current_q.squeeze(), target_q)
            self.optimizers[agent_id].zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.q_networks[agent_id].parameters(), 0.5)
            self.optimizers[agent_id].step()
            total_loss += loss.item()
            updated += 1

        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.update_count += 1
        if self.update_count % self.target_update_freq == 0:
            for i in range(self.num_agents):
                self.target_networks[i].load_state_dict(self.q_networks[i].state_dict())

        return total_loss / max(updated, 1)

    def save(self, path: str):
        torch.save({
            'q_networks': [net.state_dict() for net in self.q_networks],
            'config': self.config,
            'epsilon': self.epsilon
        }, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location='cpu')
        for i, net in enumerate(self.q_networks):
            net.load_state_dict(checkpoint['q_networks'][i])
        self.epsilon = checkpoint.get('epsilon', self.epsilon_end)


def train_cmappo(agent: CMAPPOAgent,
                  env,
                  num_episodes: int = 100,
                  update_interval: int = 50,
                  verbose: bool = True) -> List[float]:
    """
    训练CMA-PPO (Algorithm 4)

    论文Algorithm 4: 每T步更新一次策略 (Line 11-14)
    代码实现: 每update_interval个subframe更新一次

    参数:
        agent: CMA-PPO智能体
        env: 仿真环境
        num_episodes: 训练轮次
        update_interval: 每隔多少步更新一次 (默认50)
        verbose: 是否打印进度

    返回:
        每个episode的累积奖励
    """
    episode_rewards = []

    for episode in range(num_episodes):
        observations = env.reset()
        total_reward = 0
        done = False
        step_count = 0

        while not done:
            actions, log_probs, value = agent.select_actions(observations)
            action_dicts = agent.decode_actions(actions)
            next_observations, reward, done, info = env.step(action_dicts)

            agent.store_experiences(
                observations, actions, reward,
                next_observations, done, log_probs, value
            )

            total_reward += reward
            observations = next_observations
            step_count += 1

            # Algorithm 4 Line 11-14: 每T步更新一次
            if step_count % update_interval == 0 and len(agent.buffers[0]) >= agent.config.batch_size:
                agent.update()

        # episode结束时也更新一次（处理剩余经验）
        if len(agent.buffers[0]) > 0:
            agent.update()

        episode_rewards.append(total_reward)

        if verbose and (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            print(f"Episode {episode + 1}/{num_episodes}, "
                  f"Avg Reward (last 10): {avg_reward:.2f}")

    return episode_rewards


def train_multi_ddqn(agent: MultiAgentDDQN,
                      env,
                      num_episodes: int = 100,
                      verbose: bool = True) -> List[float]:
    """训练多智能体DDQN（每个智能体独立Q网络）"""
    episode_rewards = []
    for episode in range(num_episodes):
        observations = env.reset()
        total_reward = 0
        done = False

        while not done:
            action_indices = []
            action_dicts = []
            for aid in range(agent.num_agents):
                idx = agent.select_action(aid, observations[aid])
                action_indices.append(idx)
                action_dicts.append(agent.decode_action(idx))

            next_observations, reward, done, info = env.step(action_dicts)

            for aid in range(agent.num_agents):
                agent.buffers[aid].push(
                    observations[aid], action_indices[aid],
                    reward, next_observations[aid], done, 0, 0
                )

            agent.update()
            total_reward += reward
            observations = next_observations

        episode_rewards.append(total_reward)
        if verbose and (episode + 1) % 10 == 0:
            avg = np.mean(episode_rewards[-10:])
            print(f"DDQN Episode {episode + 1}/{num_episodes}, "
                  f"Avg Reward (last 10): {avg:.2f}")

    return episode_rewards


def train_cddqn(agent: CDDQNAgent,
                 env,
                 num_agents: int = 4,
                 num_episodes: int = 100,
                 verbose: bool = True) -> List[float]:
    """训练CMA-DDQN (多智能体版本)"""
    episode_rewards = []

    for episode in range(num_episodes):
        observations = env.reset()  # List[np.ndarray], 每个Agent一个观测
        total_reward = 0
        done = False

        while not done:
            # 每个Agent独立选择动作
            action_indices = []
            action_dicts = []
            for agent_id in range(num_agents):
                action_idx = agent.select_action(observations[agent_id])
                action_indices.append(action_idx)
                action_dicts.append(agent.decode_action(action_idx))

            # 执行动作
            next_observations, reward, done, info = env.step(action_dicts)

            # 每个Agent用自己的action存入replay buffer
            for agent_id in range(num_agents):
                agent.buffer.push(
                    observations[agent_id], action_indices[agent_id],
                    reward, next_observations[agent_id], done, 0, 0
                )

            # 在线更新
            agent.update()

            total_reward += reward
            observations = next_observations

        episode_rewards.append(total_reward)

        if verbose and (episode + 1) % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            print(f"Episode {episode + 1}/{num_episodes}, "
                  f"Avg Reward (last 10): {avg_reward:.2f}")

    return episode_rewards


if __name__ == "__main__":
    # 测试CMA-PPO
    print("=== 测试CMA-PPO (V3完整版) ===")

    config = PPOConfig()
    agent = CMAPPOAgent(config)

    print(f"Agent数量: {config.num_agents}")
    print(f"状态维度: {config.state_dim}")
    print(f"动作维度: {config.action_dim}")

    # 测试动作选择
    observations = [np.random.randn(config.state_dim).astype(np.float32)
                    for _ in range(config.num_agents)]

    actions, log_probs, value = agent.select_actions(observations)

    print(f"\n观测数量: {len(observations)}")
    print(f"动作数量: {len(actions)}")
    print(f"动作示例: {actions[0]}")
    print(f"对数概率: {log_probs}")
    print(f"状态价值: {value:.4f}")

    # 解码动作
    action_dicts = agent.decode_actions(actions)
    print(f"\n解码后的动作:")
    for i, ad in enumerate(action_dicts):
        print(f"  Agent {i}: {ad}")
