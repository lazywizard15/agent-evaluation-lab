from __future__ import annotations
from collections import deque
import random
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from .base import Policy
from .heuristic import SafeHeuristicPolicy
from ..env import AgentEvalEnv

class QNetwork(nn.Module):
    def __init__(self, state_dim: int, action_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, 96), nn.ReLU(),
            nn.Linear(96, 96), nn.ReLU(),
            nn.Linear(96, action_dim),
        )
    def forward(self, x):
        return self.net(x)

@dataclass
class Transition:
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool

class ReplayBuffer:
    def __init__(self, capacity: int = 30000, seed: int = 0):
        self.buf = deque(maxlen=capacity)
        self.rng = random.Random(seed)
    def add(self, t: Transition) -> None:
        self.buf.append(t)
    def sample(self, n: int) -> list[Transition]:
        return self.rng.sample(self.buf, n)
    def __len__(self) -> int:
        return len(self.buf)

class DQNPolicy(Policy):
    def __init__(self, network: QNetwork, device: str = "cpu"):
        self.network = network.to(device).eval()
        self.device = device
        self.fallback = SafeHeuristicPolicy()
    def act(self, state: tuple[int, ...]) -> int:
        with torch.no_grad():
            x = torch.from_numpy(normalize_state(state)[None, :]).to(self.device)
            return int(self.network(x).argmax(dim=1).item())

def normalize_state(state: tuple[int, ...]) -> np.ndarray:
    scales = np.array([5,3,3,3,1,1,1,1,1,1,1,1,1,15], dtype=np.float32)
    return np.asarray(state, dtype=np.float32) / scales

def train_dqn(
    env: AgentEvalEnv,
    episodes: int = 3500,
    seed: int = 123,
    batch_size: int = 64,
    gamma: float = 0.96,
    lr: float = 8e-4,
    target_sync: int = 200,
    device: str = "cpu",
) -> QNetwork:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    state_dim = len(env.reset())
    action_dim = env.action_space_n
    online = QNetwork(state_dim, action_dim).to(device)
    target = QNetwork(state_dim, action_dim).to(device)
    target.load_state_dict(online.state_dict())
    opt = torch.optim.Adam(online.parameters(), lr=lr)
    replay = ReplayBuffer(seed=seed)
    steps = 0
    for ep in range(episodes):
        state = env.reset()
        done = False
        frac = ep / max(1, episodes - 1)
        epsilon = max(0.04, 0.90 * (1 - frac))
        while not done:
            s = normalize_state(state)
            if random.random() < epsilon:
                action = random.randrange(action_dim)
            else:
                with torch.no_grad():
                    x = torch.from_numpy(s[None, :]).to(device)
                    action = int(online(x).argmax(dim=1).item())
            next_state, reward, done, _ = env.step(action)
            replay.add(Transition(s, action, reward, normalize_state(next_state), done))
            state = next_state; steps += 1
            if len(replay) >= batch_size:
                batch = replay.sample(batch_size)
                states = torch.tensor(np.stack([b.state for b in batch]), dtype=torch.float32, device=device)
                actions = torch.tensor([b.action for b in batch], dtype=torch.long, device=device)
                rewards = torch.tensor([b.reward for b in batch], dtype=torch.float32, device=device)
                next_states = torch.tensor(np.stack([b.next_state for b in batch]), dtype=torch.float32, device=device)
                dones = torch.tensor([b.done for b in batch], dtype=torch.float32, device=device)
                q = online(states).gather(1, actions[:,None]).squeeze(1)
                with torch.no_grad():
                    next_q = target(next_states).max(dim=1).values
                    y = rewards + gamma * next_q * (1 - dones)
                loss = nn.functional.smooth_l1_loss(q, y)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(online.parameters(), 2.0); opt.step()
            if steps % target_sync == 0:
                target.load_state_dict(online.state_dict())
    return online.cpu()
