from copy import deepcopy
import numpy as np
import torch
from torch import nn


class QNetwork(nn.Module):
    """Estima el retorno de cada botón a partir de lecturas en unidades físicas."""

    def __init__(self, observation_space, n_actions, hidden_sizes):
        super().__init__()
        low = torch.tensor(observation_space.low, dtype=torch.float32)
        high = torch.tensor(observation_space.high, dtype=torch.float32)
        self.register_buffer("low", low)
        self.register_buffer("span", high - low)
        first, second = hidden_sizes
        self.layers = nn.Sequential(
            nn.Linear(low.numel(), first),
            nn.ReLU(),
            nn.Linear(first, second),
            nn.ReLU(),
            nn.Linear(second, n_actions),
        )

    def normalize(self, obs):
        values = torch.as_tensor(obs, dtype=self.low.dtype, device=self.low.device)
        return 2 * (values - self.low) / self.span - 1

    def forward(self, obs):
        return self.layers(self.normalize(obs))


class DQNAgent:
    def __init__(self, env, config):
        self.online_net = QNetwork(env.observation_space, env.action_space.n, config["hidden_sizes"])
        self.target_net = deepcopy(self.online_net).requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=config["lr"])
        self.loss_fn = nn.SmoothL1Loss()
        self.use_double_dqn = config.get("use_double_dqn", False)
        self.gamma = config["gamma"]
        self.target_update_freq = config["target_update_freq"]
        self.updates = 0

    def sync_target_network(self):
        self.target_net.load_state_dict(self.online_net.state_dict())

    def train_step(self, batch):
        states, actions, rewards, next_states, terminated, _ = zip(*batch)
        action_indices = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
        predictions = self.online_net(np.stack(states)).gather(1, action_indices).squeeze(1)
        with torch.no_grad():
            following = np.stack(next_states)
            target_values = self.target_net(following)
            if self.use_double_dqn:
                best = self.online_net(following).argmax(dim=1, keepdim=True)
                future = target_values.gather(1, best).squeeze(1)
            else:
                future = target_values.max(dim=1).values
            continuing = ~torch.tensor(terminated, dtype=torch.bool)
            targets = torch.tensor(rewards, dtype=future.dtype) + self.gamma * continuing * future
        loss = self.loss_fn(predictions, targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.target_update_freq == 0:
            self.sync_target_network()
        return loss.item()
