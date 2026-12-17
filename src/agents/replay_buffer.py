from collections import deque
from random import Random
from typing import NamedTuple

import numpy as np


class Transition(NamedTuple):
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    terminated: bool
    truncated: bool


class ReplayBuffer:
    def __init__(self, capacity, seed):
        if capacity < 1:
            raise ValueError("La capacidad debe ser positiva")
        self.memory = deque(maxlen=capacity)
        self.rng = Random(seed)

    def __len__(self):
        return len(self.memory)

    def push(self, state, action, reward, next_state, terminated, truncated):
        self.memory.append(Transition(state.copy(), action, reward, next_state.copy(),
                                      terminated, truncated))

    def sample(self, batch_size):
        if not 1 <= batch_size <= len(self):
            raise ValueError("El minilote debe caber en la memoria disponible")
        return self.rng.sample(self.memory, batch_size)
