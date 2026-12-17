import numpy as np
from src.utils.exploration import choose_action, epsilon_for_episode


class StateDiscretizer:
    """Agrupa (Ca, T, consigna) usando los límites físicos del entorno."""

    def __init__(self, observation_space, n_bins):
        if not isinstance(n_bins, int) or isinstance(n_bins, bool) or n_bins < 2:
            raise ValueError("n_bins debe ser un entero de al menos 2")
        if observation_space.shape != (3,):
            raise ValueError("Se necesitan tres coordenadas: Ca, T y consigna")
        self.shape = (n_bins,) * 3
        self.edges = [
            np.linspace(float(low), float(high), n_bins + 1)[1:-1]
            for low, high in zip(observation_space.low, observation_space.high)
        ]

    def encode(self, observation):
        values = np.asarray(observation)
        if values.shape != (3,) or not np.isfinite(values).all():
            raise ValueError("La observación debe contener tres valores finitos")
        return tuple(int(np.digitize(value, cuts)) for value, cuts in zip(values, self.edges))


class QLearningDiscreteAgent:
    def __init__(self, env, config, seed):
        self.config = config
        self.grid = StateDiscretizer(env.observation_space, config["n_bins"])
        self.q = np.zeros((*self.grid.shape, env.action_space.n))
        self.rng = np.random.default_rng(seed)

    def select_action(self, state, epsilon):
        return choose_action(self.q[state], epsilon, self.rng)

    def update(self, state, action, reward, next_state, terminated):
        target = reward + self.config["gamma"] * (1 - terminated) * self.q[next_state].max()
        values = self.q[state]
        values[action] += self.config["alpha"] * (target - values[action])

    def _episode(self, env, seed, epsilon, learning):
        obs, _ = env.reset(seed=seed)
        state = self.grid.encode(obs)
        total = 0.0
        while True:
            action = self.select_action(state, epsilon)
            obs, reward, terminated, truncated, _ = env.step(action)
            next_state = self.grid.encode(obs)
            if learning:
                self.update(state, action, reward, next_state, terminated)
            total += float(reward)
            if terminated or truncated:
                return total
            state = next_state

    def train(self, env, episode, seed=None):
        epsilon = epsilon_for_episode(episode, self.config["episodes"], self.config["exploration"])
        return self._episode(env, seed, epsilon, learning=True)

    def evaluate_greedy(self, env, seed):
        return self._episode(env, seed, 0.0, learning=False)
