import numpy as np


def epsilon_for_episode(episode, episodes, exploration, *, evaluation=False):
    """Calcula ε para un episodio contado desde cero."""
    if evaluation:
        return 0.0
    start = exploration["epsilon_max"]
    floor = exploration["epsilon_min"]
    fraction = exploration["decay_fraction"]
    if not (0 < floor <= start <= 1 and 0 < fraction <= 1):
        raise ValueError("Revisa los límites de ε y la fracción de decaimiento")
    if episode < 0 or episodes < 1:
        raise ValueError("El índice debe ser no negativo y el total positivo")
    decay_episodes = max(1, round(episodes * fraction))
    if episode >= decay_episodes:
        return floor
    return start * (floor / start) ** (episode / decay_episodes)


def choose_action(q_values, epsilon, rng):
    """Explora uniformemente o escoge el botón de mayor valor Q."""
    if epsilon > 0 and rng.random() < epsilon:
        return int(rng.integers(len(q_values)))
    return int(np.argmax(q_values))
