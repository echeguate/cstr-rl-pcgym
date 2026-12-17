import random
import numpy as np
import torch

def seed_episode(env, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    env.action_space.seed(seed)
    return env.reset(seed=seed)
