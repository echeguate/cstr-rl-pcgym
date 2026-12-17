import json
from pathlib import Path
import numpy as np
import yaml
from src.envs.cstr_wrapper import DiscreteCSTRWrapper
from src.utils.seeding import seed_episode

def evaluate(seeds=None, *, save=True):
    root = Path(__file__).resolve().parents[2]
    if seeds is None:
        seeds = yaml.safe_load((root / "configs/baseline_random.yaml").read_text())["seeds"]["eval"]
    env = DiscreteCSTRWrapper()
    episodes = []
    for seed in seeds:
        seed_episode(env, seed)
        total = 0.0
        while True:
            obs, reward, terminated, truncated, _ = env.step(env.action_space.sample())
            total += float(reward)
            if terminated or truncated:
                break
        episodes.append(dict(seed=seed, retorno=total, Ca_final_mol_L=float(obs[0]), T_final_K=float(obs[1])))
    env.close()
    returns = [row["retorno"] for row in episodes]
    result = dict(episodios=episodes, media=float(np.mean(returns)), sigma=float(np.std(returns)))
    if save:
        (root / "results/raw/baseline_random.json").write_text(json.dumps(result, indent=2) + "\n")
    return result

if __name__ == "__main__":
    evaluate()
