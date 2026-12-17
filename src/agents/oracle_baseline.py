import json
from pathlib import Path
import numpy as np
import yaml
from pcgym.oracle import oracle
from src.envs.cstr_wrapper import DiscreteCSTRWrapper
from src.utils.seeding import seed_episode

def evaluate(seeds=None, *, save=True):
    root = Path(__file__).resolve().parents[2]
    if seeds is None:
        seeds = yaml.safe_load((root / "configs/baseline_random.yaml").read_text())["seeds"]["eval"]
    env = DiscreteCSTRWrapper().unwrapped
    episodes = []
    for seed in seeds:
        obs, _ = seed_episode(env, seed)
        controller, _ = oracle(env, env.env_params).setup_mpc()
        controller.x0 = obs[:env.Nx_oracle]
        controller.t0 = env.dt  # pcgym busca la consigna en int(t / dt - 1).
        parameter_at = controller.p_fun
        controller.p_fun = lambda time: parameter_at(np.asarray(time).item())
        controller.set_initial_guess()
        rows = []
        while True:
            action = controller.make_step(obs[:env.Nx_oracle]).ravel()
            if not controller.solver_stats["success"]:
                raise RuntimeError(controller.solver_stats["return_status"])
            obs, reward, terminated, truncated, _ = env.step(action)
            rows.append(dict(paso=env.t, Tc_K=action.item(), Ca_mol_L=float(obs[0]),
                             T_K=float(obs[1]), consigna=env.SP["Ca"][env.t], recompensa=float(reward)))
            if terminated or truncated:
                break
        episodes.append(dict(seed=seed, retorno=sum(row["recompensa"] for row in rows), trayectoria=rows))
    returns = [episode["retorno"] for episode in episodes]
    result = dict(episodios=episodes, media=float(np.mean(returns)), sigma=float(np.std(returns)))
    if save:
        (root / "results/raw/baseline_oracle.json").write_text(json.dumps(result, indent=2) + "\n")
    return result

if __name__ == "__main__": evaluate()
