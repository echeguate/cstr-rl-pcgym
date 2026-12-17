import json
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import numpy as np
import yaml
from pcgym.integrator import integration_engine
from src.agents.qlearning_discrete import QLearningDiscreteAgent
from src.envs.cstr_wrapper import DiscreteCSTRWrapper
from src.utils.seeding import seed_episode

ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((ROOT / "configs/qlearning_discrete.yaml").read_text())

@lru_cache(maxsize=1)
def cache_integrator():
    integration_engine.discretise_model = lru_cache(maxsize=1)(integration_engine.discretise_model)


def run(seed, config=CONFIG, model_path=None):
    env = DiscreteCSTRWrapper()
    seed_episode(env, seed)
    agent = QLearningDiscreteAgent(env, config, seed)
    # Reutiliza el integrador CasADi para cada modelo y dt dentro de este proceso.
    cache_integrator()
    training = [agent.train(env, i) for i in range(config["episodes"])]
    if model_path is None:
        np.save(ROOT / f"results/models/qlearning_{seed}.npy", agent.q)
    else:
        np.savez_compressed(model_path, q=agent.q)
    evaluations = []
    for test_seed in config["seeds"]["eval"]:
        total = agent.evaluate_greedy(env, test_seed)
        evaluations.append(dict(seed=test_seed, retorno=total))
    env.close()
    return dict(seed=seed, entrenamiento=training, evaluacion=evaluations)

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=len(CONFIG["seeds"]["train"])) as pool:
        runs = list(pool.map(run, CONFIG["seeds"]["train"]))
    scores = [np.mean([e["retorno"] for e in run["evaluacion"]]) for run in runs]
    result = dict(corridas=runs, media=np.mean(scores), sigma=np.std(scores))
    (ROOT / "results/raw/qlearning_discrete_base.json").write_text(json.dumps(result) + "\n")
