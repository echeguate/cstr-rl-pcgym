from concurrent.futures import ProcessPoolExecutor
from time import process_time

import numpy as np
from scripts import dqn_base, qlearning_base
from scripts.qlearning_base import ROOT, json, yaml
from src.agents import oracle_baseline, random_baseline

SPEC = yaml.safe_load((ROOT / "configs/final_evaluation.yaml").read_text())


def evaluate(job):
    method, seed = job
    shared = dict(seeds=SPEC["seeds"], episodes=SPEC["episodes"], **SPEC["methods"][method])
    start = process_time()
    if method == "qlearning":
        path = ROOT / f"results/models/final_{method}_{seed}.npz"
        run = qlearning_base.run(seed, {**qlearning_base.CONFIG, **shared}, path)
    else:
        path = ROOT / f"results/models/final_{method}_{seed}.pt"
        run = dqn_base.run(seed, method, overrides=shared, model_path=path)
    return dict(run, cpu_s=process_time() - start, modelo=str(path.relative_to(ROOT)))


if __name__ == "__main__":
    methods, seeds = SPEC["methods"], SPEC["seeds"]
    results = {}
    jobs = [(method, seed) for method in methods for seed in seeds["train"]]
    with ProcessPoolExecutor(max_workers=2 * len(seeds["train"])) as pool:
        runs = pool.map(evaluate, jobs)
        for method in methods:
            group = [next(runs) for _ in seeds["train"]]
            scores = [np.mean([e["retorno"] for e in r["evaluacion"]]) for r in group]
            results[method] = dict(corridas=group, media=np.mean(scores), sigma=np.std(scores))
            print(method, results[method]["media"], flush=True)
    for name, baseline in (("aleatorio", random_baseline), ("oraculo", oracle_baseline)):
        start = process_time()
        results[name] = dict(baseline.evaluate(seeds["eval"], save=False), cpu_s=process_time() - start)
    (ROOT / "results/raw/final_evaluation.json").write_text(json.dumps(dict(config=SPEC, metodos=results)) + "\n")
