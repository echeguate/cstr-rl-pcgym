import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from os import cpu_count

import numpy as np
import yaml
from scripts.dqn_base import ROOT, run


def evaluate(job):
    lr, frequency, seed = job
    settings = dict(lr=lr, target_update_freq=frequency)
    model = ROOT / f"results/models/sweep_ddqn_{lr:g}_{frequency}_{seed}.pt"
    result = run(seed, "double_dqn", overrides=settings, model_path=model)
    returns = {f"retorno_{e['seed']}": e["retorno"] for e in result["evaluacion"]}
    return dict(**settings, seed=seed, **returns,
                retorno_medio=np.mean(list(returns.values())), modelo=str(model.relative_to(ROOT)))


if __name__ == "__main__":
    sweep = yaml.safe_load((ROOT / "configs/sweep_ddqn.yaml").read_text())
    base = yaml.safe_load((ROOT / "configs/double_dqn.yaml").read_text())
    seeds = base["seeds"]["train"]
    combinations = list(product(sweep["lr"], sweep["target_update_freq"]))
    jobs = [(lr, frequency, seed) for lr, frequency in combinations for seed in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=cpu_count()) as pool:
        results = pool.map(evaluate, jobs)
        for lr, frequency in combinations:
            group = [next(results) for _ in seeds]
            scores = [row["retorno_medio"] for row in group]
            rows.extend(dict(row, media=np.mean(scores), sigma=np.std(scores)) for row in group)
            print(f"{lr:g} × {frequency}: {np.mean(scores):.6f} ± {np.std(scores):.6f}", flush=True)
    with (ROOT / "results/raw/sweep_ddqn.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
