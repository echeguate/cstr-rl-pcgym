import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from os import cpu_count
import numpy as np
import yaml
from scripts.qlearning_base import CONFIG, ROOT, run


def evaluate(job):
    bins, alpha, seed = job
    config = dict(CONFIG, n_bins=bins, alpha=alpha)
    path = ROOT / f"results/models/sweep_qlearning_{bins}_{alpha}_{seed}.npz"
    result = run(seed, config, path)
    returns = {f"retorno_{e['seed']}": e["retorno"] for e in result["evaluacion"]}
    return dict(n_bins=bins, alpha=alpha, seed=seed, **returns,
                retorno_medio=np.mean(list(returns.values())), modelo=str(path.relative_to(ROOT)))


if __name__ == "__main__":
    sweep = yaml.safe_load((ROOT / "configs/sweep_qlearning.yaml").read_text())
    seeds = CONFIG["seeds"]["train"]
    combinations = list(product(sweep["n_bins"], sweep["alpha"]))
    jobs = [(bins, alpha, seed) for bins, alpha in combinations for seed in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=cpu_count()) as pool:
        results = pool.map(evaluate, jobs)
        for bins, alpha in combinations:
            group = [next(results) for _ in seeds]
            means = [row["retorno_medio"] for row in group]
            rows.extend(dict(row, media=np.mean(means), sigma=np.std(means)) for row in group)
            print(f"{bins} × {alpha:g}: {np.mean(means):.6f} ± {np.std(means):.6f}", flush=True)
    with (ROOT / "results/raw/sweep_qlearning.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
