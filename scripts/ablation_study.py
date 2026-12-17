from concurrent.futures import ProcessPoolExecutor
from os import cpu_count

import numpy as np
from scripts.dqn_base import ROOT, json, run, yaml

SPEC = yaml.safe_load((ROOT / "configs/ablation_study.yaml").read_text())
BASE = yaml.safe_load((ROOT / "configs/double_dqn.yaml").read_text())


def evaluate(job):
    name, seed = job
    overrides = {**SPEC["base"], **SPEC["variantes"][name]}
    model = ROOT / f"results/models/ablation_{name}_{seed}.pt"
    result = run(seed, "double_dqn", overrides=overrides, model_path=model)
    return dict(result, modelo=str(model.relative_to(ROOT)))


if __name__ == "__main__":
    seeds = BASE["seeds"]["train"]
    jobs = [(name, seed) for name in SPEC["variantes"] for seed in seeds]
    summary = {}
    with ProcessPoolExecutor(max_workers=cpu_count()) as pool:
        results = pool.map(evaluate, jobs)
        for name, changes in SPEC["variantes"].items():
            runs = [next(results) for _ in seeds]
            scores = [np.mean([e["retorno"] for e in r["evaluacion"]]) for r in runs]
            summary[name] = dict(config={**BASE, **SPEC["base"], **changes},
                                 corridas=runs, media=np.mean(scores), sigma=np.std(scores))
            print(name, np.mean(scores), np.std(scores), flush=True)
    (ROOT / "results/raw/ablation_study.json").write_text(json.dumps(summary) + "\n")
