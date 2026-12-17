from functools import partial
from scripts.dqn_base import CONFIG, ROOT, ProcessPoolExecutor, json, np, run

if __name__ == "__main__":
    results = {}
    seeds = CONFIG["seeds"]["train"]
    for method in ("dqn", "double_dqn"):
        for sensor in (None, "ftir"):
            label = f"{method}_{sensor or 'limpio'}"
            with ProcessPoolExecutor(max_workers=len(seeds)) as pool:
                runs = list(pool.map(partial(run, method=method, sensor=sensor), seeds))
            summary = {}
            for metric in ("retorno", "q_medio"):
                scores = [np.mean([e[metric] for e in r["evaluacion"]]) for r in runs]
                summary[metric] = dict(media=np.mean(scores), sigma=np.std(scores))
            results[label] = dict(resumen=summary, corridas=runs)
            print(label, summary, flush=True)
    (ROOT / "results/raw/double_dqn_vs_dqn.json").write_text(json.dumps(results) + "\n")
