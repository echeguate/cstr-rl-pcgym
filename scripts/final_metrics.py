import csv
import json
from pathlib import Path

import numpy as np
import yaml

root = Path(__file__).resolve().parents[1]
data = json.loads((root / "results/raw/final_evaluation.json").read_text())["metodos"]
steps = yaml.safe_load((root / "configs/env_cstr.yaml").read_text())["env"]["N"] - 1
cfg = yaml.safe_load((root / "configs/final_metrics.yaml").read_text())["sample_efficiency"]
threshold, window = data[cfg["baseline"]]["media"], cfg["window_episodes"]
labels = dict(qlearning="Q-learning", dqn="DQN", double_dqn="Double DQN", aleatorio="Aleatorio", oraculo="Oráculo")
rows, latex_rows = [], []
for key, data_method in data.items():
    runs = data_method.get("corridas", [])
    episodes = [run["evaluacion"] for run in runs] if runs else [[ep] for ep in data_method["episodios"]]
    rmse = [np.mean([np.sqrt(-ep["retorno"] / steps) for ep in group]) for group in episodes]
    hits = []
    for run in runs:
        smooth = np.convolve(run["entrenamiento"], np.ones(window) / window, "valid")
        crossed = np.flatnonzero(smooth > threshold)
        if crossed.size:
            hits.append(int(crossed[0] + window))
    cpu = np.mean([r["cpu_s"] for r in runs]) if runs else data_method["cpu_s"] / len(episodes)
    median = f"{np.median(hits):.0f}" if hits else ""
    rows.append(dict(metodo=labels[key], retorno_media=f'{data_method["media"]:.5f}', retorno_sigma=f'{data_method["sigma"]:.5f}',
                     rmse_media_mol_L=f"{np.mean(rmse):.5f}", rmse_sigma_mol_L=f"{np.std(rmse):.5f}",
                     episodios_mediana=median, semillas_superan=len(hits) if runs else "", cpu_s=f"{cpu:.2f}"))
    r = rows[-1]
    latex_rows.append(f'{r["metodo"]} & ${r["retorno_media"]} \\pm {r["retorno_sigma"]}$ & ${r["rmse_media_mol_L"]} \\pm {r["rmse_sigma_mol_L"]}$ & '
                      + (f"{median} ({len(hits)}/{len(runs)})" if hits else "--") + f' & {r["cpu_s"]} ' + r'\\')
with (root / "results/raw/final_metrics_table.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
header = r"\begin{tabular}{lrrrr}\toprule Método & Retorno & RMSE [mol/L] & Episodios & CPU [s] \\ \midrule"
(root / "report/final_metrics_table.tex").write_text("\n".join([header, *latex_rows, r"\bottomrule\end{tabular}"]) + "\n")
