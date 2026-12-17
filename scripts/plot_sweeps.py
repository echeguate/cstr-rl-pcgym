import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path(__file__).resolve().parents[1]
fig, axes = plt.subplot_mosaic([["q", "ddqn"], ["ablation", "ablation"]], figsize=(9, 7), layout="constrained")
for panel, file, row_key, col_key, title in (
    ("q", "sweep_qlearning", "n_bins", "alpha", "Q-learning"),
    ("ddqn", "sweep_ddqn", "lr", "target_update_freq", "Double DQN"),
):
    with (root / f"results/raw/{file}.csv").open(newline="") as stream:
        scores = {(float(r[row_key]), float(r[col_key])): float(r["media"]) for r in csv.DictReader(stream)}
    rows, cols = (sorted({key[i] for key in scores}) for i in range(2))
    values = np.array([[scores[r, c] for c in cols] for r in rows])
    ax = axes[panel]
    image = ax.imshow(values, cmap="Blues", aspect="auto")
    fig.colorbar(image, ax=ax, label="Retorno [(mol/L)²]")
    ax.set(title=f"{title} · evaluación (n=5)", ylabel="Intervalos por variable" if panel == "q" else "Tasa de aprendizaje")
    ax.set_xlabel("Tasa α" if panel == "q" else "Actualizaciones entre copias")
    ax.set_xticks(range(len(cols)), [f"{v:g}" for v in cols])
    ax.set_yticks(range(len(rows)), [f"{v:g}" for v in rows])
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=8,
                color="white" if image.norm(value) > 0.62 else "black")
data = json.loads((root / "results/raw/ablation_study.json").read_text())
ax = axes["ablation"]
labels = ["Double DQN\ncompleto", "DQN estándar", "Copia en cada\nactualización", "Ventana de 64\ntransiciones"]
ax.errorbar(labels, [d["media"] for d in data.values()], yerr=[d["sigma"] for d in data.values()], fmt="o", capsize=4)
ax.set(title="Ablación · evaluación voraz, media ± desviación típica (n=5)", ylabel="Retorno acumulado [(mol/L)²]")
ax.grid(axis="y", alpha=0.25)
for ext in ("pdf", "png"):
    fig.savefig(root / f"results/figures/fig2_sweeps_and_ablation.{ext}", dpi=240)
