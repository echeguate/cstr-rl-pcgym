import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WINDOW = 50  # Episodios por punto de la figura.
data = json.loads((ROOT / "results/raw/final_evaluation.json").read_text())["metodos"]

fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
for key, label, color, style in (
    ("qlearning", "Q-learning", "#0072B2", "-"),
    ("dqn", "DQN", "#D55E00", "--"),
    ("double_dqn", "Double DQN", "#009E73", "-."),
):
    returns = np.asarray([run["entrenamiento"] for run in data[key]["corridas"]])
    starts = np.arange(0, returns.shape[1], WINDOW)
    lengths = np.diff(np.append(starts, returns.shape[1]))
    blocks = np.add.reduceat(returns, starts, axis=1) / lengths
    episodes = starts + (lengths + 1) / 2
    mean, std = blocks.mean(axis=0), blocks.std(axis=0)
    ax.plot(episodes, mean, style, color=color, label=f"{label} (n={len(returns)})")
    ax.fill_between(episodes, mean - std, mean + std, color=color, alpha=0.15)
    print(f"{label}: {mean[0]:.5f} → {mean[-1]:.5f} ± {std[-1]:.5f}")

for key, label, color in (("aleatorio", "Aleatorio", "#666666"), ("oraculo", "Oráculo", "#982A75")):
    baseline = data[key]
    mean, std = baseline["media"], baseline["sigma"]
    ax.axhline(mean, color=color, linestyle=":", label=f"{label}, ref. (n={len(baseline['episodios'])})")
    ax.axhspan(mean - std, mean + std, color=color, alpha=0.12)

ax.set(xlabel="Episodio de entrenamiento", ylabel="Retorno acumulado [(mol/L)²]",
       title=f"CSTR · Bloques de {WINDOW} episodios · Media ± desviación típica")
ax.legend(loc="lower right", fontsize=9, ncols=2)
for extension in ("pdf", "png"):
    fig.savefig(ROOT / f"results/figures/fig1_learning_curves.{extension}", dpi=240)
