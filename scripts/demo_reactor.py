import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

parser = argparse.ArgumentParser(description="Reproduce el episodio guardado de Q-learning")
parser.add_argument("--live", action="store_true", help="Muestra la reproducción en una ventana")
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
record = json.loads((root / "results/raw/policy_rollout.json").read_text())
steps, concentration, tank, target, jacket, _ = np.asarray(record["trayectoria"], dtype=float).T
fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.1, 4.7), sharex=True, layout="constrained")
top.step(steps, target, where="post", linestyle="--", color="#D55E00", label="Consigna")
line, = top.plot([], [], color="#0072B2", label="Concentración observada")
act, = bottom.step([], [], where="mid", color="#008566", label="Camisa aplicada")
top.set(ylim=(concentration.min() - .004, target.max() + .009), ylabel="Concentración [mol/L]")
bottom.set(xlim=(steps[0], steps[-1]), ylim=(np.nanmin(jacket) - .5, np.nanmax(jacket) + .5),
           ylabel="Temperatura de camisa [K]", xlabel="Paso de simulación")
top.legend(loc="lower right")
bottom.legend(loc="lower right")
title = fig.suptitle("")

def frame(i):
    line.set_data(steps[:i+1], concentration[:i+1])
    act.set_data(steps[1:i+1], jacket[1:i+1])
    title.set_text(f"Q-learning · Paso {i}/{int(steps[-1])} · Tanque a {tank[i]:.2f} K")
    return line, act, title

animation = FuncAnimation(fig, frame, frames=len(steps), interval=100, repeat=True)
if args.live:
    plt.show()
else:
    animation.save(root / "results/figures/demo_reactor.gif", writer=PillowWriter(fps=10), dpi=95)
