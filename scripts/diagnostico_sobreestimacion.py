import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import yaml

root = Path(__file__).resolve().parents[1]
datos = json.loads((root / "results/raw/double_dqn_vs_dqn.json").read_text())
fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 4), layout="constrained")
for ax, sensor in zip(axes, ("limpio", "ftir")):
    for metodo, nombre in (("dqn", "DQN"), ("double_dqn", "Double DQN")):
        gamma = yaml.safe_load((root / f"configs/{metodo}.yaml").read_text())["gamma"]
        curvas = []
        for corrida in datos[f"{metodo}_{sensor}"]["corridas"]:
            episodios = []
            for episodio in corrida["evaluacion"]:
                q, recompensa = np.array(episodio["q_recompensa"]).T
                retorno = np.empty_like(recompensa)
                futuro = 0.0  # Solo se incluyen recompensas observadas hasta el corte.
                for t in reversed(range(len(recompensa))):
                    futuro = recompensa[t] + gamma * futuro
                    retorno[t] = futuro
                episodios.append([q.mean(), retorno.mean()])
            curvas.append(np.mean(episodios, axis=0))
        valores = np.array(curvas)
        ax.errorbar([0, 1], valores.mean(0), yerr=valores.std(0), marker="o", capsize=4, label=f"{nombre} (n={len(curvas)})")
        brecha = valores[:, 0] - valores[:, 1]
        print(sensor, nombre, brecha.mean(), brecha.std())
    ax.set(title="Sensor limpio" if sensor == "limpio" else "Ruido de medida tipo FTIR", xlim=(-0.25, 1.25))
    ax.set_xticks([0, 1], ["Q predicho", "Retorno observado\nhasta el corte"])
    ax.axhline(0, color="gray", linewidth=0.6)
    ax.legend()
axes[0].set_ylabel("Valor descontado [(mol/L)²]")
for extension in ("pdf", "png"):
    fig.savefig(root / f"results/figures/sobreestimacion.{extension}")
