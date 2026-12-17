from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pcgym
import yaml

root = Path(__file__).resolve().parents[1]
cfg = yaml.safe_load((root / "configs/exploracion.yaml").read_text())
params = cfg["env"]
pasos = np.arange(params["N"])
objetivo = np.where(pasos < cfg["cambio"], *cfg["consignas"])
params["SP"] = {"Ca": objetivo.tolist()}
for espacio in ("a_space", "o_space"):
    params[espacio] = {k: np.array(v, dtype=np.float32) for k, v in params[espacio].items()}
params["x0"] = np.array(params["x0"], dtype=np.float32)
env = pcgym.make_env(params)
obs, _ = env.reset(seed=cfg["seed"])
filas = [(0, *obs[:2], objetivo[0], 0.0)]
while True:
    obs, recompensa, terminado, truncado, _ = env.step(np.array([cfg["camisa_K"]]))
    paso = len(filas)
    filas.append((paso, *obs[:2], objetivo[paso], recompensa))
    if terminado or truncado:
        break
paso, ca, temp, consigna, recompensa = np.array(filas).T
np.savetxt(root / "results/raw/exploracion.csv", filas, delimiter=",", header="paso,Ca_mol_L,T_K,consigna_mol_L,recompensa", comments="")
fig, (a, b) = plt.subplots(2, sharex=True, layout="constrained")
a.plot(paso, ca, label="Reactor")
a.step(paso, consigna, where="post", linestyle="--", label="Consigna")
a.set_ylabel("Concentración [mol/L]")
a.legend()
b.plot(paso, temp, label=f"Tanque · Tc = {cfg['camisa_K']} K · n=1")
b.set(xlabel="Paso de simulación", ylabel="Temperatura [K]")
b.legend()
for ext in ("pdf", "png"): fig.savefig(root / f"results/figures/exploracion.{ext}")
