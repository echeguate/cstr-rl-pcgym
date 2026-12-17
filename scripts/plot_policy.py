import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from src.agents.qlearning_discrete import StateDiscretizer
from src.envs.cstr_wrapper import DiscreteCSTRWrapper

root = Path(__file__).resolve().parents[1]
result = json.loads((root / "results/raw/final_evaluation.json").read_text())
cfg, method = result["config"], result["metodos"]["qlearning"]
ranked = sorted(method["corridas"], key=lambda run: np.mean([e["retorno"] for e in run["evaluacion"]]))
run = ranked[len(ranked) // 2]
with np.load(root / run["modelo"]) as weights:
    q = weights["q"]
env = DiscreteCSTRWrapper()
grid = StateDiscretizer(env.observation_space, cfg["methods"]["qlearning"]["n_bins"])
seed = cfg["seeds"]["eval"][0]
obs, _ = env.reset(seed=seed)
rows = [(0, float(obs[0]), float(obs[1]), env.unwrapped.SP["Ca"][0], None, 0.)]
for step, setpoint in enumerate(env.unwrapped.SP["Ca"][1:], start=1):
    action = int(q[grid.encode(obs)].argmax())
    obs, reward, terminated, truncated, _ = env.step(action)
    rows.append((step, float(obs[0]), float(obs[1]), setpoint, float(env.action(action)[0]), float(reward)))
    if terminated or truncated:
        break
assert np.isclose(sum(row[-1] for row in rows), run["evaluacion"][0]["retorno"], atol=1e-14)
payload = dict(semilla_train=run["seed"], semilla_eval=seed, columnas=["paso", "Ca_mol_L", "T_K", "consigna_mol_L", "Tc_K", "recompensa"], trayectoria=rows)
(root / "results/raw/policy_rollout.json").write_text(json.dumps(payload) + "\n")

fig, (policy, follow) = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
target = obs.dtype.type(env.unwrapped.SP["Ca"][-1])
index = grid.encode([obs[0], obs[1], target])[2]
table = q[:, :, index, :]
temperature = env.temperaturas.ravel()
mesh = policy.pcolormesh(*[np.r_[low, cuts, high] for low, cuts, high in zip(env.observation_space.low[:2], grid.edges[:2], env.observation_space.high[:2])],
                         np.ma.masked_where(~np.any(table != 0, axis=-1), temperature[table.argmax(axis=-1)]).T,
                         cmap="viridis", vmin=temperature.min(), vmax=temperature.max())
fig.colorbar(mesh, ax=policy, label="Temperatura de camisa [K]")
policy.set(xlabel="Concentración [mol/L]", ylabel="Temperatura del tanque [K]", title=f"Política a {target:.2f} mol/L · semilla {run['seed']}")
steps, concentration, _, setpoint, _, _ = zip(*rows)
follow.plot(steps, concentration, label="Q-learning (n=1)")
follow.step(steps, setpoint, where="post", linestyle="--", label="Consigna")
follow.set(xlabel="Paso de simulación", ylabel="Concentración [mol/L]", title=f"Seguimiento · evaluación {seed}")
follow.legend()
env.close()
for ext in ("pdf", "png"):
    fig.savefig(root / f"results/figures/fig3_policy_heatmap_and_rollout.{ext}", dpi=240)
