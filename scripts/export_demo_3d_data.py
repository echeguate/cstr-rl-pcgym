"""Actualiza los datos incrustados del visor con python -m scripts.export_demo_3d_data."""
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml
from pcgym.model_classes import cstr

from src.agents.dqn import QNetwork
from src.agents.qlearning_discrete import StateDiscretizer
from src.envs.cstr_wrapper import DiscreteCSTRWrapper
from src.utils.seeding import seed_episode

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results/raw"
VIEW = ROOT / "demo/reactor_cstr_3d.html"


def policy(env, name, run, params):
    weights = ROOT / run["modelo"]
    if name == "qlearning":
        grid = StateDiscretizer(env.observation_space, params["n_bins"])
        with np.load(weights) as data:
            table = data["q"]
        return lambda obs: int(table[grid.encode(obs)].argmax())
    config = yaml.safe_load((ROOT / f"configs/{name}.yaml").read_text())
    net = QNetwork(env.observation_space, env.action_space.n, config["hidden_sizes"])
    net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    net.eval()
    return lambda obs: int(net(obs).argmax())


def pack(rows, reference, train=None):
    total = sum(row[5] for row in rows)
    if not math.isclose(total, reference["retorno"], abs_tol=1e-12):
        raise ValueError(f"Retorno distinto del guardado para {train}: {total}")
    return dict(rows=rows, train=train, retorno=total, rmse=math.sqrt(-total / (len(rows)-1)))


@torch.inference_mode()
def export():
    final = json.loads((RAW / "final_evaluation.json").read_text())
    config = final["config"]
    seed = config["seeds"]["eval"][0]
    env = DiscreteCSTRWrapper()
    plant = env.unwrapped
    targets = plant.SP["Ca"]
    episodes = {}

    def matching(records):
        return next(r for r in records if r["seed"] == seed)

    for name in [*config["methods"], "oraculo", "aleatorio"]:
        obs, _ = seed_episode(env, seed)
        rows = [[0, float(obs[0]), float(obs[1]), targets[0], None, 0.0]]
        train = None
        if name == "oraculo":
            ref = matching(json.loads((RAW / "baseline_oracle.json").read_text())["episodios"])
            rows.extend([r["paso"], r["Ca_mol_L"], r["T_K"], r["consigna"], r["Tc_K"],
                         r["recompensa"]] for r in ref["trayectoria"])
        else:
            result = final["metodos"][name]
            if name == "aleatorio":
                ref = matching(result["episodios"])
                choose = lambda obs: env.action_space.sample()
            else:
                runs = result["corridas"]
                # Mismo criterio representativo de la figura de política para los tres métodos.
                ranked = sorted(runs, key=lambda r: np.mean([e["retorno"] for e in r["evaluacion"]]))
                run = ranked[len(ranked) // 2]
                train = run["seed"]
                ref = matching(run["evaluacion"])
                choose = policy(env, name, run, config["methods"][name])
            for t in range(1, plant.N):
                action = choose(obs)
                obs, reward, terminated, truncated, _ = env.step(action)
                rows.append([t, float(obs[0]), float(obs[1]), targets[t],
                             float(env.action(action)[0]), float(reward)])
                if terminated or truncated:
                    break
        if [r[0] for r in rows] != list(range(plant.N)) or [r[3] for r in rows] != list(targets):
            raise ValueError(f"Trayectoria incompleta o consigna incorrecta: {name}")
        episodes[name] = pack(rows, ref, train)
        print(name, train, len(rows), episodes[name]["retorno"], episodes[name]["rmse"])
    model = cstr()
    constants = {k: getattr(model, k) for k in "q V rho C deltaHr EA_over_R k0 UA Ti Caf".split()}
    payload = dict(seed=seed, dt=plant.dt, actions=env.temperaturas.ravel().tolist(),
                   model=constants, episodes=episodes)
    env.close()
    marker = '<script id="data" type="application/json">'
    before, old = VIEW.read_text().split(marker)
    _, after = old.split("</script>", 1)
    encoded = json.dumps(payload, allow_nan=False, separators=(",", ":"))
    VIEW.write_text(before + marker + encoded + "</script>" + after)


if __name__ == "__main__":
    export()
