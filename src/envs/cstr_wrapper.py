from pathlib import Path
import gymnasium as gym
import numpy as np
import pcgym
import yaml

class DiscreteCSTRWrapper(gym.ActionWrapper):
    def __init__(self, config=Path(__file__).resolve().parents[2] / "configs/env_cstr.yaml", *, sensor=None):
        cfg = yaml.safe_load(Path(config).read_text())
        params = cfg["env"]
        params["SP"] = {"Ca": np.where(np.arange(params["N"]) < cfg["cambio"], *cfg["consignas"]).tolist()}
        params["x0"] = np.asarray(params["x0"], dtype=np.float32)
        for key in ("a_space", "o_space"):
            params[key] = {k: np.asarray(v, dtype=np.float32) for k, v in params[key].items()}
        super().__init__(pcgym.make_env(params))
        box = self.env.action_space
        self.temperaturas = np.linspace(box.low, box.high, cfg["acciones"], dtype=box.dtype)
        self.action_space = gym.spaces.Discrete(len(self.temperaturas))
        self.obs_noise_std = cfg["obs_noise_std"]
        if sensor is not None:
            self.obs_noise_std = cfg["sensor_noise_std"][sensor]
        if not np.isfinite(self.obs_noise_std) or self.obs_noise_std < 0:
            raise ValueError("La desviación del sensor debe ser finita y no negativa")
        self.sensor_rng = np.random.default_rng()

    def action(self, accion):
        if not self.action_space.contains(accion):
            raise ValueError(f"Acción fuera de rango: {accion}")
        return self.temperaturas[int(accion)].copy()

    def lectura(self, obs):
        medida = obs.copy()
        medida[0] += self.sensor_rng.normal(0, self.obs_noise_std)
        return medida
    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.sensor_rng = np.random.default_rng(seed)
        obs, info = self.env.reset(seed=seed, options=options)
        return self.lectura(obs), info
    def step(self, accion):
        obs, r, fin, trunc, info = super().step(accion)
        horizonte = self.env.t == self.env.N - 1
        return self.lectura(obs), r, fin and not horizonte, trunc or horizonte, info
