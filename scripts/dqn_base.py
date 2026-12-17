from scripts.qlearning_base import ROOT, ProcessPoolExecutor, cache_integrator, json, np, yaml
from src.agents.dqn import DQNAgent, torch
from src.agents.replay_buffer import ReplayBuffer
from src.envs.cstr_wrapper import DiscreteCSTRWrapper
from src.utils.exploration import choose_action, epsilon_for_episode
from src.utils.seeding import seed_episode
CONFIG = yaml.safe_load((ROOT / "configs/dqn.yaml").read_text())

def run(seed, method="dqn", sensor=None, *, overrides=None, model_path=None):
    config = yaml.safe_load((ROOT / f"configs/{method}.yaml").read_text())
    if overrides is not None:
        config.update(overrides)
    torch.set_num_threads(1)
    cache_integrator()
    env = DiscreteCSTRWrapper(sensor=sensor)
    seed_episode(env, seed)
    agent = DQNAgent(env, config)
    replay = ReplayBuffer(config["buffer_capacity"], seed)
    rng = np.random.default_rng(seed)
    training, evaluation, steps = [], [], 0
    def episode(epsilon, learning, reset_seed=None):
        state, _ = env.reset(seed=reset_seed)
        trajectory = []
        total = 0.0
        nonlocal steps
        while True:
            with torch.no_grad():
                values = agent.online_net(state).numpy()
                action = choose_action(values, epsilon, rng)
            following, reward, terminal, truncated, _ = env.step(action)
            if learning:
                replay.push(state, action, reward, following, terminal, truncated)
                steps += 1
                if steps % config["train_every"] == 0 and len(replay) >= config["batch_size"]:
                    agent.train_step(replay.sample(config["batch_size"]))
            else:
                trajectory.append((float(values[action]), float(reward)))
            state = following
            total += float(reward)
            if terminal or truncated:
                if learning:
                    return total
                return dict(seed=reset_seed, retorno=total, q_medio=np.mean([q for q, _ in trajectory]),
                            q_recompensa=trajectory)
    for i in range(config["episodes"]):
        training.append(episode(epsilon_for_episode(i, config["episodes"], config["exploration"]), True))
    for test_seed in config["seeds"]["eval"]:
        evaluation.append(episode(0.0, False, test_seed))
    prefix = f"{method}_{sensor}" if sensor else method
    path = model_path if model_path is not None else ROOT / f"results/models/{prefix}_{seed}.pt"
    torch.save(agent.online_net.state_dict(), path)
    env.close()
    return dict(seed=seed, entrenamiento=training, evaluacion=evaluation)

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=len(CONFIG["seeds"]["train"])) as pool:
        runs = list(pool.map(run, CONFIG["seeds"]["train"]))
    scores = [np.mean([e["retorno"] for e in run["evaluacion"]]) for run in runs]
    result = dict(corridas=runs, media=np.mean(scores), sigma=np.std(scores))
    (ROOT / "results/raw/dqn_base.json").write_text(json.dumps(result) + "\n")
