"""Run a short CPU check using one training window and the bundled physical inputs."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from seta.metrics import compute_step_cost
from seta.policy import RAOPolicy, droop_action
from seta.split_environment import SplitVoltageControl
from train import run_training


def collect_replay(env, obs, state, replay_dir):
    data = {key: [] for key in (
        "obs", "state", "actions", "rewards", "costs", "next_obs", "next_state", "dones"
    )}
    for _ in range(8):
        action = droop_action(env)
        reward, done, info = env.step(action, add_noise=False)
        if done or info.get("destroy", 0):
            raise RuntimeError("Smoke-test replay collection ended before eight transitions.")
        next_obs = np.asarray(env.get_obs(), dtype=np.float32)
        next_state = np.asarray(env.get_state(), dtype=np.float32)
        transition = (obs, state, action[:, None], [reward], [compute_step_cost(info)],
                      next_obs, next_state, [done])
        for key, value in zip(data, transition):
            data[key].append(value)
        obs, state = next_obs, next_state
    replay_dir.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        replay_dir / "ep_0000.npz",
        **{key: np.asarray(values, dtype=np.float32) for key, values in data.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "runs/smoke_test")
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output_dir}")

    config = json.loads((ROOT / "configs/environment.json").read_text(encoding="utf-8"))
    data_path = ROOT / config["data_path"]
    for name in ("load_active.csv", "load_reactive.csv", "pv_active.csv", "model.p"):
        if not (data_path / name).is_file():
            raise FileNotFoundError("Run python scripts/prepare_data.py before the smoke test.")
    config.update(data_path=str(data_path), reset_action=False)
    split = json.loads((ROOT / "configs/splits.json").read_text(encoding="utf-8"))
    # Both data collection and the one-step check use the first training window.
    train_day = split["train_days"][0]
    protocol = dict(split, smoke_days=[train_day])
    torch.set_num_threads(1)
    env = SplitVoltageControl(config, protocol, "smoke")
    obs, state = env.reset()

    replay_dir = args.output_dir / "replay"
    collect_replay(env, np.asarray(obs, dtype=np.float32),
                   np.asarray(state, dtype=np.float32), replay_dir)
    model_dir = args.output_dir / "model"
    run_training(replay_dir, model_dir, seed=1, device="cpu", smoke_test=True)

    obs, state = env.reset()
    policy = RAOPolicy(model_dir / "model_latest.pt", model_dir / "dataset_stats.json")
    action = policy(obs, state)
    if action.shape != (6, 1) or not np.isfinite(action).all() or np.max(np.abs(action)) > 0.800001:
        raise RuntimeError(f"Invalid joint action from the reloaded policy: {action}")
    reward, done, info = env.step(action[:, 0], add_noise=False)
    if done or info.get("destroy", 0) or not np.isfinite(reward):
        raise RuntimeError("The closed-loop smoke-test step failed.")
    print("PASS: 8 transitions collected, 2 offline updates, checkpoint reloaded, 1 power-flow step.")


if __name__ == "__main__":
    main()
