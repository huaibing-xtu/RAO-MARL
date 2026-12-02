"""Offline training entry point for the paper's simplified Epoch 24 configuration."""

import argparse
import json
from pathlib import Path
import random
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from seta.algorithm import MABCQRetainLagV3
from seta.replay import MAPDNTransitionDataset

ROOT = Path(__file__).resolve().parent


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_training(replay_dir, save_dir, seed, device, *, smoke_test=False):
    """Train on a fixed replay. The smoke test uses two batches from one short trace."""
    if save_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {save_dir}")
    if not replay_dir.is_dir() or not any(replay_dir.glob("ep_*.npz")):
        raise FileNotFoundError(f"Expected ep_*.npz files in {replay_dir}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu or install a CUDA build of PyTorch.")

    cfg = json.loads((ROOT / "configs/simplified_rao.json").read_text(encoding="utf-8"))
    episodes, steps = (1, 8) if smoke_test else (300, 479)
    batch_size = 4 if smoke_test else cfg["batch_size"]
    epochs = 1 if smoke_test else cfg["epochs"]
    seed_all(seed)
    dataset = MAPDNTransitionDataset([str(replay_dir)], gamma=0.99)
    if len(dataset.file_list) != episodes or len(dataset) != episodes * steps:
        raise ValueError(f"Expected {episodes} episodes with {steps} transitions each.")
    shapes = {
        "obs": (steps, 6, 50),
        "state": (steps, 144),
        "actions": (steps, 6, 1),
        "next_obs": (steps, 6, 50),
        "next_state": (steps, 144),
    }
    for path, episode in zip(dataset.file_list, dataset.data):
        for key, shape in shapes.items():
            if episode[key].shape != shape:
                raise ValueError(f"{path}: {key} must have shape {shape}; got {episode[key].shape}")
        for key in ("rewards", "costs", "dones"):
            if episode[key].shape not in {(steps,), (steps, 1)}:
                raise ValueError(f"{path}: {key} must have shape {(steps,)} or {(steps, 1)}")
            episode[key] = episode[key].reshape(steps, 1)
        for key in dataset.REQUIRED_KEYS:
            if not np.isfinite(episode[key]).all():
                raise ValueError(f"{path}: {key} contains nonfinite values")
        if not np.isin(episode["dones"], (0., 1.)).all():
            raise ValueError(f"{path}: dones must contain only zeros and ones")

    constructor = dict(cfg["constructor"], device=device)
    model = MABCQRetainLagV3(**constructor)
    # Preserve the paper configuration's reseed after model construction.
    seed_all(seed)
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )
    expected_updates = 2 if smoke_test else 13_464
    if len(loader) * epochs != expected_updates:
        raise RuntimeError("Unexpected training update count.")
    save_dir.mkdir(parents=True, exist_ok=False)
    dataset.save_stats(str(save_dir / "dataset_stats.json"))
    runtime = {
        "sys_executable": sys.executable,
        "python": sys.version,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "device": device,
        "seed": seed,
        "mode": "smoke_test" if smoke_test else "paper_configuration",
        "config": dict(cfg, batch_size=batch_size, epochs=epochs),
        "environment_interaction": False,
    }
    (save_dir / "run_config.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")

    history = []
    for epoch in range(1, epochs + 1):
        totals = {}
        for batch in loader:
            logs = model.update(batch)
            if not all(np.isfinite(float(value)) for value in logs.values()):
                raise FloatingPointError("Nonfinite training metric")
            for key, value in logs.items():
                totals[key] = totals.get(key, 0.) + float(value)
        history.append(dict(epoch=epoch, **{key: value / len(loader) for key, value in totals.items()}))
        model.save(str(save_dir / "model_latest.pt"))
        (save_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"Epoch {epoch}/{epochs}; updates={model.total_updates}", flush=True)
    if model.total_updates != expected_updates:
        raise RuntimeError("Training ended with an unexpected update count.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True,
                        help="Directory with the fixed training-only ep_*.npz files")
    parser.add_argument("--save-dir", type=Path, required=True,
                        help="New output directory")
    parser.add_argument("--seed", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    run_training(args.replay, args.save_dir, args.seed, args.device)


if __name__ == "__main__":
    main()
