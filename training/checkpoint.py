import os
import random
from pathlib import Path

import numpy as np
import torch


CHECKPOINT_DIR = Path("training/checkpoints/full_training")
CHECKPOINT_PATH = CHECKPOINT_DIR / "latest_checkpoint.pt"


def save_checkpoint(
    model,
    optimizer,
    epoch,
    next_shard,
    shard_manifest,
    history,
    checkpoint_dir=CHECKPOINT_DIR,
):
    """
    Save everything needed to resume training.

    next_shard is the index of the next training shard
    to process within the current epoch.
    """

    checkpoint_dir = Path(checkpoint_dir)

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "epoch": epoch,
        "next_shard": next_shard,
        "shard_manifest": shard_manifest,
        "history": history,
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
    }

    temporary_path = checkpoint_dir / "checkpoint.tmp"

    torch.save(checkpoint, temporary_path)

    os.replace(
        temporary_path,
        checkpoint_dir / "latest_checkpoint.pt"
    )

    print(
        f"Checkpoint saved: "
        f"epoch={epoch}, next_shard={next_shard}"
    )


def load_checkpoint(
    model,
    optimizer,
    checkpoint_dir=CHECKPOINT_DIR,
    expected_manifest=None,
):
    """
    Restore a locally generated checkpoint.

    Returns None if no checkpoint exists.
    """

    checkpoint_path = Path(checkpoint_dir) / "latest_checkpoint.pt"

    if not checkpoint_path.exists():
        print("No existing checkpoint found.")
        return None

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if expected_manifest is not None:
        if checkpoint["shard_manifest"] != expected_manifest:
            raise RuntimeError(
                "Checkpoint manifest does not match the current experiment."
            )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    torch.set_rng_state(
        checkpoint["torch_rng_state"]
    )

    random.setstate(
        checkpoint["python_rng_state"]
    )

    np.random.set_state(
        checkpoint["numpy_rng_state"]
    )

    print(
        f"Checkpoint restored: "
        f"epoch={checkpoint['epoch']}, "
        f"next_shard={checkpoint['next_shard']}"
    )

    return checkpoint