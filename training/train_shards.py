import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import ChessEvaluationNet


# -------------------------
# Configuration
# -------------------------

SEED = 301
DATA_DIR = Path("data/full_matrix")

BATCH_SIZE = 512
EPOCHS = 2
LEARNING_RATE = 0.001
CP_SCALE = 1000.0

# Two-shard test only.
TRAIN_SHARDS = [
    DATA_DIR / "positions_0001.npz",
]

VAL_SHARDS = [
    DATA_DIR / "positions_0002.npz",
]

torch.manual_seed(SEED)
random.seed(SEED)


# -------------------------
# Helpers
# -------------------------

def load_shard(path):
    """
    Load one compressed NPZ shard and convert it to
    PyTorch tensors.
    """

    start = time.time()

    with np.load(path, allow_pickle=False) as data:
        X = data["X"].copy()
        y = data["y"].copy()

    positions = torch.from_numpy(X).float()

    targets = torch.from_numpy(
        y.astype(np.float32)
    ) / CP_SCALE

    seconds = time.time() - start

    print(
        f"Loaded {path.name}: "
        f"{len(targets):,} positions "
        f"in {seconds:.2f}s"
    )

    return positions, targets


def make_loader(path, shuffle):
    positions, targets = load_shard(path)

    dataset = TensorDataset(
        positions,
        targets,
    )

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
    )

    return loader


def evaluate_shard(model, path, loss_function):
    loader = make_loader(
        path,
        shuffle=False,
    )

    model.eval()

    total_loss = 0.0
    total_error_cp = 0.0
    ordinary_error_cp = 0.0

    total_examples = 0
    ordinary_examples = 0

    correct_sign = 0
    sign_examples = 0

    with torch.no_grad():

        for positions, targets in loader:

            predictions = model(positions)

            loss = loss_function(
                predictions,
                targets,
            )

            total_loss += loss.item()

            errors_cp = (
                torch.abs(predictions - targets)
                * CP_SCALE
            )

            total_error_cp += (
                errors_cp.sum().item()
            )

            total_examples += (
                targets.numel()
            )

            ordinary_mask = (
                torch.abs(targets) <= 1.0
            )

            if ordinary_mask.any():

                ordinary_error_cp += (
                    errors_cp[ordinary_mask]
                    .sum()
                    .item()
                )

                ordinary_examples += (
                    ordinary_mask
                    .sum()
                    .item()
                )

            sign_mask = targets != 0

            if sign_mask.any():

                correct_sign += (
                    torch.sign(
                        predictions[sign_mask]
                    )
                    == torch.sign(
                        targets[sign_mask]
                    )
                ).sum().item()

                sign_examples += (
                    sign_mask.sum().item()
                )

    return {
        "loss": total_loss / len(loader),
        "mae_cp":
            total_error_cp / total_examples,
        "ordinary_mae_cp":
            ordinary_error_cp / ordinary_examples,
        "sign_accuracy":
            correct_sign / sign_examples,
    }


# -------------------------
# Model
# -------------------------

model = ChessEvaluationNet()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)

loss_function = nn.HuberLoss(
    delta=1.0
)


print("SHARDED TRAINING TEST")
print("---------------------")
print(
    "Training shards:",
    [p.name for p in TRAIN_SHARDS]
)
print(
    "Validation shards:",
    [p.name for p in VAL_SHARDS]
)
print(
    "Batch size:",
    BATCH_SIZE
)
print()


# -------------------------
# Training
# -------------------------

test_start = time.time()

for epoch in range(1, EPOCHS + 1):

    epoch_start = time.time()

    print(
        f"Epoch {epoch}/{EPOCHS}"
    )

    shard_order = TRAIN_SHARDS.copy()
    random.shuffle(shard_order)

    model.train()

    epoch_loss = 0.0
    batches = 0

    for shard_path in shard_order:

        loader = make_loader(
            shard_path,
            shuffle=True,
        )

        for positions, targets in loader:

            optimizer.zero_grad()

            predictions = model(
                positions
            )

            loss = loss_function(
                predictions,
                targets,
            )

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            batches += 1

        # Release references to the current shard.
        del loader

    train_loss = (
        epoch_loss / batches
    )

    validation = evaluate_shard(
        model,
        VAL_SHARDS[0],
        loss_function,
    )

    epoch_seconds = (
        time.time() - epoch_start
    )

    print(
        f"  train={train_loss:.4f} | "
        f"val={validation['loss']:.4f} | "
        f"MAE={validation['mae_cp']:.1f} cp | "
        f"ordinary MAE="
        f"{validation['ordinary_mae_cp']:.1f} cp | "
        f"sign="
        f"{validation['sign_accuracy'] * 100:.1f}% | "
        f"time={epoch_seconds:.1f}s"
    )

    print()


total_seconds = (
    time.time() - test_start
)

print(
    "Two-shard test complete in "
    f"{total_seconds:.1f}s"
)