import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, random_split

from dataset import ChessPositionDataset
from model import ChessEvaluationNet


# -------------------------
# Configuration
# -------------------------

SEED = 301

DATA_PATH = "data/sample/positions_matrix_1m.npz"

BATCH_SIZE = 512
EPOCHS = 10
LEARNING_RATE = 0.001

TRAIN_FRACTION = 0.80
VAL_FRACTION = 0.10
TEST_FRACTION = 0.10

CP_SCALE = 1000.0

CHECKPOINT_DIR = Path("training/checkpoints")
RESULTS_DIR = Path("training/results")

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)


# -------------------------
# Dataset
# -------------------------

print("Loading dataset...")

dataset = ChessPositionDataset(DATA_PATH)

total_size = len(dataset)

train_size = int(total_size * TRAIN_FRACTION)
val_size = int(total_size * VAL_FRACTION)
test_size = total_size - train_size - val_size

generator = torch.Generator().manual_seed(SEED)

train_dataset, val_dataset, test_dataset = random_split(
    dataset,
    [train_size, val_size, test_size],
    generator=generator,
)

print(f"Total positions:      {total_size:,}")
print(f"Training positions:   {train_size:,}")
print(f"Validation positions: {val_size:,}")
print(f"Test positions:       {test_size:,}")
print()


# -------------------------
# DataLoaders
# -------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
)


# -------------------------
# Model
# -------------------------

device = torch.device("cpu")

model = ChessEvaluationNet().to(device)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)

loss_function = nn.HuberLoss(delta=1.0)

print("Device:", device)
print(
    "Trainable parameters:",
    sum(p.numel() for p in model.parameters() if p.requires_grad),
)
print()


# -------------------------
# Evaluation
# -------------------------

def evaluate(loader):
    model.eval()

    total_loss = 0.0
    total_absolute_error = 0.0
    ordinary_absolute_error = 0.0

    total_examples = 0
    ordinary_examples = 0

    correct_sign = 0
    sign_examples = 0

    with torch.no_grad():

        for positions, targets in loader:

            positions = positions.to(device)
            targets = targets.to(device)

            predictions = model(positions)

            loss = loss_function(predictions, targets)

            total_loss += loss.item()

            errors_cp = (
                torch.abs(predictions - targets)
                * CP_SCALE
            )

            total_absolute_error += errors_cp.sum().item()
            total_examples += targets.numel()

            # Ordinary positions:
            # Stockfish evaluation <= 1000 cp in magnitude.
            ordinary_mask = torch.abs(targets) <= 1.0

            if ordinary_mask.any():

                ordinary_absolute_error += (
                    errors_cp[ordinary_mask]
                    .sum()
                    .item()
                )

                ordinary_examples += (
                    ordinary_mask.sum().item()
                )

            # Ignore exactly-zero targets for sign accuracy.
            sign_mask = targets != 0

            if sign_mask.any():

                correct_sign += (
                    torch.sign(predictions[sign_mask])
                    == torch.sign(targets[sign_mask])
                ).sum().item()

                sign_examples += sign_mask.sum().item()

    mean_loss = total_loss / len(loader)

    mae_cp = (
        total_absolute_error / total_examples
    )

    ordinary_mae_cp = (
        ordinary_absolute_error / ordinary_examples
        if ordinary_examples > 0
        else float("nan")
    )

    sign_accuracy = (
        correct_sign / sign_examples
        if sign_examples > 0
        else float("nan")
    )

    return {
        "loss": mean_loss,
        "mae_cp": mae_cp,
        "ordinary_mae_cp": ordinary_mae_cp,
        "sign_accuracy": sign_accuracy,
    }


# -------------------------
# Training
# -------------------------

history = []

best_val_loss = float("inf")

print("Starting training...")
print()

training_start = time.time()

for epoch in range(1, EPOCHS + 1):

    epoch_start = time.time()

    model.train()

    running_loss = 0.0

    for positions, targets in train_loader:

        positions = positions.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        predictions = model(positions)

        loss = loss_function(
            predictions,
            targets,
        )

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    train_loss = (
        running_loss / len(train_loader)
    )

    val_metrics = evaluate(val_loader)

    epoch_seconds = time.time() - epoch_start

    epoch_record = {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_metrics["loss"],
        "val_mae_cp": val_metrics["mae_cp"],
        "val_ordinary_mae_cp":
            val_metrics["ordinary_mae_cp"],
        "val_sign_accuracy":
            val_metrics["sign_accuracy"],
        "seconds": epoch_seconds,
    }

    history.append(epoch_record)

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"train={train_loss:.4f} | "
        f"val={val_metrics['loss']:.4f} | "
        f"MAE={val_metrics['mae_cp']:.1f} cp | "
        f"ordinary MAE="
        f"{val_metrics['ordinary_mae_cp']:.1f} cp | "
        f"sign="
        f"{val_metrics['sign_accuracy'] * 100:.1f}% | "
        f"time={epoch_seconds:.1f}s"
    )

    # Save best model according to validation loss.
    if val_metrics["loss"] < best_val_loss:

        best_val_loss = val_metrics["loss"]

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict":
                    model.state_dict(),
                "optimizer_state_dict":
                    optimizer.state_dict(),
                "val_loss":
                    val_metrics["loss"],
                "seed": SEED,
                "cp_scale": CP_SCALE,
            },
            CHECKPOINT_DIR / "best_model.pt",
        )

        print("  Saved new best checkpoint.")


training_seconds = time.time() - training_start


# -------------------------
# Load best checkpoint
# -------------------------

print()
print("Loading best checkpoint...")

checkpoint = torch.load(
    CHECKPOINT_DIR / "best_model.pt",
    map_location=device,
    weights_only=True,
)

model.load_state_dict(
    checkpoint["model_state_dict"]
)


# -------------------------
# Final test
# -------------------------

print("Evaluating held-out test set...")

test_metrics = evaluate(test_loader)

print()
print("FINAL TEST RESULTS")
print("------------------")
print(
    f"MAE:          "
    f"{test_metrics['mae_cp']:.1f} cp"
)
print(
    f"Ordinary MAE: "
    f"{test_metrics['ordinary_mae_cp']:.1f} cp"
)
print(
    f"Sign accuracy:"
    f" {test_metrics['sign_accuracy'] * 100:.2f}%"
)
print(
    f"Best epoch:   {checkpoint['epoch']}"
)
print(
    f"Runtime:      {training_seconds:.1f} seconds"
)


# -------------------------
# Save experiment metadata
# -------------------------

results = {
    "seed": SEED,
    "dataset": DATA_PATH,
    "total_positions": total_size,
    "train_positions": train_size,
    "validation_positions": val_size,
    "test_positions": test_size,
    "batch_size": BATCH_SIZE,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "cp_scale": CP_SCALE,
    "best_epoch": checkpoint["epoch"],
    "training_seconds": training_seconds,
    "test_metrics": test_metrics,
    "history": history,
}

with open(
    RESULTS_DIR / "training_results.json",
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        results,
        file,
        indent=2,
    )


print()
print(
    "Results saved to:",
    RESULTS_DIR / "training_results.json",
)

print(
    "Best model saved to:",
    CHECKPOINT_DIR / "best_model.pt",
)