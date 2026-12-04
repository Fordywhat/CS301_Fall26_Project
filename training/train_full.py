import argparse
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from model import ChessEvaluationNet
from checkpoint import save_checkpoint, load_checkpoint


SEED = 301
DATA_DIR = Path("data/full_matrix")

BATCH_SIZE = 512
LEARNING_RATE = 0.001
CP_SCALE = 1000.0

DEV_EPOCHS = 2
FULL_EPOCHS = 10
EXPECTED_FULL_SHARDS = 417

torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)


def discover_shards():
    return sorted(DATA_DIR.glob("positions_*.npz"))


def create_manifest(shards):
    rng = random.Random(SEED)

    shuffled = [p.name for p in shards]
    rng.shuffle(shuffled)

    total = len(shuffled)

    train_count = int(total * 0.80)
    val_count = int(total * 0.10)

    return {
        "seed": SEED,
        "train": shuffled[:train_count],
        "validation": shuffled[
            train_count:train_count + val_count
        ],
        "test": shuffled[train_count + val_count:],
    }


def configure(mode):
    shards = discover_shards()
    names = [p.name for p in shards]

    if mode == "dev":
        required = [
            "positions_0001.npz",
            "positions_0002.npz",
        ]

        if not all(name in names for name in required):
            raise RuntimeError(
                "Development mode requires shards 0001 and 0002."
            )

        directory = Path("training/checkpoints/dev_training")

        # Development uses shard 2 for validation only.
        # It does not produce final test metrics.
        manifest = {
            "seed": SEED,
            "train": [required[0]],
            "validation": [required[1]],
            "test": [],
        }

        epochs = DEV_EPOCHS

    else:
        expected = [
            f"positions_{i:04d}.npz"
            for i in range(1, EXPECTED_FULL_SHARDS + 1)
        ]

        if sorted(names) != expected:
            raise RuntimeError(
                "Production requires exactly 417 correctly "
                "named matrix shards."
            )

        directory = Path("training/checkpoints/full_training")
        manifest = create_manifest(shards)
        epochs = FULL_EPOCHS

        if not all(
            manifest[key]
            for key in ("train", "validation", "test")
        ):
            raise RuntimeError(
                "Production partitions must all be nonempty."
            )

    directory.mkdir(parents=True, exist_ok=True)

    manifest_path = directory / "shard_manifest.json"

    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            existing = json.load(f)

        if existing != manifest:
            raise RuntimeError(
                "Saved shard manifest differs from current configuration."
            )
    else:
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    return directory, manifest, epochs


def load_shard(filename):
    path = DATA_DIR / filename

    with np.load(path, allow_pickle=False) as data:
        x = data["X"].copy()
        y = data["y"].copy()

    if x.ndim != 4 or x.shape[1:] != (8, 8, 6):
        raise ValueError(f"Invalid board shape in {filename}")

    if len(x) != len(y):
        raise ValueError(f"X/y mismatch in {filename}")

    positions = torch.from_numpy(x).float()

    targets = (
        torch.from_numpy(y.astype(np.float32))
        / CP_SCALE
    )

    return positions, targets


def make_loader(filename, shuffle=False, seed=None):
    positions, targets = load_shard(filename)

    generator = None

    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(seed)

    loader = DataLoader(
        TensorDataset(positions, targets),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator,
        num_workers=0,
    )

    return loader


def train_shard(model, optimizer, loss_function, filename, seed):
    loader = make_loader(filename, shuffle=True, seed=seed)

    model.train()

    total_loss = 0.0
    examples = 0

    for positions, targets in loader:
        optimizer.zero_grad()

        predictions = model(positions)
        loss = loss_function(predictions, targets)

        loss.backward()
        optimizer.step()

        count = len(targets)
        total_loss += loss.item() * count
        examples += count

    result = total_loss / examples

    del loader
    gc.collect()

    return result


def evaluate(model, loss_function, filenames):
    model.eval()

    total_loss = 0.0
    total_error = 0.0
    ordinary_error = 0.0

    examples = 0
    ordinary_count = 0

    correct_sign = 0
    sign_count = 0

    with torch.no_grad():
        for filename in filenames:
            loader = make_loader(filename)

            for positions, targets in loader:
                predictions = model(positions)

                count = len(targets)

                loss = loss_function(predictions, targets)
                total_loss += loss.item() * count

                errors = (
                    torch.abs(predictions - targets)
                    * CP_SCALE
                )

                total_error += errors.sum().item()
                examples += count

                ordinary = torch.abs(targets) <= 1.0

                ordinary_error += (
                    errors[ordinary].sum().item()
                )

                ordinary_count += ordinary.sum().item()

                nonzero = targets != 0

                correct_sign += (
                    torch.sign(predictions[nonzero])
                    == torch.sign(targets[nonzero])
                ).sum().item()

                sign_count += nonzero.sum().item()

            del loader
            gc.collect()

    return {
        "loss": total_loss / examples,
        "mae_cp": total_error / examples,
        "ordinary_mae_cp": (
            ordinary_error / ordinary_count
            if ordinary_count else None
        ),
        "sign_accuracy": (
            correct_sign / sign_count
            if sign_count else None
        ),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["dev", "full"],
        required=True,
    )

    parser.add_argument(
        "--stop-after-shards",
        type=int,
        default=None,
        help="Stop after this many newly completed shards.",
    )

    args = parser.parse_args()

    directory, manifest, epochs = configure(args.mode)

    model = ChessEvaluationNet()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )

    loss_function = nn.HuberLoss(delta=1.0)

    checkpoint = load_checkpoint(
        model,
        optimizer,
        checkpoint_dir=directory,
        expected_manifest=manifest,
    )

    if checkpoint is None:
        start_epoch = 1
        start_shard = 0
        history = []
    else:
        start_epoch = checkpoint["epoch"]
        start_shard = checkpoint["next_shard"]
        history = checkpoint["history"]

    train_files = manifest["train"]

    best_path = directory / "best_model.pt"

    print()
    print("TRAINING CONFIGURATION")
    print("----------------------")
    print("Mode:", args.mode)
    print("Training shards:", len(train_files))
    print("Validation shards:", len(manifest["validation"]))
    print("Testing shards:", len(manifest["test"]))
    print("Epochs:", epochs)
    print("Starting epoch:", start_epoch)
    print("Starting shard:", start_shard)
    print()

    completed_this_run = 0

    for epoch in range(start_epoch, epochs + 1):
        epoch_start = time.time()

        # Reproducible shard order for each epoch.
        shard_order = train_files.copy()

        rng = random.Random(SEED + epoch)
        rng.shuffle(shard_order)

        first_shard = (
            start_shard if epoch == start_epoch else 0
        )

        for shard_index in range(first_shard, len(shard_order)):
            filename = shard_order[shard_index]

            # Independent deterministic shuffle for this shard.
            shuffle_seed = (
                SEED * 1000000
                + epoch * 10000
                + shard_index
            )

            loss = train_shard(
                model,
                optimizer,
                loss_function,
                filename,
                shuffle_seed,
            )

            print(
                f"Epoch {epoch}/{epochs} | "
                f"Shard {shard_index + 1}/{len(shard_order)} | "
                f"{filename} | loss={loss:.4f}",
                flush=True,
            )

            # Save progress after each completed shard.
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                next_shard=shard_index + 1,
                shard_manifest=manifest,
                history=history,
                checkpoint_dir=directory,
            )

            completed_this_run += 1

            if (
                args.stop_after_shards is not None
                and completed_this_run >= args.stop_after_shards
            ):
                print("Controlled interruption complete.")
                return

        validation = evaluate(
            model,
            loss_function,
            manifest["validation"],
        )

        record = {
            "epoch": epoch,
            "validation": validation,
            "seconds": time.time() - epoch_start,
        }

        history.append(record)

        print(
            f"Epoch {epoch} validation | "
            f"loss={validation['loss']:.4f} | "
            f"MAE={validation['mae_cp']:.1f} cp | "
            f"ordinary MAE="
            f"{validation['ordinary_mae_cp']:.1f} cp | "
            f"sign={validation['sign_accuracy'] * 100:.1f}%"
        )

        # Save best model according to validation loss.
        previous_best = min(
            (
                r["validation"]["loss"]
                for r in history[:-1]
            ),
            default=float("inf"),
        )

        if validation["loss"] < previous_best:
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch,
                    "validation": validation,
                    "manifest": manifest,
                    "cp_scale": CP_SCALE,
                },
                best_path,
            )

            print("Saved new best model.")

        # Mark the epoch complete.
        save_checkpoint(
            model=model,
            optimizer=optimizer,
            epoch=epoch + 1,
            next_shard=0,
            shard_manifest=manifest,
            history=history,
            checkpoint_dir=directory,
        )

    print()
    print("Training complete.")

    if args.mode == "full":
        print("Evaluating final held-out test set...")

        best = torch.load(
            best_path,
            map_location="cpu",
            weights_only=True,
        )

        model.load_state_dict(best["model_state_dict"])

        test_metrics = evaluate(
            model,
            loss_function,
            manifest["test"],
        )

        results_path = directory / "final_results.json"

        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "best_epoch": best["epoch"],
                    "test_metrics": test_metrics,
                    "history": history,
                    "manifest": manifest,
                },
                f,
                indent=2,
            )

        print("Final test results:", test_metrics)
        print("Results saved:", results_path)


if __name__ == "__main__":
    main()