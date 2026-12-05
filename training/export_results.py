import csv
import torch
from pathlib import Path

checkpoint_path = Path(
    "training/checkpoints/full_training/latest_checkpoint.pt"
)

output_dir = Path("training/results")
output_dir.mkdir(parents=True, exist_ok=True)

checkpoint = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=False,
)

history = checkpoint["history"]

if len(history) != 10:
    raise RuntimeError(
        f"Expected 10 completed epochs, found {len(history)}"
    )

output_path = output_dir / "full_training_history.csv"

if output_path.exists():
    raise FileExistsError(
        f"Refusing to overwrite existing results: {output_path}"
    )

with open(output_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "epoch",
        "validation_loss",
        "validation_mae_cp",
        "ordinary_mae_cp",
        "sign_accuracy",
        "recorded_seconds",
    ])

    for record in history:
        metrics = record["validation"]

        writer.writerow([
            record["epoch"],
            metrics["loss"],
            metrics["mae_cp"],
            metrics["ordinary_mae_cp"],
            metrics["sign_accuracy"],
            record["seconds"],
        ])

print("Exported:", output_path)
print("Completed epochs:", len(history))