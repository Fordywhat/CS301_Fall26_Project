import torch
from pathlib import Path

source_dir = Path(
    "training/checkpoints/full_training/epoch_snapshots"
)

output_dir = Path("training/results/exported_models")
output_dir.mkdir(parents=True, exist_ok=True)

for epoch in range(1, 11):

    checkpoint_path = (
        source_dir
        / f"epoch_{epoch:02d}"
        / "latest_checkpoint.pt"
    )

    if not checkpoint_path.exists():
        raise FileNotFoundError(checkpoint_path)

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    if checkpoint["epoch"] != epoch + 1:
        raise RuntimeError(
            f"Unexpected checkpoint epoch in {checkpoint_path}"
        )

    output_path = (
        output_dir
        / f"epoch_{epoch:02d}_weights.pt"
    )

    if output_path.exists():
        raise FileExistsError(output_path)

    torch.save(
        checkpoint["model_state_dict"],
        output_path,
    )

    print(f"Exported epoch {epoch}: {output_path}")

print("All epoch models exported.")