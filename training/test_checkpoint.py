import torch
import random
import numpy as np

from model import ChessEvaluationNet
from checkpoint import (
    save_checkpoint,
    load_checkpoint,
    CHECKPOINT_PATH,
)
from pathlib import Path

DEV_CHECKPOINT_DIR = Path("training/checkpoints/dev_training")

torch.manual_seed(301)

model = ChessEvaluationNet()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
)

# Perform one optimizer update so its state is initialized.
x = torch.randn(4, 8, 8, 6)
y = torch.randn(4)

optimizer.zero_grad()
loss = ((model(x) - y) ** 2).mean()
loss.backward()
optimizer.step()

# Preserve the original weights.
original_weights = {
    name: tensor.clone()
    for name, tensor in model.state_dict().items()
}

manifest = {
    "train": ["positions_0001.npz"],
    "validation": ["positions_0002.npz"],
    "test": [],
}

history = [
    {"epoch": 1, "shard": 0, "loss": 0.5}
]

# Save the checkpoint.
save_checkpoint(
    model=model,
    optimizer=optimizer,
    epoch=1,
    next_shard=1,
    shard_manifest=manifest,
    history=history,
    checkpoint_dir=DEV_CHECKPOINT_DIR,
)

# Deliberately modify the model weights.
with torch.no_grad():
    for parameter in model.parameters():
        parameter.add_(10.0)

# Restore the checkpoint.
checkpoint = load_checkpoint(
    model,
    optimizer,
    checkpoint_dir=DEV_CHECKPOINT_DIR,
)

# Verify exact restoration.
weights_match = all(
    torch.equal(
        tensor,
        model.state_dict()[name]
    )
    for name, tensor in original_weights.items()
)

print()
print("CHECKPOINT TEST RESULTS")
print("-----------------------")
print("Weights restored:", weights_match)
print("Epoch restored:", checkpoint["epoch"])
print("Next shard:", checkpoint["next_shard"])
print(
    "Manifest restored:",
    checkpoint["shard_manifest"] == manifest
)
print(
    "History restored:",
    checkpoint["history"] == history
)

assert weights_match
assert checkpoint["epoch"] == 1
assert checkpoint["next_shard"] == 1
assert checkpoint["shard_manifest"] == manifest
assert checkpoint["history"] == history

print()

# Verify optimizer state was restored.
saved_optimizer_state = checkpoint["optimizer_state_dict"]
restored_optimizer_state = optimizer.state_dict()

optimizer_matches = all(
    torch.equal(
        saved_optimizer_state["state"][key]["exp_avg"],
        restored_optimizer_state["state"][key]["exp_avg"]
    )
    for key in saved_optimizer_state["state"]
)

# Verify RNG states were restored.
torch_rng_matches = torch.equal(
    torch.get_rng_state(),
    checkpoint["torch_rng_state"]
)

python_rng_matches = (
    random.getstate() == checkpoint["python_rng_state"]
)

numpy_rng_matches = (
    np.array_equal(
        np.random.get_state()[1],
        checkpoint["numpy_rng_state"][1]
    )
)

print("Optimizer restored:", optimizer_matches)
print("PyTorch RNG restored:", torch_rng_matches)
print("Python RNG restored:", python_rng_matches)
print("NumPy RNG restored:", numpy_rng_matches)

assert optimizer_matches
assert torch_rng_matches
assert python_rng_matches
assert numpy_rng_matches

# Verify mismatched experiment manifests are rejected.
incorrect_manifest = {
    "train": ["wrong_shard.npz"],
    "validation": [],
    "test": [],
}

manifest_rejected = False

try:
    load_checkpoint(
        model,
        optimizer,
        checkpoint_dir=DEV_CHECKPOINT_DIR,
        expected_manifest=incorrect_manifest,
    )
except RuntimeError as error:
    manifest_rejected = (
        "manifest does not match" in str(error)
    )

print("Incorrect manifest rejected:", manifest_rejected)

assert manifest_rejected

print("All checkpoint tests passed.")
print(
    "Checkpoint location:",
    DEV_CHECKPOINT_DIR / "latest_checkpoint.pt"
)