import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split

from dataset import ChessPositionDataset
from model import ChessEvaluationNet


SEED = 301
SAMPLE_SIZE = 10_000
BATCH_SIZE = 256
EPOCHS = 5
LEARNING_RATE = 0.001
CP_SCALE = 1000.0

torch.manual_seed(SEED)


dataset = ChessPositionDataset(
    "data/sample/positions_matrix_1m.npz"
)

# Fixed 10,000-position smoke-test sample.
smoke_dataset = Subset(
    dataset,
    range(SAMPLE_SIZE)
)

# 80/20 split just for this controlled test.
train_size = int(0.8 * len(smoke_dataset))
val_size = len(smoke_dataset) - train_size

generator = torch.Generator().manual_seed(SEED)

train_dataset, val_dataset = random_split(
    smoke_dataset,
    [train_size, val_size],
    generator=generator
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


model = ChessEvaluationNet()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# Targets are normalized by 1000, so delta=1 corresponds
# to 1000 centipawns.
loss_function = nn.HuberLoss(delta=1.0)


print("Total smoke-test positions:", len(smoke_dataset))
print("Training positions:", len(train_dataset))
print("Validation positions:", len(val_dataset))
print("Training batches:", len(train_loader))
print()


for epoch in range(EPOCHS):

    # --------------------
    # Training
    # --------------------

    model.train()

    train_loss = 0.0

    for positions, targets in train_loader:

        optimizer.zero_grad()

        predictions = model(positions)

        loss = loss_function(
            predictions,
            targets
        )

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)


    # --------------------
    # Validation
    # --------------------

    model.eval()

    val_loss = 0.0
    absolute_error_cp = 0.0
    val_examples = 0

    with torch.no_grad():

        for positions, targets in val_loader:

            predictions = model(positions)

            loss = loss_function(
                predictions,
                targets
            )

            val_loss += loss.item()

            absolute_error_cp += (
                torch.abs(predictions - targets).sum().item()
                * CP_SCALE
            )

            val_examples += len(targets)

    val_loss /= len(val_loader)

    mae_cp = absolute_error_cp / val_examples

    print(
        f"Epoch {epoch + 1}: "
        f"train loss = {train_loss:.4f} | "
        f"val loss = {val_loss:.4f} | "
        f"val MAE = {mae_cp:.1f} cp"
    )


print()
print("Smoke training complete.")


# --------------------
# Example predictions
# --------------------

model.eval()

with torch.no_grad():

    positions, targets = next(iter(val_loader))
    predictions = model(positions)

    print()
    print("Example validation predictions:")

    for i in range(10):

        target_cp = targets[i].item() * CP_SCALE
        prediction_cp = predictions[i].item() * CP_SCALE

        print(
            f"Target: {target_cp:8.1f} cp | "
            f"Prediction: {prediction_cp:8.1f} cp"
        )