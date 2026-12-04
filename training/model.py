import torch
from torch import nn


class ChessEvaluationNet(nn.Module):
    """
    Neural network that predicts a chess-position evaluation.

    Input:
        (batch_size, 8, 8, 6)

    Output:
        One evaluation per position.
    """

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),

            nn.Linear(8 * 8 * 6, 256),
            nn.ReLU(),

            nn.Linear(256, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.network(x).squeeze(-1)


if __name__ == "__main__":
    model = ChessEvaluationNet()

    test_batch = torch.zeros((4, 8, 8, 6), dtype=torch.float32)
    output = model(test_batch)

    print(model)
    print()
    print("Input shape:", test_batch.shape)
    print("Output shape:", output.shape)
    print("Output:", output)

    trainable_parameters = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    print("Trainable parameters:", trainable_parameters)