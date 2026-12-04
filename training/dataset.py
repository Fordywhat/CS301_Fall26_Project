from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ChessPositionDataset(Dataset):
    """PyTorch Dataset backed by a matrix .npz file."""

    def __init__(self, path):
        self.path = Path(path)

        data = np.load(self.path, allow_pickle=False)

        self.X = data["X"]
        self.y = data["y"]

        if len(self.X) != len(self.y):
            raise ValueError(
                f"X and y have different lengths: "
                f"{len(self.X)} vs {len(self.y)}"
            )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        position = torch.from_numpy(self.X[index]).float()
        evaluation = torch.tensor(
            self.y[index] / 1000.0,
            dtype=torch.float32
        )

        return position, evaluation


if __name__ == "__main__":
    dataset = ChessPositionDataset(
        "data/sample/positions_matrix_1m.npz"
    )

    print("Positions:", len(dataset))

    position, evaluation = dataset[0]

    print("Position shape:", position.shape)
    print("Position dtype:", position.dtype)
    print("Evaluation:", evaluation.item())
    print("Evaluation dtype:", evaluation.dtype)
    print(
        "Position values:",
        torch.unique(position).tolist()
    )