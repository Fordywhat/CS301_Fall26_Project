from bisect import bisect_right
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ShardedChessPositionDataset(Dataset):
    """
    PyTorch Dataset for chess positions spread across multiple NPZ shards.

    Each shard must contain:
        X: (N, 8, 8, 6)
        y: (N,)

    Evaluations are divided by 1000 to match the existing
    training pipeline.
    """

    def __init__(self, directory):
        self.directory = Path(directory)

        self.shard_paths = sorted(
            self.directory.glob("positions_*.npz")
        )

        if not self.shard_paths:
            raise FileNotFoundError(
                f"No positions_*.npz files found in {directory}"
            )

        self.shard_lengths = []
        self.cumulative_lengths = []

        total = 0

        print(
            f"Indexing {len(self.shard_paths)} shard(s)..."
        )

        for path in self.shard_paths:

            with np.load(path, allow_pickle=False) as data:

                if "X" not in data or "y" not in data:
                    raise ValueError(
                        f"{path} does not contain X and y"
                    )

                if len(data["X"]) != len(data["y"]):
                    raise ValueError(
                        f"X/y length mismatch in {path}"
                    )

                length = len(data["y"])

            self.shard_lengths.append(length)

            total += length
            self.cumulative_lengths.append(total)

        self.total_positions = total

        # Cache one shard at a time.
        self._cached_shard_index = None
        self._cached_X = None
        self._cached_y = None


    def __len__(self):
        return self.total_positions


    def _load_shard(self, shard_index):

        if self._cached_shard_index == shard_index:
            return

        path = self.shard_paths[shard_index]

        data = np.load(
            path,
            allow_pickle=False
        )

        self._cached_X = data["X"]
        self._cached_y = data["y"]

        self._cached_shard_index = shard_index


    def _locate(self, index):

        if index < 0:
            index += self.total_positions

        if index < 0 or index >= self.total_positions:
            raise IndexError(index)

        shard_index = bisect_right(
            self.cumulative_lengths,
            index
        )

        previous_total = (
            0
            if shard_index == 0
            else self.cumulative_lengths[shard_index - 1]
        )

        local_index = index - previous_total

        return shard_index, local_index


    def __getitem__(self, index):

        shard_index, local_index = self._locate(index)

        self._load_shard(shard_index)

        position = torch.from_numpy(
            self._cached_X[local_index]
        ).float()

        evaluation = torch.tensor(
            self._cached_y[local_index] / 1000.0,
            dtype=torch.float32
        )

        return position, evaluation


if __name__ == "__main__":

    dataset = ShardedChessPositionDataset(
        "data/full_matrix"
    )

    print()
    print("Shards:", len(dataset.shard_paths))
    print("Shard lengths:", dataset.shard_lengths)
    print("Total positions:", len(dataset))

    test_indices = [
        0,
        999_999,
        1_000_000,
        len(dataset) - 1,
    ]

    print()
    print("Boundary tests:")

    for index in test_indices:

        position, evaluation = dataset[index]

        shard, local = dataset._locate(index)

        print(
            f"Global {index:,} -> "
            f"shard {shard + 1}, "
            f"local {local:,} | "
            f"shape={tuple(position.shape)} | "
            f"eval={evaluation.item() * 1000:.0f} cp"
        )