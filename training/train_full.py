import random
from pathlib import Path

SEED = 301

DATA_DIR = Path("data/full_matrix")

TRAIN_FRACTION = 0.80
VAL_FRACTION = 0.10

random.seed(SEED)


def discover_shards():
    shards = sorted(DATA_DIR.glob("positions_*.npz"))

    if not shards:
        raise FileNotFoundError(
            f"No matrix shards found in {DATA_DIR}"
        )

    return shards


def split_shards(shards):
    shuffled = shards.copy()

    random.shuffle(shuffled)

    total = len(shuffled)

    train_count = int(total * TRAIN_FRACTION)
    val_count = int(total * VAL_FRACTION)

    train_shards = shuffled[:train_count]

    val_shards = shuffled[
        train_count:train_count + val_count
    ]

    test_shards = shuffled[
        train_count + val_count:
    ]

    return train_shards, val_shards, test_shards


if __name__ == "__main__":

    shards = discover_shards()

    train_shards, val_shards, test_shards = (
        split_shards(shards)
    )

    print("FULL DATASET CONFIGURATION")
    print("--------------------------")

    print("Available shards:", len(shards))
    print("Training shards:", len(train_shards))
    print("Validation shards:", len(val_shards))
    print("Testing shards:", len(test_shards))

    print()
    print("Training files:")
    for path in train_shards[:5]:
        print(" ", path.name)

    print()
    print("Validation files:")
    for path in val_shards[:5]:
        print(" ", path.name)

    print()
    print("Testing files:")
    for path in test_shards[:5]:
        print(" ", path.name)