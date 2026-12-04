import csv
import gzip
import numpy as np
from pathlib import Path
from board_encoder import encode_board

source = Path("positions_full")
output = Path("positions_matrix_full")

output.mkdir(exist_ok=True)

for filename in sorted(source.glob("*.csv.gz")):

    destination = output / filename.name.replace(".csv.gz", ".npz")

    if destination.exists():
        print("Skipping:", destination.name)
        continue

    X = np.zeros((1000000, 8, 8, 6), dtype=np.int8)
    y = np.zeros(1000000, dtype=np.int32)

    count = 0

    with gzip.open(filename, "rt", newline="") as file:
        reader = csv.DictReader(file)

        for i, row in enumerate(reader):
            X[i] = encode_board(row["fen"])
            y[i] = int(row["evaluation"])
            count += 1

    temporary = destination.with_suffix(".tmp.npz")

    np.savez_compressed(
        temporary,
        X=X[:count],
        y=y[:count]
    )

    temporary.replace(destination)

    print("Converted:", filename.name, "-", count, "positions")

print("Conversion complete.")