import csv
import numpy as np
from itertools import islice
from board_encoder import encode_board

LIMIT = 1000000

X = np.zeros((LIMIT, 8, 8, 6), dtype=np.int8)
y = np.zeros(LIMIT, dtype=np.int32)

count = 0

with open("positions.csv", newline="") as file:
    reader = csv.DictReader(file)

    for i, row in enumerate(islice(reader, LIMIT)):
        X[i] = encode_board(row["fen"])
        y[i] = int(row["evaluation"])

        count += 1

        if count % 100000 == 0:
            print("Converted:", count)

np.savez_compressed(
    "positions_matrix_1m.npz",
    X=X[:count],
    y=y[:count]
)

print("Saved", count, "positions.")