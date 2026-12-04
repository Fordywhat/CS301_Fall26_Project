from datasets import load_dataset
from itertools import groupby, islice
from pathlib import Path
import gzip
import csv

CHUNK_SIZE = 1000000

dataset = load_dataset(
    "Lichess/chess-position-evaluations",
    revision="8c52852",
    split="train",
    streaming=True
)

def clean_positions():
    groups = groupby(dataset, key=lambda row: row["fen"])

    for fen, rows in groups:
        best_rank = None
        best_cp = None
        white = fen.split()[1] == "w"

        for row in rows:
            cp = row["cp"]
            mate = row["mate"]

            if cp is None:
                if mate is None:
                    continue
                elif mate > 0:
                    cp = 30000 - mate
                elif mate < 0:
                    cp = -30000 - mate
                else:
                    cp = -30000 if white else 30000

            score = cp if white else -cp
            rank = (int(row["depth"]), row["knodes"], score)

            if best_rank is None or rank > best_rank:
                best_rank = rank
                best_cp = cp

        if best_cp is not None:
            yield fen, best_cp


folder = Path("positions_full")
folder.mkdir(exist_ok=True)

positions = clean_positions()
chunk = 1
total = 0

while True:
    rows = list(islice(positions, CHUNK_SIZE))

    if not rows:
        break

    filename = folder / f"positions_{chunk:04d}.csv.gz"
    temporary = filename.with_suffix(".gz.tmp")

    if not filename.exists():
        with gzip.open(temporary, "wt", newline="",
                       encoding="utf-8", compresslevel=6) as file:
            writer = csv.writer(file)
            writer.writerow(["fen", "evaluation"])
            writer.writerows(rows)

        temporary.replace(filename)

    total += len(rows)
    print("Total positions processed:", total)

    chunk += 1

print("Finished:", total, "positions.")