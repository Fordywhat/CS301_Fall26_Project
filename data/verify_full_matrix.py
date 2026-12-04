from pathlib import Path
import numpy as np

DATA_DIR = Path("data/full_matrix")

files = sorted(DATA_DIR.glob("positions_*.npz"))

total_positions = 0
failures = []

print(f"Verifying {len(files)} shards...", flush=True)

for index, path in enumerate(files, start=1):
    try:
        with np.load(path, allow_pickle=False) as data:
            if set(data.files) != {"X", "y"}:
                raise ValueError(f"Unexpected arrays: {data.files}")

            X = data["X"]
            y = data["y"]

            if X.ndim != 4 or X.shape[1:] != (8, 8, 6):
                raise ValueError(f"Invalid X shape: {X.shape}")

            if len(X) != len(y):
                raise ValueError("X/y length mismatch")

            if X.dtype != np.int8:
                raise ValueError(f"Invalid X dtype: {X.dtype}")

            if y.dtype != np.int32:
                raise ValueError(f"Invalid y dtype: {y.dtype}")

            if np.any((X < -1) | (X > 1)):
                raise ValueError("Invalid board values")

            if np.any(np.abs(y.astype(np.int64)) > 30000):
                raise ValueError("Evaluation outside expected range")

            count = len(y)
            total_positions += count

        if index % 25 == 0 or index == len(files):
            print(
                f"Verified {index}/{len(files)} shards | "
                f"Positions: {total_positions:,}",
                flush=True,
            )

    except Exception as error:
        failures.append((path.name, str(error)))
        print(f"FAILED: {path.name}: {error}", flush=True)

print()
print("VERIFICATION RESULTS")
print("--------------------")
print("Shards checked:", len(files))
print("Failures:", len(failures))
print("Total valid positions:", f"{total_positions:,}")

if failures:
    for filename, error in failures:
        print(filename, error)
    raise SystemExit(1)

print("All shards passed validation.")