from pathlib import Path

from engine.engine import ChessEngine
from engine.search import ABPruning
from engine.uci import UCI

from training.evaluation import NeuralEvaluation

MODEL_PATH = (
    Path(__file__).resolve().parent
    / "training"
    / "epoch_snapshots"
    / "epoch_10"
    / "latest_checkpoint.pt"
)


def main():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Neural-network checkpoint not found: {MODEL_PATH}"
        )

    engine = ChessEngine(
        search=ABPruning,
        evaluator=NeuralEvaluation(MODEL_PATH),
    )
    UCI(engine).loop()


if __name__ == "__main__":
    main()
