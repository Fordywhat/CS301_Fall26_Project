import chess

from training.evaluation import NeuralEvaluation


MODEL_PATH = (
    "training/epoch_snapshots/epoch_10/"
    "latest_checkpoint.pt"
)


def main():

    evaluator = NeuralEvaluation(MODEL_PATH)

    board = chess.Board()

    print("Starting position:")
    print(board)

    score = evaluator(board)

    print()
    print(f"Evaluation: {score:.2f} centipawns")

    board.push_san("e4")

    print()
    print("After 1. e4:")
    print(board)

    score = evaluator(board)

    print()
    print(f"Evaluation: {score:.2f} centipawns")


if __name__ == "__main__":
    main()
