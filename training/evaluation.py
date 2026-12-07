from pathlib import Path

import chess
import numpy as np
import torch

from training.model import ChessEvaluationNet

PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0
}


def MaterialEvaluation(board: chess.Board) -> float:
    score = 0.0

    for piece in board.piece_map().values():
        value = PIECE_VALUES[piece.piece_type]

        if piece.color == board.turn:
            score += value
        else:
            score -= value

    return score


def encode_board_matrix(board: chess.Board):
    """
    Convert a python-chess board into the 8x8x6
    representation used during training.

    +1 = White piece
    -1 = Black piece
     0 = Empty square
    """

    matrix = np.zeros((8, 8, 6), dtype=np.float32)

    pieces = "pnbrqk"

    for square, piece in board.piece_map().items():

        row = 7 - chess.square_rank(square)
        col = chess.square_file(square)

        channel = pieces.index(piece.symbol().lower())

        value = 1.0 if piece.color == chess.WHITE else -1.0

        matrix[row, col, channel] = value

    return matrix


class NeuralEvaluation:
    """
    Load a trained neural network and use it to
    evaluate chess positions.
    """

    def __init__(self, model_path):

        model_path = Path(model_path)

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Neural-network checkpoint not found: {model_path}"
            )

        self.device = torch.device("cpu")

        self.model = ChessEvaluationNet().to(self.device)

        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=False
        )

        # Supports both weights-only exports and
        # full training checkpoints.
        if "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
        else:
            state_dict = checkpoint

        self.model.load_state_dict(state_dict)

        self.model.eval()

    def __call__(self, board: chess.Board) -> float:

        matrix = encode_board_matrix(board)

        tensor = torch.from_numpy(matrix)

        tensor = tensor.unsqueeze(0).to(self.device)

        with torch.inference_mode():

            prediction = self.model(tensor).item()

        # Training targets were divided by 1000.
        # Convert predictions back to centipawns.
        evaluation_cp = prediction * 1000.0

        # The search algorithm uses negamax and expects
        # evaluation from the side-to-move perspective.
        #
        # This assumes the training labels represent
        # White's perspective.
        if board.turn == chess.BLACK:
            evaluation_cp = -evaluation_cp

        return evaluation_cp
