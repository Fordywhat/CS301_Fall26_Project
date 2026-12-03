import chess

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