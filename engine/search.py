import chess
import random

MATE_SCORE = 100000


def RandomSearch(board: chess.Board, evaluator=None, **kwargs) -> chess.Move | None:
    legal_moves = list(board.legal_moves)

    if not legal_moves:
        return None

    return random.choice(legal_moves)


def ABPruning(board: chess.Board, evaluator, depth: int = 3) -> chess.Move | None:
    """
    Find the best move using Negamax with Alpha-Beta Pruning.

    Args:
        board: Current chess position.
        evaluator: Evaluation function.
        depth: Maximum search depth.

    Returns:
        Best legal move, or None if the game is over.
    """

    if board.is_game_over(claim_draw=True):
        return None

    best_move = None
    best_score = float("-inf")

    alpha = float("-inf")
    beta = float("inf")

    for move in board.legal_moves:

        board.push(move)

        try:
            score = -negamax(
                board,
                evaluator,
                depth - 1,
                -beta,
                -alpha,
                1
            )
        finally:
            board.pop()

        if score > best_score:
            best_score = score
            best_move = move

        alpha = max(alpha, score)

    return best_move


def negamax(board, evaluator, depth, alpha, beta, ply):
    """
    Recursively search the game tree using Negamax
    and Alpha-Beta Pruning.
    """

    # Check for checkmate.
    if board.is_checkmate():
        return -MATE_SCORE + ply

    # Check for draws.
    if board.is_game_over(claim_draw=True):
        return 0.0

    # Evaluate when the search depth is exhausted.
    if depth == 0:
        return evaluator(board)

    best_score = float("-inf")

    for move in board.legal_moves:

        board.push(move)

        try:
            score = -negamax(
                board,
                evaluator,
                depth - 1,
                -beta,
                -alpha,
                ply + 1
            )
        finally:
            board.pop()

        best_score = max(best_score, score)

        alpha = max(alpha, score)

        # Alpha-Beta cutoff.
        if alpha >= beta:
            break

    return best_score
