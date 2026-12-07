"""Small, reproducible chess-engine match runner for the CS301 project.

Place this file at testing/run_matches.py and run from the repository root:
    python -m testing.run_matches --opponent random --games 5 --depth 2
    python -m testing.run_matches --opponent material --games 5 --depth 2
    python -m testing.run_matches --opponent epoch --opponent-model training/results/exported_models/epoch_01_weights.pt --games 4

Results are recorded from the primary neural engine's perspective. A move cap
is recorded as unfinished, never automatically counted as a chess draw.
"""

import argparse
import csv
import random
import sys
import time
from pathlib import Path

import chess

from engine.search import ABPruning
from training.evaluation import MaterialEvaluation, NeuralEvaluation


FIELDS = [
    "game", "opponent", "neural_color", "result", "outcome", "termination",
    "plies", "full_moves", "duration_seconds", "moves_uci", "moves_san",
    "primary_model", "opponent_model", "depth", "max_plies", "seed",
]


def choose_move(board, side, opponent, primary, secondary, depth, rng):
    if side == "neural":
        return ABPruning(board, primary, depth=depth)
    if opponent == "random":
        legal = list(board.legal_moves)
        return rng.choice(legal) if legal else None
    return ABPruning(board, secondary, depth=depth)


def play_game(number, opponent, primary, secondary, depth, max_plies, rng, model_path, opponent_path, seed):
    board = chess.Board()
    neural_white = number % 2 == 1
    moves_uci, moves_san = [], []
    start = time.perf_counter()
    termination = ""
    outcome = "unfinished"
    result = "*"

    while not board.is_game_over(claim_draw=True) and board.ply() < max_plies:
        is_neural_turn = board.turn == neural_white
        side = "neural" if is_neural_turn else "opponent"
        move = choose_move(board, side, opponent, primary, secondary, depth, rng)
        if move is None or move not in board.legal_moves:
            termination = "invalid_or_missing_move"
            break
        moves_san.append(board.san(move))
        moves_uci.append(move.uci())
        board.push(move)

    if board.is_game_over(claim_draw=True):
        result = board.result(claim_draw=True)
        game_outcome = board.outcome(claim_draw=True)
        termination = game_outcome.termination.name if game_outcome else "game_over"
        if result == "1/2-1/2":
            outcome = "draw"
        elif (result == "1-0") == neural_white:
            outcome = "win"
        else:
            outcome = "loss"
    elif not termination:
        termination = "move_cap"

    return {
        "game": number, "opponent": opponent,
        "neural_color": "white" if neural_white else "black",
        "result": result, "outcome": outcome, "termination": termination,
        "plies": board.ply(), "full_moves": board.fullmove_number,
        "duration_seconds": round(time.perf_counter() - start, 2),
        "moves_uci": " ".join(moves_uci), "moves_san": " ".join(moves_san),
        "primary_model": str(model_path), "opponent_model": str(opponent_path or ""),
        "depth": depth, "max_plies": max_plies, "seed": seed,
    }


def main():
    parser = argparse.ArgumentParser(description="Compare trained chess evaluator with baseline or another epoch.")
    parser.add_argument("--opponent", choices=["random", "material", "epoch"], default="random")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("training/epoch_snapshots/epoch_10/latest_checkpoint.pt"),
    )
    parser.add_argument("--opponent-model", type=Path)
    parser.add_argument("--games", type=int, default=5)
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument("--seed", type=int, default=301)
    parser.add_argument("--output", type=Path, default=Path("testing/results/matches.csv"))
    args = parser.parse_args()

    if args.games < 1 or args.depth < 1 or args.max_plies < 1:
        parser.error("--games, --depth and --max-plies must be positive")
    if not args.model.is_file():
        parser.error(f"Primary model not found: {args.model}")
    if args.opponent == "epoch" and (args.opponent_model is None or not args.opponent_model.is_file()):
        parser.error("--opponent epoch requires an existing --opponent-model")
    if args.output.exists():
        parser.error(f"Output already exists; choose a new --output to preserve results: {args.output}")

    primary = NeuralEvaluation(str(args.model))
    secondary = MaterialEvaluation if args.opponent == "material" else (
        NeuralEvaluation(str(args.opponent_model)) if args.opponent == "epoch" else None
    )
    rng = random.Random(args.seed)
    rows = []
    for number in range(1, args.games + 1):
        row = play_game(number, args.opponent, primary, secondary, args.depth,
                        args.max_plies, rng, args.model, args.opponent_model, args.seed)
        rows.append(row)
        print(f"Game {number}/{args.games}: {row['outcome']} ({row['termination']}), "
              f"{row['plies']} plies, {row['duration_seconds']:.1f}s", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    counts = {label: sum(row["outcome"] == label for row in rows)
              for label in ("win", "draw", "loss", "unfinished")}
    print(f"Summary (neural engine): {counts}")
    print(f"Saved: {args.output}")
    if counts["unfinished"]:
        print("Note: unfinished games are not counted as draws or wins.")


if __name__ == "__main__":
    main()
