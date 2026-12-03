import chess
import sys

class UCI:
    def __init__(self, engine):
        self.engine = engine
        self.board = chess.Board()

    def loop(self):
        while True:
            command = input().strip()

            if command == "uci":
                self.uci()

            elif command == "isready":
                print("readyok", flush=True)

            elif command == "ucinewgame":
                self.board = chess.Board()

            elif command.startswith("position"):
                self.position(command)

            elif command.startswith("go"):
                self.go(command)

            elif command == "quit":
                break

    def uci(self):
        print("id name CS301_Fall26_Project")
        print("id author Ford Cull, John Ross Baker, John Courtney, Jonathan Stilz")
        print("uciok", flush=True)

    def position(self, command):
        parts = command.split()

        if parts[1] == "startpos":
            self.board = chess.Board()
            moves_index = 2

        elif parts[1] == "fen":
            moves_index = parts.index("moves") if "moves" in parts else len(parts)
            fen = " ".join(parts[2:moves_index])
            self.board = chess.Board(fen)

        else:
            return

        if "moves" in parts:
            moves_index = parts.index("moves") + 1

            for move in parts[moves_index:]:
                self.board.push_uci(move)

    def go(self, command):
        parts = command.split()

        depth = 3

        if "depth" in parts:
            depth = int(parts[parts.index("depth") + 1])

        move = self.engine.choose_move(self.board, depth=depth)

        if move is None:
            print("bestmove 0000", flush=True)
            return

        print(f"bestmove {move.uci()}", flush=True)