import chess

class ChessEngine:

    def __init__(self, search, evaluator):

        self.evaluator = evaluator

        self.search = search

    def choose_move(self, board: chess.Board, **kwargs) -> chess.Move | None:

        return self.search(board, self.evaluator, **kwargs)

    def play(self, board: chess.Board):
        
        while not board.is_game_over():
            move = self.choose_move(board)

            if move is None:
                break

            print(f"{board.fullmove_number}. {board.san(move)}")
            board.push(move)

        print(board)
        print("Game over!")