import numpy as np

def encode_board(fen):
    matrix = np.zeros((8, 8, 6), dtype=np.int8)

    pieces = "pnbrqk"
    board = fen.split()[0]

    for row, rank in enumerate(board.split("/")):
        col = 0

        for piece in rank:
            if piece.isdigit():
                col += int(piece)
            else:
                channel = pieces.index(piece.lower())
                value = 1 if piece.isupper() else -1

                matrix[row, col, channel] = value
                col += 1

    return matrix

if __name__ == "__main__":
    import csv

    with open("positions.csv", newline="") as file:
        row = next(csv.DictReader(file))

    matrix = encode_board(row["fen"])

    print("Shape:", matrix.shape)
    print("Pawn matrix:")
    print(matrix[:, :, 0])
    print("Evaluation:", row["evaluation"])