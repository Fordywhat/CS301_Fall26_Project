import chess

from engine.engine import ChessEngine
from engine.search import ABPruning
from engine.uci import UCI

from training.evaluation import NeuralEvaluation

MODEL_PATH = "training/results/exported_models/epoch_10_weights.pt"

engine = ChessEngine(search=ABPruning, evaluator=NeuralEvaluation(MODEL_PATH),)

uci = UCI(engine)
uci.loop()