import chess

from engine.engine import ChessEngine
from engine.search import RandomSearch, ABPruning
from engine.uci import UCI

from training.evaluation import MaterialEvaluation

engine = ChessEngine(search=ABPruning, evaluator=MaterialEvaluation)

uci = UCI(engine)
uci.loop()