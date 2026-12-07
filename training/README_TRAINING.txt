Chessbot Training Files

These files were added for implementation of a supervised regression training of a PyTorch neural network for predicting Stockfish-style chess-position evaluations. The trained evaluator is intended to be used by the engine's alpha-beta search.

TRAINING:

- model.py: Defines the `ChessEvaluationNet` multilayer perceptron, which accepts an 8×8×6 board matrix and predicts one numerical position evaluation. It also includes a simple forward-pass check.
- dataset.py: Loads a single `.npz` archive containing board matrices (`X`) and evaluations (`y`) as a PyTorch dataset. It converts inputs to floating-point tensors and scales centipawn labels by 1,000.
- smoke_test.py: Runs a small supervised-training experiment to confirm that data loading, backpropagation, and validation work. It reports losses and sample predictions before larger training jobs.
- train.py: Trains the model on the 1-million-position sample using separate training, validation, and held-out partitions. It tracks training metrics and saves the best checkpoint and experiment results.
- sharded_dataset.py: Provides a dataset interface that maps global indices to positions stored across multiple `.npz` shards. It caches one shard at a time and includes boundary-index checks.
- train_shards.py: Prototypes training one matrix shard at a time, with a separate shard used for validation. It measures shard-loading and training behavior before full-scale execution.
- train_full.py: Runs the full shard-by-shard training workflow with deterministic shard assignments, within-shard shuffling, validation, and best-model selection. It supports development and production modes, saves progress after each shard, and resumes interrupted training.
- checkpoint.py: Saves and restores model weights, optimizer state, epoch/shard progress, training history, and random-number-generator states. It supports separate checkpoint directories and checks that the saved shard manifest matches the active experiment.
- test_checkpoint.py: Verifies checkpoint restoration, including model weights, optimizer state, RNG state, and progress metadata. It also checks that mismatched shard manifests are rejected.
- export_results.py: Extracts the completed epochs' validation metrics and recorded times from the full-training checkpoint into a CSV file. This makes the training history easy to review or share.
- export_models.py: Extracts weights-only PyTorch files from the individual epoch snapshots. These files let teammates load and compare models from different epochs without needing the full optimizer state. 

DATA:

- verify_full_matrix.py: Checks every downloaded matrix archive for required arrays, expected shapes and data types, valid value ranges, and matching numbers of inputs and labels. It reports the total number of valid positions and flags corrupted or incompatible shards.

OUTPUT FILE

- checkpoints/full_training/latest_checkpoint.pt: Latest full training state, primarily for resuming an interrupted run.
- checkpoints/full_training/best_model.pt: Model selected by the lowest validation loss, not necessarily the strongest gameplay model.
- checkpoints/full_training/epoch_snapshots/epoch_XX/latest_checkpoint.pt: Full model and optimizer state after each completed epoch, when epoch snapshots are enabled.
- results/full_training_history.csv: Exported validation history produced by `export_results.py`.
- results/exported_models/epoch_XX_weights.pt: Weights-only models produced by `export_models.py` for the testing team.

TRAINING HANDOFF:

The training pipeline produces a best-model checkpoint under `training/checkpoints/full_training/` after validation selects an epoch. The engine team can load its model weights using the architecture in `training/model.py`; the board encoding and evaluation scale must remain consistent with training.
