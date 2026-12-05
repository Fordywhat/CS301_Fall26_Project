Chessbot Evaluation Files
These files were added to integrate trained PyTorch chess-position evaluators with the engine's alpha-beta search and to run reproducible preliminary matches against random, material-based, and other trained-epoch opponents. Match outcomes are reported from the primary neural engine's perspective.

EVALUATION:
- training/evaluation.py: Provides the NeuralEvaluation interface for loading a trained model and evaluating chess boards during alpha-beta search. It also provides MaterialEvaluation as a conventional material-based comparison. Full training checkpoints may require trusted-checkpoint loading; never load untrusted pickle checkpoints with weights_only=False.
- training/test_neural_evaluation.py: Runs an integration check showing that the neural evaluator can be used with the chess engine and its search implementation. This is a functionality check, not a playing-strength benchmark.

TESTING:
- testing/run_matches.py: Runs automated matches using the primary neural evaluator against a random-move opponent, a material evaluator, or a second neural checkpoint (--opponent random|material|epoch). Supports --model, --opponent-model, --games, --depth, --max-plies, --seed, and --output. Alternates the primary model's playing color by game number. Tracks outcomes, termination, plies, runtime, and every move in UCI and SAN notation. Reproducible random choices use the supplied seed. Reaching the move cap is recorded as unfinished, not automatically as a draw. Existing output files are not overwritten.

OUTPUT FILES:
- testing/results/epoch7_vs_random.csv: Five depth-2 games using the Epoch 7 checkpoint against random legal moves (seed 301). Epoch 7 won all five by checkmate; lengths were 43, 42, 41, 28, and 31 plies (37 plies on average).
- testing/results/epoch7_vs_epoch10.csv: Five depth-2 games with Epoch 7 as the primary model and Epoch 10 as the opponent. Epoch 7 lost all five by checkmate.
- testing/results/epoch10_vs_epoch7.csv: Five depth-2 games with Epoch 10 as the primary model and Epoch 7 as the opponent. Epoch 10 won all five by checkmate.
- testing/results/epoch7_vs_material.csv: Suggested output name for a specifically identified Epoch 7 vs. material comparison; do not treat this file or its results as confirmed until that run is performed.

RUNNING TESTS:
Run from the repository root with the project's virtual environment activated.
- Epoch 7 vs random (5 games):
  python -m testing.run_matches --opponent random --model training/checkpoints/full_training/epoch_snapshots/epoch_07/latest_checkpoint.pt --games 5 --depth 2 --seed 301 --output testing/results/epoch7_vs_random.csv
- Epoch 7 vs Epoch 10 (5 games):
  python -m testing.run_matches --opponent epoch --model training/checkpoints/full_training/epoch_snapshots/epoch_07/latest_checkpoint.pt --opponent-model training/checkpoints/full_training/epoch_snapshots/epoch_10/latest_checkpoint.pt --games 5 --depth 2 --output testing/results/epoch7_vs_epoch10.csv
Choose a NEW --output filename when rerunning; the runner deliberately refuses to overwrite existing results.

PRELIMINARY FINDINGS:
The two epoch-comparison runs completed ten games in total, all won by Epoch 10. Comparison of their recorded moves_uci fields confirmed only two unique move sequences, one for each assignment of playing colors, each repeated five times. Thus the ten matches are not ten independent game trajectories. The results establish functioning checkpoint comparison and an advantage for Epoch 10 in these two tested trajectories, not a general or statistically established superiority. The five Epoch 7 vs random wins demonstrate basic gameplay functionality against a weak baseline, not competitive playing strength.

EVALUATION HANDOFF:
The testing team can use exported weights-only models under training/results/exported_models/ or trusted epoch checkpoints under training/checkpoints/full_training/epoch_snapshots/. Keep the model architecture, board encoding, and evaluation scale consistent with training. Use the CSV move histories to audit games and detect duplicates. For stronger comparisons, vary starting positions, alternate colors, and report distinct trajectories separately from repeated runs. Large datasets and full checkpoints should not be committed to Git without reviewing repository size limits and release-asset practices.
