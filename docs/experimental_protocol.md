# Experimental protocol

The project provides a PPO-based adaptive learner and LSTM meta-controller. Environment settings are stored in `amrl-fast-linux/configs/`; output files contain the resolved environment, seeds, settings and measured metrics.

From `amrl-fast-linux`, run `python scripts/run_benchmark.py --config configs/cartpole-frozen-100k.yaml --device cuda` to run the paired benchmark. The backend is selected by calibration; see the JSON output for its identity and admission status. Training/evaluation and calibration have separate timing fields.

The reconstructed AlphaTensor-derived candidates use the separate `scripts/run_reconstructed_guard_smoke.py` entry point. For a short run, use `--mode guarded --factor AT-GPU-49 --admission-policy fidelity-only --output results/candidate.json`; add `--steps`, `--interval`, `--seed` and `--environment` as needed. The factor files are in `artifacts/at_public_screen/`. This mode records candidate calls, numerical checks and calibration. Its forward replaces the recurrent hidden-to-hidden product; its backward uses analytic matrix multiplication.

The exact AT-v2 implementation and profiling configuration underlying the paper's original timing comparison are not included in this release. Separate supplementary experiment results use five seeds, 100,000 environment steps, 10,000-step evaluation intervals and 20 evaluation episodes per checkpoint. Full experimental settings are stored with each result.
