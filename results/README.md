# Supplementary execution-backend experiments

This branch contains the released training implementation together with per-seed results for the execution-backend comparisons and reconstructed candidate experiments. Files were recorded on an NVIDIA T4 for five seeds and 100,000 environment steps per run. Each JSON records the exact resolved environment and configuration. The two timing directories are separate executions using the same five seeds.

From `amrl-fast-linux`, run the timing comparison with:

```bash
python scripts/reviewer_timing_audit.py --mode baseline --environment CartPole-v1 --seed 0 --steps 100000 --interval 10000 --episodes 20 --output baseline.json
python scripts/reviewer_timing_audit.py --mode compile --environment CartPole-v1 --seed 0 --steps 100000 --interval 10000 --episodes 20 --output compile.json
python scripts/reviewer_timing_audit.py --mode cuda-graph --environment CartPole-v1 --seed 0 --steps 100000 --interval 10000 --episodes 20 --output graph.json
```

The compilation field records inclusive first-signature call time, including execution and cache lookup. The graph capture time is included in initialization. CUDA Graphs cover the fixed-shape, no-gradient PPO policy body.

The reconstructed candidates are separate development experiments, and do not represent the original AT-v1/v2 implementations. Their results include per-run candidate execution and output monitoring. Evaluation reward scales and environment versions are recorded per experiment; MountainCar runs did not learn an effective strategy. Numerical summaries in `analysis/` are derived from the saved records.

To regenerate the tabular analysis, install NumPy and SciPy in the project environment, then run `python results/analysis/analyze.py` from the repository root. Confidence intervals are exploratory, with five paired seeds per environment.
