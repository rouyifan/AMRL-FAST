# AMRL-Fast

**AMRL-Fast: Stability-Guarded Operator Substitution for Efficient Dual-Loop Meta-Reinforcement Learning**

Reference implementation for **AMRL-Fast**: a profiling-guided, stability-guarded
operator-substitution framework that reduces supervisory computation costs in
dual-loop meta-reinforcement learning (instantiated on a PPO--LSTM Adaptive
Meta-Reinforcement Learning architecture) without changing the learning objective
or the meta-controller logic.

AMRL-Fast combines hierarchical profiling, ROI-informed candidate prioritization,
output- and gradient-level fidelity screening, staged activation, and runtime
fallback. With an existing calibrated substitution map (excluding one-time
offline calibration), the full-run comparison reports a 20.0% wall-clock
reduction and reduces runtime overhead relative to the static Optuna baseline
from 35.1% to 8.1%. Across four primary tasks, discrete mutual information
$I(U;\Delta R)$ remains comparable as a small-sample adaptation diagnostic
(0.834 vs. 0.836 bits), derived adaptation information throughput increases by
approximately 24% primarily through shorter execution time, and five-seed paired
comparisons show no statistically detectable degradation in final return.

## Repository layout

```text
amrl-fast-linux/          # Main experiment package (Linux / CUDA)
├── amrl_fast/            # Core library: agent, envs, experiment, kernels,
│                         # LSTM meta-controller, statistics, telemetry
├── configs/              # One YAML config per environment / protocol
├── scripts/              # Benchmark, preflight, audit and probe entry points
├── tests/                # Unit tests
├── artifacts/            # Provenance and audit notes
├── requirements-*.txt    # Pinned environment variants
└── pyproject.toml
third_party/alphatensor/  # DeepMind AlphaTensor reference factorization
                          # (required reference benchmark route, see below)
```

## Installation

```bash
cd amrl-fast-linux
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-linux.txt
```

`Hopper-v2`, `Walker2d-v2` and `HalfCheetah-v2` are legacy Gym IDs. On a modern
Gymnasium/MuJoCo stack, pass `--allow-version-fallback` to resolve to `-v4`;
every result file records the resolved ID. Do not present a `-v4` result as
`-v2` without making that version change explicit.

For an exact legacy `-v2` attempt, additionally install:

```bash
pip install -r requirements-legacy-mujoco-v2.txt
```

## Running experiments

Run the paired one-seed preflight first. It writes raw delayed-MI pairs, reward
curves, component timings, fidelity and forced-fallback checks to
`artifacts/preflight/`, and marks every output as development-only:

```bash
python scripts/preflight_validation.py \
  --environments Hopper-v2 Walker2d-v2 \
  --seed 0 --timesteps 1024 --adaptation-interval 128 \
  --evaluation-episodes 2 --allow-version-fallback --device cuda
```

Do not start the five-seed runs unless `preflight_acceptance.json` reports
`all_checks_pass: true` for both environments.

```bash
python scripts/run_benchmark.py --config configs/hopper-v2.yaml \
  --allow-version-fallback --device cuda
python scripts/run_benchmark.py --config configs/walker2d-v2.yaml \
  --allow-version-fallback --device cuda
```

Each completed paired five-seed run writes
`results/<environment>/{runtime,performance,adaptation,profiling,stability}.json`:

- `runtime.json` — AMRL / AMRL-Fast wall-clock time and relative reduction
- `performance.json` — final returns over 20 evaluation episodes per seed
- `adaptation.json` — discrete joint plug-in $I(U;\Delta R)$, paired seed-level
  $p$-value, paired Cohen's $d_z$
- `profiling.json` — AMRL component times
- `stability.json` — fallback count/ratio and NaN/Inf count for AMRL-Fast

Results are produced by the experiment scripts. Additional backend comparison configurations and results are maintained separately.

## Implementation notes

This release provides the AMRL-Fast framework implementation and experimental execution backends. The main results above are reported in the paper. The exact AT-v2 implementation and profiling configuration underlying the original timing comparison are not included in this release. The included AlphaTensor-derived candidates are independently reconstructed implementations.

## Execution backend

`AMRL-Fast-Rebuilt-Kernel` is the reconstructed execution candidate family. It
targets the controller's real combined four-gate LSTM tensors
(`[B,5] @ [1024,5]^T` and `[B,256] @ [1024,256]^T`) through PyTorch's native
ATen LSTM-cell forward/backward implementation, and also screens an `addmm`
four-gate route. The fastest route that passes the same fidelity and speed
criteria is selected per GPU.

The separately identified public DeepMind 4x4x4 rank-49 factorization is used
as a reference benchmark route. A copy is included under `third_party/alphatensor`; to obtain it separately:

```bash
git clone https://github.com/google-deepmind/alphatensor.git third_party/alphatensor
```

`scripts/benchmark_rebuilt_lstm.py` measures the manual controller operation,
the public rank-49 reference, and the rebuilt four-gate backend, recording
forward, backward and forward+backward latencies plus output/gradient fidelity.

The rebuilt backend is admitted before every Fast seed only when output
correlation $\ge$ 0.999, gradient correlation $\ge$ 0.99, relative L2 error
$\le$ 5e-3, max absolute error $\le$ 1e-1, all values are finite, and the
measured forward+backward speedup is at least 1.02x. A rejected backend stops
the Fast run when optimized execution is required.

## Tests

```bash
cd amrl-fast-linux && python -m pytest
```

## Notes on scope

AMRL-Fast is a deployment-decision framework for execution-layer substitution in
dual-loop adaptive workloads, not a universally superior runtime optimizer. It is
most effective when computationally dominant outer-loop operators are repeatedly
invoked with stable tensor shapes; workloads dominated by dynamic dimensions,
irregular operators, or extreme numerical sensitivity are less directly
applicable.

## AlphaTensor-derived candidates

The candidate implementations and their factor files are available for development experiments. On a CUDA system, run the following from `amrl-fast-linux`:

```bash
python scripts/run_reconstructed_guard_smoke.py --mode guarded --factor AT-GPU-49 --admission-policy fidelity-only --output results/candidate.json
```

This command runs the reconstructed candidate with output monitoring; it does not reproduce the original AT-v2 kernel.

For execution settings and timing boundaries, see [the experimental protocol](docs/experimental_protocol.md).
