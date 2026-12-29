# Braess Effects and Gateway-Exposure Screening in Decentralized Security-Service Chain Routing

This repository contains the experiment code, unit tests, and retained results for the routing-game analysis, gateway-exposure screening, load-aware comparator, dynamic demand evaluations, and packet-level emulation.

## Contents

- `artifact/`: analytical solvers, security-weighted and scenario-based screening modules (`r2_extensions.py`), experiment drivers (`run_revision_checks.py`, `run_published_comparison.py`, `run_r2_experiments.py`, `mc_high_precision.py`), unit tests (`tests/`), and retained CSV and JSON results (`original_results/`, `revision_results/`, `r2_results/`).
- `emulation/`: Docker and Mininet testbed, calibration and policy protocols, configuration manifests, packet-trace deviation script (`analyze_r2_deviations.py`), and retained summaries (`results/`, `r2_deviation_analysis.json`, `r2_deviation_analysis.csv`).
- `literature/comparator-mapping.md`: mapping and restrictions of the fixed-placement LBCD-Heu comparison.
- `BUILD.md`: full reproduction commands.

## Code and Data

Release [`tnsm-artifact-2026-09-29`](https://github.com/dcommey-research/braess-paradox-in-networks/releases/tag/tnsm-artifact-2026-09-29) provides the large packet traces, stage traces, calibration data, and SHA-256 hashes. This repository tracks all scripts, tests, and compact numerical results.

## Quick Verification

1. Create a Python virtual environment.
2. Install the pinned requirements.
3. Run all unit tests in `artifact/tests/`.

```sh
python3 -m venv .venv
.venv/bin/pip install -r artifact/requirements-revision.txt
cd artifact
../.venv/bin/python -m unittest discover -s tests -v
```

To regenerate the dynamic demand, security-preference, and bisection results, run:

```sh
.venv/bin/python artifact/run_r2_experiments.py
```

To regenerate only the Monte Carlo statistics, run:

```sh
.venv/bin/python artifact/mc_high_precision.py
```

This script solves all 1,000 instances to a relative gap of 1e-9. It counts an instance as Braessian when the unrestricted penalty is more than 0.1%. The file `artifact/r2_results/mc_high_precision_summary.json` contains the reported Monte Carlo values. The files in `artifact/original_results/` contain the initial Frank-Wolfe solutions. In those files, the `paradox` field also includes penalties that are only solver error.

To regenerate the packet-trace deviation analysis after extracting the `braessian-split-001` packet traces from the release archive into `emulation/results/`, run:

```sh
.venv/bin/python emulation/analyze_r2_deviations.py
```
