# GRASP

Simulation and experimental data for GRASP, a mobility-aware speculative decoding and migration policy for LLM inference at the mobile edge.

## Requirements

- Python 3.10 or later
- NumPy, SciPy and Matplotlib
- Ollama only for optional local model measurements

The simulator runs on a CPU. It does not require a GPU, an Ollama server, or model-weight downloads.

```bash
python -m pip install -r requirements.txt
```

## Run

All experiments are accessible through one entry point, `run.py`.

```bash
# Verify recorded results and regenerate plots 4, 6 and 7 from recorded values
python run.py

# Run the complete simulation evaluation, including calibration and reference studies
python run.py --mode simulate --workers 4

# Run simulator regression and measurement-script self-tests
python run.py --mode test

# Run the complete simulation evaluation and repeat local hardware measurements
python run.py --mode simulate --hardware
```

In Spyder, open `run.py` and press F5. The default `MODE = "verify"` checks the archived results without a lengthy rerun. Set `MODE = "simulate"` to execute the simulation evaluation; set `INCLUDE_HARDWARE = True` to include local measurements. Set `WORKERS` to suit available CPU and RAM. Run from a writable location. New outputs are written to `runs/` (or use `--output PATH`), not to `results/`. A full simulation campaign can take considerable time. Some experiments automatically resume from incomplete results in the selected output directory.

## Repository layout

| Directory | Contents |
| --- | --- |
| `simulation/` | Shared simulator, experiment drivers, statistics, checks and regression tests |
| `reference/` | Separate unbounded reference simulator and experiment driver |
| `hardware/` | Local Ollama timing and prefix-agreement measurement programs |
| `results/` | Archived numerical records, experiment configurations and measurement archives |
| `figures/` | Paper figures and plotting data |

## Simulation evaluation

| Experiment | Recorded runs | Purpose |
| --- | ---: | --- |
| Prefill calibration | 54 | Select matched prefill caps with independent calibration seeds |
| GPU sensitivity | 54 | Sensitivity to alternative GPU timing coefficients |
| Primary comparison | 180 | Nominal and uncertain mobility/communication scenarios with matched baselines |
| Robustness | 100 | Acceptance replay, crowded trains, finite/unbounded cache, and 70B target |
| Forwarding sensitivity | 81 | Shared-link forwarding payload, congestion and memory sensitivity |
| Crowded-load reference | 40 | Arrival-window and server-level SLO diagnostics |
| Unbounded reference | Aggregate means | Main reference comparison and component ablation |

All matched policies share a tuning budget. Selected prefill caps are GRASP 128, Pallas-Matched 512 and SoftHO-Matched 128. Calibration seeds do not overlap the primary test seeds. The primary analysis uses paired seed-level comparisons and Holm correction across 12 tests; additional experiments are descriptive.

The finite-cache/shared-link experiments and the unbounded reference configuration are intentionally distinct. The reference code reproduces its main and ablation configurations; the recorded reference data contain only aggregate means, not the original individual seeds. A generated run may differ in measured wall-clock and controller timing. The reference runner also contains optional sensitivity configurations, disabled by default.

## Local measurements

Install and start Ollama separately. Use `ollama list` to inspect installed models. The scripts use the local API at `127.0.0.1:11434`. The timing and agreement profiles were measured using the specified model tags in the measurement scripts; inspect their model constants before starting. Model tags, quantization, placement, versions and hardware affect timings. The optional measurement programs use the installed models and do not download them.

The recorded archives under `results/hardware/` contain 36 initial timing measurements, 48 context-timing measurements and 72 greedy prefix-agreement rounds. The simulator uses the recorded acceptance profiles in `simulation/acceptance_profiles.json` and corresponding rounds are in `results/observed_rounds.csv`. The agreement trace is not a measurement of stochastic acceptance.

## Data and figures

- `results/primary/`: primary data, confidence intervals, paired comparisons and configuration.
- `results/robustness/`: per-run, arrival-window and server records.
- `results/gpu_sensitivity/`, `results/calibration/`, `results/forwarding/`, `results/crowded_reference/`: individual run records and summaries.
- `results/reference/`: recorded reference and ablation means.
- `results/provenance.json`: original experiment manifests and archived CSV checksums. Numerical records were retained; release source hashes identify the consolidated implementation rather than the original execution environment.

All seven paper figures are included as PNG files. Verification mode regenerates Figures 4, 6 and 7 from their recorded plotting values into the output directory; these plots use archived data, not a new simulation run. The remaining paper figures are included for reference.

Cache budgets represent logical KV-cache memory. Rejection, unfinished-request counts and completion fractions should be reported alongside conditional latency. The forwarding payload configurations are simulation proxies rather than implementations of a production wire protocol.
