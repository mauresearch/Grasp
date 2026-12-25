"""Entry point for GRASP experiments and archived-result verification."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
# Spyder: change MODE to "simulate" to run all simulation experiments with F5.
MODE = "verify"
INCLUDE_HARDWARE = False
WORKERS = 4
SIMULATIONS = (
    "calibrate", "gpu_sensitivity", "primary_comparison", "robustness",
    "forwarding_sensitivity", "crowded_reference",
)
AUDITS = ("verify_gpu", "verify_primary", "verify_robustness")
TESTS = ("test_memory", "test_forwarding", "test_integration")
HARDWARE = ("measure_initial_timing", "measure_context_timing", "measure_prefix_agreement")


def execute(folder, script, env, *args):
    print(f"\n=== {script.replace('_', ' ')} ===", flush=True)
    subprocess.run([sys.executable, str(ROOT / folder / (script + ".py")), *map(str, args)],
                   cwd=ROOT, env=env, check=True)


def verify_recorded_data():
    provenance = json.loads((ROOT / "results/provenance.json").read_text())
    for name, digest in provenance["recorded_csv_sha256"].items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Recorded file changed: {name}")
    counts = {"calibration/calibration_raw.csv": 54, "gpu_sensitivity/raw.csv": 54,
              "primary/raw.csv": 180, "robustness/raw.csv": 100,
              "forwarding/raw.csv": 81, "crowded_reference/raw.csv": 40}
    for path, expected in counts.items():
        with (ROOT / "results" / path).open(newline="") as stream:
            count = sum(1 for _ in csv.DictReader(stream))
        if count != expected:
            raise RuntimeError(f"{path}: expected {expected}, found {count}")
    print(f"Verified archived CSV checksums and {sum(counts.values())} simulation records.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("verify", "simulate", "test"), default=MODE)
    parser.add_argument("--workers", type=int, default=WORKERS)
    parser.add_argument("--hardware", action="store_true", default=INCLUDE_HARDWARE,
                        help="also measure local Ollama models (simulate mode)")
    parser.add_argument("--output", type=Path, default=ROOT / "runs")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.hardware and args.mode != "simulate":
        parser.error("--hardware requires --mode simulate")
    output = args.output.resolve()
    archive = ROOT / "results"
    if output == archive or archive in output.parents or output in archive.parents:
        parser.error("Choose an output directory separate from the archived results.")
    env = dict(os.environ, GRASP_WORKERS=str(args.workers), MPLBACKEND="Agg",
               GRASP_RESULTS=str(output), GRASP_HARDWARE_RESULTS=str(output / "hardware"))
    if args.mode == "verify":
        verify_recorded_data()
        # The GPU audit writes its statistics; use a scratch copy to protect the archive.
        with tempfile.TemporaryDirectory() as temp:
            checked = Path(temp) / "results"
            shutil.copytree(archive, checked)
            for script in AUDITS:
                execute("simulation", script, dict(env, GRASP_RESULTS=str(checked)))
        execute("figures", "plot_figure_values", env, output / "archived_figures")
    elif args.mode == "test":
        for script in TESTS:
            execute("simulation", script, env)
        for script in HARDWARE:
            execute("hardware", script, env, "--self-test")
    else:
        for script in SIMULATIONS:
            execute("simulation", script, env)
        execute("reference", "run_reference", env)
        for script in AUDITS:
            execute("simulation", script, env)
        if args.hardware:
            for script in HARDWARE:
                execute("hardware", script, env)
    print(f"\nCompleted {args.mode}. Output: {output}", flush=True)


if __name__ == "__main__":
    main()
