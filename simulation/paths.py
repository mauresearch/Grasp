from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("GRASP_RESULTS", str(ROOT.parent / "runs"))).resolve()
