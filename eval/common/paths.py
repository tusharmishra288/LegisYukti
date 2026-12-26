"""Shared paths. Every eval module runs from the repo root: `python -m eval.<stage>.<module>`."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EVAL = ROOT / "eval"
GOLDENS = EVAL / "goldens"
RESULTS = EVAL / "results"          # gitignored: run outputs
BASELINES = EVAL / "baselines"      # committed: the pinned baseline snapshot
RESULTS.mkdir(exist_ok=True)
