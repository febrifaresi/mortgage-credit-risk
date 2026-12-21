"""Run the whole credit-risk pipeline, end to end.

    python run_all.py                 # every stage
    python run_all.py --from pd_model # resume from a stage
    python run_all.py --only ecl      # one stage

Order matters: macro and gold_outcomes feed gold_snapshots; the PD model
feeds the LGD and ECL stages; the app data and figures read the reports.
The raw Freddie Mac zips must already sit in data/raw (see data/raw/SOURCES.md).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def _pytest(path: str):
    def run():
        code = subprocess.call([sys.executable, "-m", "pytest", "-q", path], cwd=ROOT)
        if code:
            raise SystemExit(f"tests failed: {path}")
    return run


def _module(name: str, fn: str):
    def run():
        mod = __import__(name)
        return getattr(mod, fn)()
    return run


def _notebooks():
    subprocess.check_call([sys.executable, "notebooks/build_notebooks.py"], cwd=ROOT)


STAGES = [
    ("bronze", _module("ingest_bronze", "ingest")),
    ("silver", _module("silver", "build")),
    ("macro", _module("macro", "build")),
    ("gold_outcomes", _module("gold_outcomes", "build")),
    ("gold_snapshots", _module("gold_snapshots", "build")),
    ("test_pipeline", _pytest("tests/test_pipeline.py")),
    ("pd_model", _module("pd_model", "run")),
    ("lgd_model", _module("lgd_model", "run")),
    ("ecl", _module("ecl", "run")),
    ("test_models", _pytest("tests/test_models.py")),
    ("figures", _module("figures", "build")),
    ("app_data", _module("export_app_data", "build")),
    ("notebooks", _notebooks),
]


def main():
    names = [n for n, _ in STAGES]
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", choices=names)
    ap.add_argument("--only", choices=names)
    a = ap.parse_args()
    todo = STAGES
    if a.only:
        todo = [s for s in STAGES if s[0] == a.only]
    elif a.start:
        todo = STAGES[names.index(a.start):]
    t0 = time.time()
    for name, fn in todo:
        t = time.time()
        print(f"\n=== {name} ===", flush=True)
        fn()
        print(f"--- {name} done in {time.time() - t:,.0f}s", flush=True)
    print(f"\nall done in {(time.time() - t0) / 60:,.1f} min")


if __name__ == "__main__":
    main()
