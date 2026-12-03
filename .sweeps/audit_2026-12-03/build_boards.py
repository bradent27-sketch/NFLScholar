"""Whole-model audit 2026-12-03, step 1: build the boards the audit checks, the same way the app does (ui/board_session.py
build_board): 2026 week 13 in all three scoring modes, with the app's availability fingerprint. Saves each board and its
meta to .sweeps/audit_2026-12-03/board_<week>_<scoring>.pkl. Run from the repo root (E:\\NFLScholar)."""
import logging
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.disable(logging.WARNING)
from data.weekly_projections import build_weekly_projections  # noqa: E402
from ui.board_session import board_inputs  # noqa: E402

OUT = Path(__file__).resolve().parent
YEAR = 2026
WEEK = int(sys.argv[1]) if len(sys.argv) > 1 else 13

for scoring in ('Full PPR', 'Half-PPR', 'Standard'):
    t = time.time()
    inputs = board_inputs(YEAR, WEEK)
    df, meta = build_weekly_projections(YEAR, WEEK, scoring, availability_fingerprint=inputs[0])
    path = OUT / f"board_{WEEK}_{scoring.replace(' ', '_')}.pkl"
    with open(path, 'wb') as fh:
        pickle.dump({'df': df, 'meta': meta, 'inputs': inputs}, fh)
    print(f'{scoring}: {len(df)} rows, {df.shape[1]} columns, {time.time() - t:.0f} s -> {path.name}', flush=True)
