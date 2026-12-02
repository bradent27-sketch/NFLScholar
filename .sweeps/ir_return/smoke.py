"""Smoke for v2_debut_starter_full_role: which rows move, base (DEFAULT + replay) against base + the flag."""
import logging
import sys
sys.path.insert(0, r'E:\NFLScholar')
logging.disable(logging.WARNING)
import pandas as pd  # noqa: E402
from data.weekly_projections import build_weekly_projections, DEFAULT_FEATURES  # noqa: E402

BASE = set(DEFAULT_FEATURES) | {'v2_historical_injury_replay', 'v2_historical_reserve_replay'}
CASES = [(2023, 5), (2024, 10), (2024, 11), (2026, 3)]
cols = ['Player', 'Pos', 'Team', 'Expected Snap Share', 'Model Proj Pts']
for year, week in CASES:
    out = []
    for label, feats in (('base', BASE), ('flag', BASE | {'v2_debut_starter_full_role'})):
        build_weekly_projections.clear()
        b, _ = build_weekly_projections(year, week, 'Full PPR', as_of_week=week, apply_injury=False, features=frozenset(feats))
        out.append(b[cols].set_index('Player'))
    j = out[0].join(out[1][['Expected Snap Share', 'Model Proj Pts']], rsuffix=' flag')
    j['d'] = j['Model Proj Pts flag'] - j['Model Proj Pts']
    moved = j[j['d'].abs() > 0.05].sort_values('d')
    print(f'\n{year} week {week}: {len(moved)} rows moved')
    print(moved.round(3).to_string())
