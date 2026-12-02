"""Smoke for v2_receiving_yards_coherence: base (DEFAULT + replay) against base + the flag, which rows move and by how much."""
import logging
import sys
sys.path.insert(0, r'E:\NFLScholar')
logging.disable(logging.WARNING)
import pandas as pd  # noqa: E402
from data.weekly_projections import build_weekly_projections, DEFAULT_FEATURES  # noqa: E402

BASE = (set(DEFAULT_FEATURES) - {'v2_receiving_yards_coherence'}) | {'v2_historical_injury_replay', 'v2_historical_reserve_replay'}
CASES = [(2024, 10), (2026, 5)]
cols = ['Player', 'Pos', 'Team', 'receiving_yards', 'passing_yards', 'Model Proj Pts']
for year, week in CASES:
    out = []
    for feats in (BASE, BASE | {'v2_receiving_yards_coherence'}):
        build_weekly_projections.clear()
        b, _ = build_weekly_projections(year, week, 'Full PPR', as_of_week=week, apply_injury=False, features=frozenset(feats))
        out.append(b[cols].set_index(['Player', 'Pos', 'Team']))
    j = out[0].join(out[1], rsuffix=' flag')
    j['d_yds'] = j['receiving_yards flag'] - j['receiving_yards']
    j['d_pts'] = j['Model Proj Pts flag'] - j['Model Proj Pts']
    moved = j[j['d_pts'].abs() > 0.05]
    print(f'\n{year} week {week}: {len(j)} rows, {len(moved)} moved > 0.05 pts; QB lines moved: '
          f'{int((j.xs("QB", level="Pos")["passing_yards flag"] != j.xs("QB", level="Pos")["passing_yards"]).sum())}')
    team = j.groupby(level='Team')[['receiving_yards', 'receiving_yards flag']].sum()
    team['factor'] = team['receiving_yards flag'] / team['receiving_yards']
    print('team factors:', team['factor'].describe()[['min', '50%', 'max']].round(3).to_dict())
    print('pts per yard on moved rows:', round(float((moved['d_pts'] / moved['d_yds']).median()), 3))
    print(moved.reindex(moved['d_pts'].abs().sort_values(ascending=False).index).head(8)
          [['receiving_yards', 'receiving_yards flag', 'Model Proj Pts', 'Model Proj Pts flag', 'd_pts']].round(2).to_string())
