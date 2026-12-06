"""Bar item 3 on one backtest week: build it with and without v2_rain_adjustment and show that only the wet-forecast teams'
listed stats move, by exactly RAIN_STAT_FACTORS. Run from the repo root:  python <this> 2022 <week>"""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.disable(logging.WARNING)
from data.weekly_projections import (DEFAULT_FEATURES, RAIN_STAT_FACTORS, build_weekly_projections,  # noqa: E402
                                     wet_forecast_teams)

year, week = int(sys.argv[1]), int(sys.argv[2])
extra = {'v2_historical_injury_replay', 'v2_historical_reserve_replay'}
kw = dict(as_of_week=week, apply_injury=False)     # as scripts/backtest_component.py builds a backtest week
base = build_weekly_projections(year, week, 'Full PPR', features=frozenset((DEFAULT_FEATURES | extra) - {'v2_rain_adjustment'}),
                                **kw)[0]
var = build_weekly_projections(year, week, 'Full PPR', features=frozenset(DEFAULT_FEATURES | extra | {'v2_rain_adjustment'}),
                               **kw)[0]
wet = wet_forecast_teams(None, year, week, historical=True)
print(f'{year} week {week}: wet-forecast teams {sorted(wet)}; factors {RAIN_STAT_FACTORS}')
key = ['Player', 'Pos', 'Team']
m = base.merge(var, on=key, suffixes=('_b', '_v'))
assert len(m) == len(base) == len(var), 'the flag changed which rows are on the board'
stats = ['passing_attempts', 'passing_yards', 'rushing_attempts', 'rushing_yards', 'targets', 'receptions',
         'receiving_yards', 'Model Proj Pts']
for s in stats:
    b, v = m[f'{s}_b'].astype(float), m[f'{s}_v'].astype(float)
    moved = ~np.isclose(b.fillna(0), v.fillna(0))
    if moved.any():
        r = (v[moved] / b[moved])
        print(f'  {s:17s} moved {int(moved.sum())} rows, teams {sorted(m.loc[moved, "Team"].astype(str).unique())}, '
              f'ratio {r.min():.4f}-{r.max():.4f}, positions {sorted(m.loc[moved, "Pos"].unique())}')
    else:
        print(f'  {s:17s} unchanged')
pts = m[['Player', 'Pos', 'Team', 'Model Proj Pts_b', 'Model Proj Pts_v']]
low = pts[(pts['Model Proj Pts_v'] / pts['Model Proj Pts_b'] < 0.9) & (pts['Model Proj Pts_b'] > 0)]
print(f'  points ratio under 0.9 on {len(low)} rows (rounding of near-zero totals if all tiny):')
print(low.to_string(index=False))
