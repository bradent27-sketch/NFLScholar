"""Audit fixes 1-2: the historical rows the fix moves (> 0.05), old and new projection against what the player scored
(nflverse fantasy_points_ppr; no box-score row = 0). Small sample, a direction check only. Run from the repo root."""
import os
import pickle

import numpy as np
import pandas as pd

from data.utils import clean_name_exact
from data.weekly_projections import load_and_merge_data

KEY = ['Player', 'Pos', 'Team']
BASE = '.sweeps/identity'
SCEN = {'02_h2022w5.pkl': (2022, 5), '04_h2023w9.pkl': (2023, 9), '06_h2024w12.pkl': (2024, 12), '09_h2025w15.pkl': (2025, 15)}
rows = []
for name, (year, week) in SCEN.items():
    x = pickle.load(open(f'{BASE}/fix12_old/{name}', 'rb'))['board'].set_index(KEY)
    z = pickle.load(open(f'{BASE}/fix12_new/{name}', 'rb'))['board'].set_index(KEY)
    common = x.index.intersection(z.index)
    o = pd.to_numeric(x.loc[common, 'Model Proj Pts'], errors='coerce')
    n = pd.to_numeric(z.loc[common, 'Model Proj Pts'], errors='coerce')
    moved = (n - o).abs() > 0.05
    ps, _team_col, name_col, _ = load_and_merge_data(year, 'Full PPR')
    ps = ps[pd.to_numeric(ps['week'], errors='coerce').eq(week)]
    actual = dict(zip(clean_name_exact(ps[name_col]), pd.to_numeric(ps['fantasy_points_ppr'], errors='coerce')))
    for (player, pos, team) in common[moved]:
        rows.append({'week': f'{year} wk{week}', 'player': player, 'team': team, 'old': o[(player, pos, team)],
                     'new': n[(player, pos, team)], 'actual': actual.get(clean_name_exact(pd.Series([player])).iloc[0], 0.0)})
t = pd.DataFrame(rows)
t['old err'] = (t['old'] - t['actual']).abs()
t['new err'] = (t['new'] - t['actual']).abs()
print(t.sort_values('new err', key=lambda s: -(t['old'] - t['new']).abs()).round(2).to_string(index=False))
print(f"\n{len(t)} moved rows: mean abs error old {t['old err'].mean():.3f}, new {t['new err'].mean():.3f}; "
      f"RMSE old {np.sqrt(((t['old'] - t['actual']) ** 2).mean()):.3f}, new {np.sqrt(((t['new'] - t['actual']) ** 2).mean()):.3f}; "
      f"new closer on {int((t['new err'] < t['old err']).sum())}, old closer on {int((t['new err'] > t['old err']).sum())}")
