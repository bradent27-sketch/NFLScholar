"""Audit fixes 1-2: keyed comparison of the historical boards fix12_identity.py built (board_identity.py compares by row
position, and the fix reorders rows). Run from the repo root (E:\\NFLScholar)."""
import os
import pickle

import pandas as pd

KEY = ['Player', 'Pos', 'Team']
BASE = '.sweeps/identity'
for name in sorted(os.listdir(f'{BASE}/fix12_new')):
    a = pickle.load(open(f'{BASE}/fix12_old/{name}', 'rb'))['board']
    b = pickle.load(open(f'{BASE}/fix12_new/{name}', 'rb'))['board']
    x, z = a.set_index(KEY), b.set_index(KEY)
    only_old, only_new = x.index.difference(z.index), z.index.difference(x.index)
    common = x.index.intersection(z.index)
    d = pd.to_numeric(z.loc[common, 'Model Proj Pts'], errors='coerce') - pd.to_numeric(x.loc[common, 'Model Proj Pts'], errors='coerce')
    moved = d[d.abs() > 0.05]
    print(f'== {name}: rows {len(a)} -> {len(b)}; only old {len(only_old)}, only new {len(only_new)}; '
          f'moved > 0.05: {len(moved)}, > 0.5: {int((d.abs() > 0.5).sum())}; sum |delta| {d.abs().sum():.1f}')
    for k in only_old:
        print('   only old:', k, round(float(x.loc[[k], 'Model Proj Pts'].iloc[0]), 2))
    for k in only_new:
        print('   only new:', k, round(float(z.loc[[k], 'Model Proj Pts'].iloc[0]), 2))
    top = pd.DataFrame({'old': x.loc[moved.index, 'Model Proj Pts'], 'new': z.loc[moved.index, 'Model Proj Pts'], 'delta': moved})
    if len(top):
        print(top.reindex(top['delta'].abs().sort_values(ascending=False).index).head(12).round(2).to_string())
