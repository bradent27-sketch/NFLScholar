"""Summarise lead_time_check.parquet: how often a wet call (>= 1 mm over the game window) made 1-5 days ahead holds on
game day. Run from the repo root."""
from pathlib import Path

import pandas as pd

d = pd.read_parquet(Path(__file__).with_name('lead_time_check.parquet'))
wet = {c: d[c] >= 1.0 for c in ('d0', 'd1', 'd2', 'd3', 'd5')}
print(f'{len(d)} outdoor games 2024-2025; wet calls by lead:', {c: int(v.sum()) for c, v in wet.items()})
for c in ('d1', 'd2', 'd3', 'd5'):
    both = int((wet[c] & wet['d0']).sum())
    print(f'  {c}: {int(wet[c].sum())} wet calls, {both} still wet on game day; '
          f'{both} of {int(wet["d0"].sum())} game-day wet games seen; mm correlation with game day {d[c].corr(d["d0"]):.2f}')
