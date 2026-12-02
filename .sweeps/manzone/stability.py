"""Idea 9 diagnostic: is a receiver's man-minus-zone split a trait (season-to-season correlation), and how much do
defenses' man rates differ? Players with 40+ targets against each coverage in both seasons."""
from pathlib import Path
import numpy as np
import pandas as pd

t = pd.read_parquet(Path(r'E:\NFLScholar\.sweeps\manzone\targets.parquet'))
t = t[t['cov'].notna() & t['pos'].isin(['WR', 'TE'])]
team_t = t.groupby(['season', 'week', 'game_id', 'posteam']).size().rename('T')
s = t.groupby(['season', 'receiver_player_id', 'pos', 'cov']).agg(n=('yds', 'size'), y=('yds', 'sum')).unstack('cov')
s.columns = [f'{a}_{b}' for a, b in s.columns]
s = s.dropna()
s = s[(s['n_M'] >= 40) & (s['n_Z'] >= 40)].copy()
s['ypt_diff'] = s['y_M'] / s['n_M'] - s['y_Z'] / s['n_Z']
s['man_tgt_frac'] = s['n_M'] / (s['n_M'] + s['n_Z'])
s = s.reset_index()
nxt = s.assign(season=s['season'] - 1)
j = s.merge(nxt, on=['season', 'receiver_player_id', 'pos'], suffixes=('', '_next'))
for pos in ('WR', 'TE'):
    q = j[j['pos'] == pos]
    print(f"{pos}: {len(q)} player season-pairs; man-minus-zone yards per target, year-to-year r = "
          f"{np.corrcoef(q['ypt_diff'], q['ypt_diff_next'])[0, 1]:+.3f}; share of his targets on man plays r = "
          f"{np.corrcoef(q['man_tgt_frac'], q['man_tgt_frac_next'])[0, 1]:+.3f}")
d = t.assign(m=(t['cov'] == 'M')).groupby(['season', 'defteam'])['m'].mean()
print('defense man rate by season: league mean', round(float(d.mean()), 3), 'sd across defenses', round(float(d.std()), 3),
      'range', round(float(d.min()), 3), '-', round(float(d.max()), 3))
dd = d.reset_index(); dn = dd.assign(season=dd['season'] - 1)
k = dd.merge(dn, on=['season', 'defteam'], suffixes=('', '_next'))
print('defense man rate year-to-year r =', round(float(np.corrcoef(k['m'], k['m_next'])[0, 1]), 3))
