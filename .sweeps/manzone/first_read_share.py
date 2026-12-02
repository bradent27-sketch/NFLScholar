"""Idea 9 first read, the volume channel: does a WR/TE's share of his team's targets on man plays vs zone plays, weighted
by the opponent's man rate to date, predict his targets in a game (given the team's targets) better than his overall
share? Held out by season, same gate as first_read.py (first_read_bar.md)."""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(r'E:\NFLScholar\.sweeps\manzone')
t = pd.read_parquet(D / 'targets.parquet')
t['m'], t['z'] = (t['cov'] == 'M').astype(float), (t['cov'] == 'Z').astype(float)
EVAL = range(2019, 2026)
keys = ['season', 'week', 'game_id', 'posteam', 'defteam']
team = t.groupby(keys, as_index=False).agg(T=('m', 'size'), Tm=('m', 'sum'), Tz=('z', 'sum'))
g = (t.groupby(keys + ['receiver_player_id', 'pos'], as_index=False).agg(n=('m', 'size'), nm=('m', 'sum'), nz=('z', 'sum'))
      .merge(team, on=keys))
g = g[g['pos'].isin(['WR', 'TE'])].sort_values(['season', 'receiver_player_id', 'week']).reset_index(drop=True)
cols = ['n', 'nm', 'nz', 'T', 'Tm', 'Tz']
g = g.join((g.groupby(['season', 'receiver_player_id'])[cols].cumsum() - g[cols]).add_suffix('_b'))
pp = g.groupby(['season', 'receiver_player_id'])[cols].sum().add_suffix('_p').reset_index().assign(season=lambda x: x['season'] + 1)
dg = t.groupby(['season', 'week', 'defteam'], as_index=False).agg(dm=('m', 'sum'), dl=('cov', 'count')).sort_values(
    ['season', 'defteam', 'week'])
dg = dg.join((dg.groupby(['season', 'defteam'])[['dm', 'dl']].cumsum() - dg[['dm', 'dl']]).add_suffix('_b'))
pd_ = dg.groupby(['season', 'defteam'])[['dm', 'dl']].sum().add_suffix('_p').reset_index().assign(season=lambda x: x['season'] + 1)
lg = t.groupby('season').agg(lm=('m', 'sum'), ll=('cov', 'count'))
share = g.groupby(['season', 'pos']).apply(lambda x: x['n'].sum() / x['T'].sum(), include_groups=False).rename('pos_share')
share = share.reset_index().assign(season=lambda x: x['season'] + 1)
g = (g.merge(pp, on=['season', 'receiver_player_id'], how='left')
      .merge(dg[['season', 'week', 'defteam', 'dm', 'dl', 'dm_b', 'dl_b']], on=['season', 'week', 'defteam'], how='left')
      .merge(pd_, on=['season', 'defteam'], how='left').merge(share, on=['season', 'pos'], how='left'))
g = g[g['season'].isin(EVAL) & g['week'].between(3, 17)].fillna(0.0).reset_index(drop=True)
g['lg_m'] = g['season'].map((lg['lm'] / lg['ll']).shift(1))
g['m_game'] = g['dm'] / g['dl'].replace(0, np.nan)


def arms(df, k, p, kd, s, k0=30.0):
    h = lambda c: df[f'{c}_b'] + p * df[f'{c}_p']  # noqa: E731
    sa = (h('n') + k0 * df['pos_share']) / (h('T') + k0)
    sm = (h('nm') + k * sa) / (h('Tm') + k)
    sz = (h('nz') + k * sa) / (h('Tz') + k)
    m_opp = (df['dm_b'] + p * df['dm_p'] + kd * df['lg_m']) / (df['dl_b'] + p * df['dl_p'] + kd)
    ref = df['lg_m'] * sm + (1 - df['lg_m']) * sz
    base = df['T'] * sa
    mg = df['m_game'].fillna(df['lg_m'])
    return (base.to_numpy(), (base * ((m_opp * sm + (1 - m_opp) * sz) / ref) ** s).to_numpy(),
            (base * ((mg * sm + (1 - mg) * sz) / ref) ** s).to_numpy())


GRID = list(itertools.product([5, 10, 25, 50, 100, 200, 500], [0.0, 0.5, 1.0], [50, 150, 400], [0.5, 1.0, 2.0, 3.0]))
lines = []
for pos in ('TE', 'WR'):
    gp = g[g['pos'] == pos].reset_index(drop=True)
    yv, season = gp['n'].to_numpy(dtype=float), gp['season'].to_numpy()
    sq = {c: tuple((a - yv) ** 2 for a in arms(gp, *c)) for c in GRID}
    rows, pm, pb = [], 0.0, 0.0
    for hold in EVAL:
        tr, te = season != hold, season == hold
        best = min(GRID, key=lambda c: sq[c][1][tr].mean())
        best_o = min(GRID, key=lambda c: sq[c][2][tr].mean())
        eb = sq[best][0][te].mean()
        pm, pb = pm + sq[best][1][te].sum(), pb + sq[best][0][te].sum()
        rows.append({'season': hold, 'n': int(te.sum()), 'k': best[0], 'p': best[1], 'kd': best[2], 's': best[3],
                     'match_mse_%': 100 * (sq[best][1][te].mean() / eb - 1),
                     'oracle_mse_%': 100 * (sq[best_o][2][te].mean() / sq[best_o][0][te].mean() - 1)})
    r = pd.DataFrame(rows)
    lines += [f'\n{pos}: {len(gp):,} player-games, targets given the team targets', r.round(3).to_string(index=False),
              f"held-out pooled: matchup {100 * (pm / pb - 1):+.3f}% targets MSE; better in "
              f"{int((r['match_mse_%'] < 0).sum())} of 7; oracle mean {r['oracle_mse_%'].mean():+.3f}%"]
text = '\n'.join(lines)
print(text)
(D / 'first_read_share.log').write_text(text + '\n', encoding='utf-8')
