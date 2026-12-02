"""Idea 9 first read (gate: first_read_bar.md). Does a WR/TE's man-vs-zone yards-per-target split, weighted by the
opponent's man rate to date, predict his yards on a game's targets better than his overall rate? Held out by season."""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(r'E:\NFLScholar\.sweeps\manzone')
t = pd.read_parquet(D / 'targets.parquet')
t['m'], t['z'] = (t['cov'] == 'M').astype(float), (t['cov'] == 'Z').astype(float)
t['ym'], t['yz'] = t['yds'] * t['m'], t['yds'] * t['z']
EVAL = range(2019, 2026)

# per player-game: targets and yards, split by the coverage the defense played on each target
g = (t.groupby(['season', 'week', 'game_id', 'defteam', 'receiver_player_id', 'pos'], as_index=False)
      .agg(n=('yds', 'size'), y=('yds', 'sum'), nm=('m', 'sum'), ym=('ym', 'sum'), nz=('z', 'sum'), yz=('yz', 'sum')))
g = g[g['pos'].isin(['WR', 'TE'])].sort_values(['season', 'receiver_player_id', 'week'])
# defense coverage per game (all targets against it) and the actual man share it played (the oracle)
dg = t.groupby(['season', 'week', 'defteam'], as_index=False).agg(dm=('m', 'sum'), dl=('cov', 'count'))


def before(frame, key, cols):
    """Season-to-date sums before each week, by key (a player or a defense plays once a week)."""
    c = frame.groupby(['season', key])[cols].cumsum() - frame[cols]
    return c.add_suffix('_b')


g = g.join(before(g, 'receiver_player_id', ['n', 'y', 'nm', 'ym', 'nz', 'yz']))
dg = dg.sort_values(['season', 'defteam', 'week'])
dg = dg.join(before(dg, 'defteam', ['dm', 'dl']))
prior_p = g.groupby(['season', 'receiver_player_id'])[['n', 'y', 'nm', 'ym', 'nz', 'yz']].sum().add_suffix('_p').reset_index()
prior_p['season'] += 1
prior_d = dg.groupby(['season', 'defteam'])[['dm', 'dl']].sum().add_suffix('_p').reset_index()
prior_d['season'] += 1
lg = t.groupby('season').agg(lm=('m', 'sum'), ll=('cov', 'count'))
pos_ypt = g.groupby(['season', 'pos']).apply(lambda x: x['y'].sum() / x['n'].sum(), include_groups=False).rename('pos_ypt')
pos_ypt = pos_ypt.reset_index().assign(season=lambda x: x['season'] + 1)

g = g.merge(prior_p, on=['season', 'receiver_player_id'], how='left').merge(
    dg[['season', 'week', 'defteam', 'dm', 'dl', 'dm_b', 'dl_b']], on=['season', 'week', 'defteam'], how='left').merge(
    prior_d, on=['season', 'defteam'], how='left').merge(pos_ypt, on=['season', 'pos'], how='left')
g = g[g['season'].isin(EVAL) & g['week'].between(3, 17)].fillna(0.0).reset_index(drop=True)
g['lg_m'] = g['season'].map((lg['lm'] / lg['ll']).shift(1))     # prior season's league man rate (no look-ahead)
g['m_game'] = g['dm'] / g['dl'].replace(0, np.nan)


def arms(df, k, p, kd, s, k0=30.0):
    """(base, matchup, oracle) predicted yards on the game's targets."""
    n = df['n_b'] + p * df['n_p']
    y = df['y_b'] + p * df['y_p']
    ypt = (y + k0 * df['pos_ypt']) / (n + k0)
    ypm = (df['ym_b'] + p * df['ym_p'] + k * ypt) / (df['nm_b'] + p * df['nm_p'] + k)
    ypz = (df['yz_b'] + p * df['yz_p'] + k * ypt) / (df['nz_b'] + p * df['nz_p'] + k)
    m_opp = (df['dm_b'] + p * df['dm_p'] + kd * df['lg_m']) / (df['dl_b'] + p * df['dl_p'] + kd)
    ref = df['lg_m'] * ypm + (1 - df['lg_m']) * ypz
    base = df['n'] * ypt
    match = base * ((m_opp * ypm + (1 - m_opp) * ypz) / ref) ** s
    mg = df['m_game'].fillna(df['lg_m'])
    oracle = base * ((mg * ypm + (1 - mg) * ypz) / ref) ** s
    return base.to_numpy(), match.to_numpy(), oracle.to_numpy()


GRID = list(itertools.product([10, 25, 50, 100, 200], [0.0, 0.5, 1.0], [50, 150, 400], [0.5, 1.0, 2.0, 3.0]))
lines = []
for pos in ('TE', 'WR'):
    gp = g[g['pos'] == pos].reset_index(drop=True)
    yv, season = gp['y'].to_numpy(), gp['season'].to_numpy()
    sq = {}
    for combo in GRID:
        b, m, o = arms(gp, *combo)
        sq[combo] = ((b - yv) ** 2, (m - yv) ** 2, (o - yv) ** 2)
    lines.append(f'\n{pos}: {len(gp):,} player-games (weeks 3-17, 2019-2025)')
    rows = []
    for hold in EVAL:
        tr, te = season != hold, season == hold
        best = min(GRID, key=lambda c: sq[c][1][tr].mean())
        eb, em, eo = (sq[best][i][te].mean() for i in range(3))
        best_o = min(GRID, key=lambda c: sq[c][2][tr].mean())
        rows.append({'season': hold, 'n': int(te.sum()), 'k': best[0], 'p': best[1], 'kd': best[2], 's': best[3],
                     'match_mse_%': 100 * (em / eb - 1), 'oracle_mse_%': 100 * (sq[best_o][2][te].mean() / eb - 1)})
    r = pd.DataFrame(rows)
    lines.append(r.round(3).to_string(index=False))
    chosen = {h: min(GRID, key=lambda c: sq[c][1][season != h].mean()) for h in EVAL}
    pooled_m = sum(sq[chosen[h]][1][season == h].sum() for h in EVAL)
    pooled_b = sum(sq[chosen[h]][0][season == h].sum() for h in EVAL)    # the same settings' base (p moves it too)
    lines.append(f"held-out pooled: matchup {100 * (pooled_m / pooled_b - 1):+.3f}% yards MSE; "
                 f"better in {int((r['match_mse_%'] < 0).sum())} of 7 seasons; oracle mean {r['oracle_mse_%'].mean():+.3f}%")
text = '\n'.join(lines)
print(text)
(D / 'first_read.log').write_text(text + '\n', encoding='utf-8')
