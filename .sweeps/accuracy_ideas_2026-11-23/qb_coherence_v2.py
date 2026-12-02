"""Idea 4 re-measure (2026-11-24) on today's boards: the DEFAULT_FEATURES (88) + replay 'base' arm of the debut-starter
harness run, which includes the game-script recal the first read (qb_coherence.py, deep-audit panel) predates.

(a) QB toward his receivers: QB passing yards -> (1-w) x QB + w x k x (availability-weighted sum of RB/WR/TE receiving
    yards); k and w fit on the other seasons, scored on the held-out one.
(b) Receivers toward the QB: each receiver's yards x ((1-w) x sum + w x QB / k) / sum, held out the same way.
Both report the stat MSE change and the fantasy-points RMSE change on the moved rows (Full PPR: 0.04 per passing yard,
0.1 per receiving yard), for every played row and for the START cut (top-12 QB / top-60 receivers by projection per week).
"""
import logging
import sys

sys.path.insert(0, r'E:\NFLScholar')
logging.disable(logging.WARNING)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.silent_games import played_players  # noqa: E402
from data.transforms import load_and_merge_data  # noqa: E402

BOARDS = [r'E:\NFLScholar\.sweeps\harness_boards\debut_starter_2022-2025_wk3-17.parquet',
          r'E:\NFLScholar\.sweeps\harness_boards\debut_starter_2026_wk3-10.parquet']
W_GRID = np.linspace(0, 1, 21)

b = pd.concat([pd.read_parquet(p) for p in BOARDS])
b = b[b['variant'] == 'base'].copy()
for c in ['passing_attempts', 'passing_yards', 'receiving_yards', 'Availability', 'Model Proj Pts']:
    b[c] = pd.to_numeric(b[c], errors='coerce')

# actual yards / points and who played, per season
act = []
for year in sorted(b['year'].unique()):
    stats, _t, name_col, _ = load_and_merge_data(int(year), 'Full PPR')
    need = {'passing_yards', 'receiving_yards', 'fantasy_points_ppr', 'week'}
    if not need <= set(stats.columns):
        raise SystemExit(f'{year}: stats missing {need - set(stats.columns)}')
    s = stats.assign(_w=pd.to_numeric(stats['week'], errors='coerce'))
    g = s.groupby([name_col, '_w'])[['passing_yards', 'receiving_yards', 'fantasy_points_ppr']].sum().reset_index()
    g.columns = ['Player', 'week', 'y_pass', 'y_rec', 'y_pts']
    g['year'] = year
    for week in sorted(b.loc[b['year'] == year, 'week'].unique()):
        played = played_players(int(year), int(week), stats, name_col)
        act.append(pd.DataFrame({'Player': sorted(played), 'week': float(week), 'year': year, 'played': True}))
    act.append(g)
played = pd.concat([a for a in act if 'played' in a.columns])
yards = pd.concat([a for a in act if 'y_pass' in a.columns])
b['week'] = b['week'].astype(float)
b = b.merge(played, on=['year', 'week', 'Player'], how='left').merge(yards, on=['year', 'week', 'Player'], how='left')
b['played'] = b['played'].eq(True)
for c in ['y_pass', 'y_rec', 'y_pts']:
    b[c] = b[c].fillna(0.0)

keys = ['year', 'week', 'Team']
qb = b[b['Pos'].eq('QB') & b['played']].sort_values('passing_attempts').groupby(keys).tail(1)
qb = qb[qb['passing_attempts'] > 20].copy()
rec = b[b['Pos'].isin(['RB', 'WR', 'TE'])].copy()
rec['w_rec'] = rec['receiving_yards'] * rec['Availability'].fillna(1.0)
rsum = rec.groupby(keys)['w_rec'].sum().rename('rec_sum').reset_index()
D = qb.merge(rsum, on=keys)
print(f'QB team-weeks: {len(D):,} ({D.groupby("year").size().to_dict()})')

# START cuts by weekly projection rank
D['qb_rank'] = D.groupby(['year', 'week'])['Model Proj Pts'].rank(ascending=False)
rec['rank'] = rec.groupby(['year', 'week'])['Model Proj Pts'].rank(ascending=False)
# (b) uses the board's own QB1 (most projected attempts, no look at who played), as a live build would
qb_board = b[b['Pos'].eq('QB')].sort_values('passing_attempts').groupby(keys).tail(1)[keys + ['passing_yards']]
rec = rec.merge(qb_board.rename(columns={'passing_yards': 'qb_py'}), on=keys).merge(rsum, on=keys)


def mse(a, y):
    return float(((a - y) ** 2).mean())


def rmse(a, y):
    return float(np.sqrt(((a - y) ** 2).mean()))


rows_a, rows_b = [], []
for yr in sorted(D['year'].unique()):
    tr, te = D[D['year'] != yr], D[D['year'] == yr].copy()
    k = tr['passing_yards'].mean() / tr['rec_sum'].mean()
    # (a) QB toward the receivers' sum
    wa = min(W_GRID, key=lambda w: mse((1 - w) * tr['passing_yards'] + w * k * tr['rec_sum'], tr['y_pass']))
    te['py_new'] = (1 - wa) * te['passing_yards'] + wa * k * te['rec_sum']
    te['pts_new'] = te['Model Proj Pts'] + 0.04 * (te['py_new'] - te['passing_yards'])
    st = te[te['qb_rank'] <= 12]
    rows_a.append({'year': int(yr), 'w': round(float(wa), 2), 'k': round(float(k), 3), 'n': len(te),
                   'py_mse_%': 100 * (mse(te['py_new'], te['y_pass']) / mse(te['passing_yards'], te['y_pass']) - 1),
                   'qb_pts_dRMSE': rmse(te['pts_new'], te['y_pts']) - rmse(te['Model Proj Pts'], te['y_pts']),
                   'start12_dRMSE': rmse(st['pts_new'], st['y_pts']) - rmse(st['Model Proj Pts'], st['y_pts']),
                   'mean_move_yds': float((te['py_new'] - te['passing_yards']).abs().mean())})
    # (b) receivers toward the QB
    rtr, rte = rec[(rec['year'] != yr) & rec['played']], rec[(rec['year'] == yr) & rec['played']].copy()

    def scaled(r, w):
        tgt = (1 - w) * r['rec_sum'] + w * r['qb_py'] / k
        return r['receiving_yards'] * np.where(r['rec_sum'] > 0, tgt / r['rec_sum'], 1.0)
    wb = min(W_GRID, key=lambda w: mse(scaled(rtr, w), rtr['y_rec']))
    rte['ry_new'] = scaled(rte, wb)
    rte['pts_new'] = rte['Model Proj Pts'] + 0.1 * (rte['ry_new'] - rte['receiving_yards'])
    st = rte[rte['rank'] <= 60]
    rows_b.append({'year': int(yr), 'w': round(float(wb), 2), 'n': len(rte),
                   'ry_mse_%': 100 * (mse(rte['ry_new'], rte['y_rec']) / mse(rte['receiving_yards'], rte['y_rec']) - 1),
                   'rec_pts_dRMSE': rmse(rte['pts_new'], rte['y_pts']) - rmse(rte['Model Proj Pts'], rte['y_pts']),
                   'start60_dRMSE': rmse(st['pts_new'], st['y_pts']) - rmse(st['Model Proj Pts'], st['y_pts'])})

pd.set_option('display.width', 200)
print('\n(a) QB passing yards toward the receivers (held out by season)')
print(pd.DataFrame(rows_a).round(4).to_string(index=False))
print('\n(b) receivers toward the QB (held out by season)')
print(pd.DataFrame(rows_b).round(4).to_string(index=False))

# --- up / down split (2026-11-24, user: "does this pull the receivers up and down towards the QB or just one way?") -----
# Pooled fit on 2022-2025 (the weights a flag would use), 2026 held out; rows split by which way their team-week moved.
fit = rec[(rec['year'] <= 2025) & rec['played']]
K = D.loc[D['year'] <= 2025, 'passing_yards'].mean() / D.loc[D['year'] <= 2025, 'rec_sum'].mean()


def scaled_k(r, w):
    tgt = (1 - w) * r['rec_sum'] + w * r['qb_py'] / K
    return r['receiving_yards'] * np.where(r['rec_sum'] > 0, tgt / r['rec_sum'], 1.0)


W = min(W_GRID, key=lambda w: mse(scaled_k(fit, w), fit['y_rec']))
print(f'\npooled 2022-2025 fit: w = {W:.2f}, k = {K:.3f}')
p = rec[rec['played']].copy()
p['ry_new'] = scaled_k(p, W)
p['pts_new'] = p['Model Proj Pts'] + 0.1 * (p['ry_new'] - p['receiving_yards'])
p['dir'] = np.where(p['ry_new'] > p['receiving_yards'] + 0.05, 'up', np.where(p['ry_new'] < p['receiving_yards'] - 0.05, 'down', 'flat'))
p['set'] = np.where(p['year'] <= 2025, '2022-2025 (fit)', '2026 (held out)')
tw = p.drop_duplicates(keys).assign(team_move=lambda x: (1 - W) * x['rec_sum'] + W * x['qb_py'] / K - x['rec_sum'])
print('team-week receiving total move (yards):', tw['team_move'].describe(percentiles=[.1, .5, .9]).round(1).to_dict())
out = p.groupby(['set', 'dir']).apply(lambda g: pd.Series({
    'n': len(g), 'proj_yds': g['receiving_yards'].mean(), 'new_yds': g['ry_new'].mean(), 'actual_yds': g['y_rec'].mean(),
    'yds_mse_%': 100 * (mse(g['ry_new'], g['y_rec']) / mse(g['receiving_yards'], g['y_rec']) - 1),
    'pts_dRMSE': rmse(g['pts_new'], g['y_pts']) - rmse(g['Model Proj Pts'], g['y_pts'])}), include_groups=False)
print(out.round(3).to_string())
