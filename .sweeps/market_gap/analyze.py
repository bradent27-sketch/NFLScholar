"""Idea 10 (2026-12-01): where the market disagrees with the live model in 2026 and who the results sided with.
Pre-kickoff ledger rows, weeks 3-12, both sources with a full line, player played. Reads features_2026.pkl.

confirmed = sum(g x r) / sum(g^2), g = market - model, r = actual - model: the share of the disagreement the actual result
moved toward the market (1 = the market was right, 0 = we were right, 0.5 = split). 95% interval from a team-week
bootstrap. edge share = the segment's part of the market's total squared-error advantage (positive = the market better)."""
import numpy as np
import pandas as pd

D = r'E:\NFLScholar\.sweeps\market_gap'
STARTABLE_N = {'QB': 24, 'RB': 40, 'WR': 55, 'TE': 20}   # data.ledger_scorecard.STARTABLE_N
rng = np.random.default_rng(0)
f = pd.read_pickle(fr'{D}\features_2026.pkl')
f = f[f['model_pts'].notna() & f['market_pts'].notna()].copy()
f['start'] = False
for (_w, pos), g in f.groupby(['week', 'Pos']):
    n = STARTABLE_N.get(pos, 30)
    f.loc[g['model_pts'].nlargest(n).index, 'start'] = True
    f.loc[g['market_pts'].nlargest(n).index, 'start'] = True
f['gap'] = f['market_pts'] - f['model_pts']
f['res'] = f['actual_pts'] - f['model_pts']
f['dmse'] = (f['model_pts'] - f['actual_pts']) ** 2 - (f['market_pts'] - f['actual_pts']) ** 2
f['tw'] = f['week'].astype(str) + '_' + f['Team'].astype(str)
f['tag'] = np.where(f['injury_tag'].str.startswith('Questionable'), 'Questionable',
                    np.where(f['injury_tag'].eq('none'), 'none', f['injury_tag']))
f['games'] = pd.cut(f['games_before'], [-1, 1, 4, 99], labels=['0-1 games', '2-4 games', '5+ games'])
f['role'] = np.select([f['role_move'] >= 0.10, f['role_move'] <= -0.10, f['role_move'].notna()],
                      ['snaps up 10+ pts last game', 'snaps down 10+ pts last game', 'snaps steady'], 'no role history')
f['gap_bucket'] = pd.cut(f['gap'], [-99, -2, -1, 1, 2, 99],
                         labels=['market 2+ lower', 'market 1-2 lower', 'within 1', 'market 1-2 higher', 'market 2+ higher'])
f['half'] = np.where(f['week'] <= 7, 'weeks 3-7', 'weeks 8-12')
# the board had him at zero while the market had a real line: tagged Out, or his team's QB volume given to another QB
f['zeroed'] = (f['model_pts'] <= 0.5) & (f['market_pts'] >= 3)


def confirmed(s, draws=1000):
    g, r = s['gap'].to_numpy(), s['res'].to_numpy()
    if len(s) < 8 or (g ** 2).sum() == 0:
        return np.nan, np.nan, np.nan
    b = float((g * r).sum() / (g ** 2).sum())
    cl = s.groupby('tw')
    gr, gg = cl.apply(lambda x: (x['gap'] * x['res']).sum()).to_numpy(), cl.apply(lambda x: (x['gap'] ** 2).sum()).to_numpy()
    idx = rng.integers(0, len(gr), (draws, len(gr)))
    bs = gr[idx].sum(1) / np.maximum(gg[idx].sum(1), 1e-9)
    return b, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def table(s, by, total):
    rows = []
    for key, x in s.groupby(by, observed=True):
        b, lo, hi = confirmed(x)
        rows.append({by: key, 'n': len(x), 'mean |gap|': x['gap'].abs().mean(), 'mean gap (mkt-model)': x['gap'].mean(),
                     'model bias': (x['model_pts'] - x['actual_pts']).mean(), 'market bias': (x['market_pts'] - x['actual_pts']).mean(),
                     'confirmed': b, 'lo': lo, 'hi': hi, 'edge share': x['dmse'].sum() / total})
    return pd.DataFrame(rows).round(3).to_string(index=False)


out = []
SCOPES = (('START pool', f[f['start']]), ('START, both projected him', f[f['start'] & ~f['zeroed']]),
          ('every paired row', f))
for scope, s in SCOPES:
    total = s['dmse'].sum()
    b, lo, hi = confirmed(s)
    out.append(f"\n===== {scope}: n {len(s):,}; RMSE model {np.sqrt(((s['model_pts'] - s['actual_pts']) ** 2).mean()):.3f} vs market "
               f"{np.sqrt(((s['market_pts'] - s['actual_pts']) ** 2).mean()):.3f}; market MSE edge {total / len(s):+.2f} per row; "
               f"confirmed {b:.2f} [{lo:.2f}, {hi:.2f}]")
    if scope != 'START, both projected him':
        out.append(f"zeroed rows: {int(s['zeroed'].sum())}, their share of the market edge {s.loc[s['zeroed'], 'dmse'].sum() / total:.3f}")
        continue
    for by in ('Pos', 'gap_bucket', 'half', 'rookie', 'new_team', 'games', 'returning', 'role', 'qb_change', 'tag'):
        out.append(f'\n-- by {by}\n' + table(s, by, total))

# per stat, START pool without the zeroed rows
s = f[f['start'] & ~f['zeroed']]
STATS = {'targets': 'Mkt targets', 'receptions': 'Mkt receptions', 'receiving_yards': 'Mkt receiving_yards',
         'receiving_tds': 'Mkt receiving_tds', 'rushing_attempts': 'Mkt carries', 'rushing_yards': 'Mkt rushing_yards',
         'rushing_tds': 'Mkt rushing_tds', 'passing_attempts': 'Mkt attempts', 'passing_yards': 'Mkt passing_yards',
         'passing_tds': 'Mkt passing_tds', 'passing_interceptions': 'Mkt passing_interceptions'}
rows = []
for stat, mcol in STATS.items():
    a = pd.to_numeric(s.get(f'actual_{stat}'), errors='coerce')
    m, k = pd.to_numeric(s[stat], errors='coerce'), pd.to_numeric(s[mcol], errors='coerce')
    ok = m.notna() & k.notna() & a.notna()
    x = pd.DataFrame({'gap': (k - m)[ok], 'res': (a - m)[ok], 'tw': s['tw'][ok]})
    b, lo, hi = confirmed(x)
    rows.append({'stat': stat, 'n': int(ok.sum()), 'mean gap': x['gap'].mean(), 'model bias': (m - a)[ok].mean(),
                 'market bias': (k - a)[ok].mean(), 'model RMSE': np.sqrt(((m - a)[ok] ** 2).mean()),
                 'market RMSE': np.sqrt(((k - a)[ok] ** 2).mean()), 'confirmed': b, 'lo': lo, 'hi': hi})
out.append('\n===== by stat, START pool without the zeroed rows\n' +pd.DataFrame(rows).round(3).to_string(index=False))

# receiving yards: team total part vs share part (RB/WR/TE in the START pool with both numbers)
r = s[s['Pos'].isin(['RB', 'WR', 'TE'])].copy()
r['m'], r['k'] = pd.to_numeric(r['receiving_yards'], errors='coerce'), pd.to_numeric(r['Mkt receiving_yards'], errors='coerce')
r['a'] = pd.to_numeric(r['actual_receiving_yards'], errors='coerce').fillna(0.0)
r = r[r['m'].notna() & r['k'].notna()]
grp = r.groupby('tw')
r['M'], r['K'], r['A'] = grp['m'].transform('sum'), grp['k'].transform('sum'), grp['a'].transform('sum')
r = r[(r['M'] > 0) & (r['K'] > 0)]
# the team total: one row per team-week, summed over these receivers
tm = r.drop_duplicates('tw')
xt = pd.DataFrame({'gap': tm['K'] - tm['M'], 'res': tm['A'] - tm['M'], 'tw': tm['tw']})
# the split: each receiver's share of those yards (team-weeks where they caught something)
rs = r[r['A'] > 0]
xs = pd.DataFrame({'gap': rs['k'] / rs['K'] - rs['m'] / rs['M'], 'res': rs['a'] / rs['A'] - rs['m'] / rs['M'], 'tw': rs['tw']})
lines = []
for part, x, unit in (('team total', xt, 'yards'), ('split among receivers', xs, 'share')):
    b, lo, hi = confirmed(x)
    lines.append(f"{part}: n {len(x):,}, mean |gap| {x['gap'].abs().mean():.3f} {unit}, confirmed {b:.2f} [{lo:.2f}, {hi:.2f}]")
out.append(f'\n===== receiving yards, team total vs split (START RB/WR/TE, n {len(r):,})\n' + '\n'.join(lines))

# the biggest disagreements
big = s.reindex(s['gap'].abs().sort_values(ascending=False).index).head(25)
big = big.assign(closer=np.where((big['model_pts'] - big['actual_pts']).abs() < (big['market_pts'] - big['actual_pts']).abs(),
                                 'model', 'market'))
out.append('\n===== 25 largest START disagreements (both projected him)\n' +big[['week', 'Player', 'Pos', 'Team', 'model_pts', 'market_pts',
           'actual_pts', 'closer', 'rookie', 'new_team', 'games_before', 'returning', 'role_move', 'qb_change', 'tag']]
           .round(2).to_string(index=False))
z = f[f['start'] & f['zeroed']]
out.append('\n===== zeroed START rows\n' + z[['week', 'Player', 'Pos', 'Team', 'Injury Status', 'model_pts', 'market_pts',
                                              'actual_pts']].round(2).to_string(index=False))
text = '\n'.join(out)
print(text)
open(fr'{D}\report.txt', 'w', encoding='utf-8').write(text + '\n')
