"""Fit the v2_recal_pass_snap_trend weights: the shipped recal (STAT_RECAL_OWN_HISTORY, weeks 3-17 form) kept as is, and per
WR / TE / RB receiving stat two weights on what it leaves (actual - shipped recal), no intercept:
    c_late  x r x s2d  (weeks 8-17)      c_early x r x s2d  (weeks 3-7)
r = his latest game's pass-snap share / his earlier games' - 1 (clipped -0.8..1.5; 0 without a trend), s2d = his season-to-date
per-game stat. Fit on 2021-2025 (participation); held out by season, and 2026 (PFF) scored with the 2021-2025 fit.
Prints the table and the held-out stat MSE change against the shipped recal alone."""
import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
sys.path.insert(0, r'E:\NFLScholar')
from scripts.eval_stat_recal_forms import load, rows  # noqa: E402
from data.loaders import load_pbp  # noqa: E402
from data.pass_snaps import pass_snap_rows, pass_snap_trend, trend_ratios  # noqa: E402
from data.pff_alignment import _canonical_team_key  # noqa: E402
from data.weekly_projections import STAT_RECAL_OWN_HISTORY, STAT_RECAL_BLEND_K  # noqa: E402

YEARS = (2021, 2022, 2023, 2024, 2025, 2026)
HIST = (2021, 2022, 2023, 2024, 2025)
LATE_WEEK = 8
REC = ('targets', 'receptions', 'receiving_yards')

trend = []
for yr in YEARS:
    pbp = load_pbp(yr)
    pbp = pbp.loc[pbp['season_type'] == 'REG', ['week', 'posteam']].dropna().drop_duplicates()
    pbp['Team'] = pbp['posteam'].map(_canonical_team_key)
    for wk in range(3, 18):
        tl = pbp[pbp['week'] < wk].groupby('Team')['week'].max().to_dict()
        for (team, key), (last, _l3) in trend_ratios(pass_snap_trend(pass_snap_rows(yr, wk)), tl).items():
            trend.append((yr, wk, team, key, last))
TR = pd.DataFrame(trend, columns=['year', 'week', 'Team', 'key', 'r'])

P = load()
P['Team'] = P['team'].map(_canonical_team_key)
P = P.merge(TR, on=['year', 'week', 'Team', 'key'], how='left')
P['r'] = P['r'].fillna(0.0)
P = P[P['pos'].isin(('WR', 'TE', 'RB'))].reset_index(drop=True)


def shipped(d, stat, coef):
    """The live weeks 3-17 recal on panel rows (apply_stat_recal_own_history's linear branch, availability 1)."""
    c0, c_proj, c_s2d, c_l3, c_last, c_miss, c_blend = coef[:7]
    m = d[f'p_{stat}'].to_numpy(float)
    s2d, l3, ps = (d[f'h_s2d_{stat}'].to_numpy(float), d[f'h_l3_{stat}'].to_numpy(float), d[f'h_ps_{stat}'].to_numpy(float))
    g, pg = d['h_games'].fillna(0).to_numpy(), d['h_ps_games'].fillna(0).to_numpy()
    miss = np.isnan(ps)
    blend = np.where(pg >= 4, (g * s2d + STAT_RECAL_BLEND_K * np.nan_to_num(ps)) / (g + STAT_RECAL_BLEND_K), s2d)
    return np.maximum(c0 + c_proj * m + c_s2d * s2d + c_l3 * l3 + c_last * np.where(miss, m, ps) + c_miss * miss
                      + c_blend * blend, 0.0)


table = {}
for pos in ('WR', 'TE', 'RB'):
    for stat in REC:
        coef = STAT_RECAL_OWN_HISTORY[pos][stat]
        d = rows(P, pos, stat)
        base = shipped(d, stat, coef)
        y = d[f'y_{stat}'].to_numpy(float)
        late = (d['week'].to_numpy() >= LATE_WEEK).astype(float)
        x = d['r'].to_numpy(float) * d[f'h_s2d_{stat}'].to_numpy(float)
        X = np.column_stack([x * late, x * (1 - late)])
        z = y - base
        yr = d['year'].to_numpy()
        line = []
        for test in YEARS:
            te = yr == test
            tr = np.isin(yr, HIST) & (yr != test) if test in HIST else np.isin(yr, HIST)
            c = np.linalg.lstsq(X[tr], z[tr], rcond=None)[0]
            arm = np.maximum(base[te] + X[te] @ c, 0.0)
            eb, ea = ((base[te] - y[te]) ** 2).mean(), ((arm - y[te]) ** 2).mean()
            line.append(f'{test} {100 * (ea - eb) / eb:+.2f}')
        c = np.linalg.lstsq(X[np.isin(yr, HIST)], z[np.isin(yr, HIST)], rcond=None)[0]
        table.setdefault(pos, {})[stat] = (round(float(c[0]), 4), round(float(c[1]), 4))
        print(f'{pos} {stat:16s} late {c[0]:+.4f} early {c[1]:+.4f} | held out: ' + '  '.join(line))
print('\nSTAT_RECAL_PASS_SNAP_TREND = {')
for pos, stats in table.items():
    print(f"    '{pos}': {stats},")
print('}')
