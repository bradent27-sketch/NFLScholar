"""Ideas 1 and 2 (2026-11-23): the stat recal refit with pass-snap trend inputs, held out by season.

Rows: the recal's own (deep-audit panel, weeks 3-17, played, 3+ points; scripts/eval_stat_recal_forms.rows per stat).
Base: F4B (what ships) fit on the other seasons, then the shipped WR / TE route rise where PFF routes exist (2024-2026).
Arm:  F4B + trend terms, no route rise (the terms replace it). Trend = his pass-snap share in his latest game over his
      earlier games (ratio - 1, clipped), x a scale (board stat or season-to-date stat); 0 when he has fewer than 2
      earlier games for the team or missed the team's latest game. 2021-2025 from participation, 2026 from the PFF exports.
2021-2025 held out by season (fit on the other four); 2026 fit on 2021-2025. Variants are chosen on 2021-2025 only.
"""
import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
sys.path.insert(0, r'E:\NFLScholar')
from scripts.eval_stat_recal_forms import load, rows, f4_design, blended_b  # noqa: E402
from data.loaders import load_pbp  # noqa: E402
from data.pass_snaps import pass_snap_rows, pass_snap_trend  # noqa: E402
from data.pff_alignment import _canonical_team_key  # noqa: E402
from data.route_participation import weekly_route_rows, latest_game_moves  # noqa: E402
from data.weekly_projections import (WR_ROUTE_RISE_THRESHOLD, WR_ROUTE_RISE_EXPONENT, TE_ROUTE_RISE_THRESHOLD,  # noqa: E402
                                     TE_ROUTE_RISE_EXPONENT, TE_ROUTE_RISE_MAX_FACTOR, STAT_RECAL_OWN_HISTORY)

OUT = r'E:\NFLScholar\.sweeps\accuracy_ideas_2026-11-23'
YEARS = (2021, 2022, 2023, 2024, 2025, 2026)
HIST = (2021, 2022, 2023, 2024, 2025)
START_N = {'QB': 12, 'RB': 30, 'WR': 40, 'TE': 14}
REC = ('targets', 'receptions', 'receiving_yards')
RR = {'WR': (WR_ROUTE_RISE_THRESHOLD, WR_ROUTE_RISE_EXPONENT), 'TE': (TE_ROUTE_RISE_THRESHOLD, TE_ROUTE_RISE_EXPONENT)}
W = {'rushing_yards': 0.1, 'rushing_tds': 6.0, 'receptions': 1.0, 'receiving_yards': 0.1, 'receiving_tds': 6.0,
     'passing_yards': 0.04, 'passing_tds': 4.0, 'passing_interceptions': -2.0}

# --- 1. trend features and route-rise factors per (year, week, Team, key) -----------------------------------------------------
feat, rise = [], []
for yr in YEARS:
    pbp = load_pbp(yr)
    pbp = pbp.loc[pbp['season_type'] == 'REG', ['week', 'posteam']].dropna().drop_duplicates()
    pbp['Team'] = pbp['posteam'].map(_canonical_team_key)
    for wk in range(3, 18):
        team_last = pbp[pbp['week'] < wk].groupby('Team')['week'].max()
        t = pass_snap_trend(pass_snap_rows(yr, wk))
        if len(t):
            t = t[t['last_week'].to_numpy() == team_last.reindex(t['Team']).to_numpy()]
        if len(t):
            feat.append(t.assign(year=yr, week=wk))
        else:
            print(f'  {yr} week {wk}: no trend rows', flush=True)
        if yr >= 2024:
            mv = latest_game_moves(weekly_route_rows(yr, wk))
            if len(mv):
                mv = mv[mv['last_week'].to_numpy() == team_last.reindex(mv['Team']).to_numpy()]
                rise.append(mv.assign(year=yr, week=wk)[['year', 'week', 'Team', '_key', 'rp_last', 'rp_before']])
    print(f'{yr}: trend rows {sum(len(f) for f in feat if len(f) and f["year"].iloc[0] == yr)}', flush=True)
F = pd.concat(feat, ignore_index=True)
R = pd.concat(rise, ignore_index=True)

# --- 2. panel --------------------------------------------------------------------------------------------------------------
full = pd.read_parquet(r'E:\NFLScholar\.sweeps\deep_audit\panel.parquet')
full = full[full['week'].between(3, 17)]
full['start'] = False
for (y, w, pos), g in full.groupby(['year', 'week', 'pos']):
    full.loc[g['p_points'].nlargest(START_N.get(pos, 30)).index, 'start'] = True
P = load()
P = P.merge(full[['_rid', 'start']], on='_rid', how='left')
P['Team'] = P['team'].map(_canonical_team_key)
P = P.merge(F.rename(columns={'_key': 'key'}), on=['year', 'week', 'Team', 'key'], how='left')
P = P.merge(R.rename(columns={'_key': 'key'}), on=['year', 'week', 'Team', 'key'], how='left')
P = P[P['pos'].isin(('WR', 'TE', 'RB'))].reset_index(drop=True)
ratio_last = (P['ps_last'] / P['ps_before'] - 1).clip(-0.8, 1.5).fillna(0.0).to_numpy()
LATE = (P['week'] >= 8).to_numpy(float)
ratio_l3 = (P['ps_l3'] / P['ps_s2d'] - 1).clip(-0.8, 1.5).fillna(0.0).to_numpy()
print(f'\npanel rows WR/TE/RB {len(P)}; with a trend {np.mean(P["ps_last"].notna()):.2f}; by year '
      f'{P.groupby("year")["ps_last"].apply(lambda s: round(s.notna().mean(), 2)).to_dict()}')

# shipped route rise on the base line (2024+ WR / TE)
rr = np.ones(len(P))
for pos, (thr, ex) in RR.items():
    m = (P['pos'] == pos) & P['rp_before'].gt(0) & ((P['rp_last'] - P['rp_before']) >= thr)
    rr[m.to_numpy()] = np.minimum((P.loc[m, 'rp_last'] / P.loc[m, 'rp_before']) ** ex, TE_ROUTE_RISE_MAX_FACTOR)
P['_rr'] = rr
print(f'route rise rows: {int((rr > 1).sum())}')

VARIANTS = {
    'last_x_board': lambda s: [ratio_last * P[f'p_{s}'].to_numpy(float)],
    'last_x_s2d': lambda s: [ratio_last * P[f'h_s2d_{s}'].fillna(P[f'p_{s}']).to_numpy(float)],
    'last+l3_x_board': lambda s: [ratio_last * P[f'p_{s}'].to_numpy(float), ratio_l3 * P[f'p_{s}'].to_numpy(float)],
    'last_split_x_board': lambda s: [np.maximum(ratio_last, 0) * P[f'p_{s}'].to_numpy(float),
                                     np.minimum(ratio_last, 0) * P[f'p_{s}'].to_numpy(float)],
    'last_x_s2d_late': lambda s: [ratio_last * P[f'h_s2d_{s}'].fillna(P[f'p_{s}']).to_numpy(float) * LATE],
    'last_x_s2d_band': lambda s: [ratio_last * P[f'h_s2d_{s}'].fillna(P[f'p_{s}']).to_numpy(float) * LATE,
                                  ratio_last * P[f'h_s2d_{s}'].fillna(P[f'p_{s}']).to_numpy(float) * (1 - LATE)],
}
import os as _os
if _os.environ.get('VARIANTS'):
    VARIANTS = {k: v for k, v in VARIANTS.items() if k in _os.environ['VARIANTS'].split(',')}


def held_out(pos, stat, extra):
    """{row index: (base, arm)} held-out predictions for one position / stat; extra = list of full-length columns or []."""
    d = rows(P, pos, stat)
    idx = d['_row'].to_numpy()
    Xb = np.column_stack([f4_design(d, stat), blended_b(d, stat, 6.0)])
    Xa = np.column_stack([Xb] + [e[idx] for e in extra]) if extra else Xb
    y = d[f'y_{stat}'].to_numpy(float)
    yr = d['year'].to_numpy()
    base, arm = np.full(len(d), np.nan), np.full(len(d), np.nan)
    for test in YEARS:
        te = yr == test
        tr = np.isin(yr, HIST) & (yr != test) if test in HIST else np.isin(yr, HIST)
        if te.sum() == 0:
            continue
        base[te] = Xb[te] @ np.linalg.lstsq(Xb[tr], y[tr], rcond=None)[0]
        arm[te] = Xa[te] @ np.linalg.lstsq(Xa[tr], y[tr], rcond=None)[0]
    return idx, base, arm


def score(variant, td_scale):
    """Per row: base and arm stat lines and points; returns the frame."""
    D = P[['year', 'week', 'pos', 'player', 'start', 'y_points', '_rr', 'p_targets'] + [f'p_{s}' for s in W]
          + [f'y_{s}' for s in REC]].copy()
    D['moved'] = ratio_last != 0
    for s in W:
        D[f'b_{s}'] = D[f'p_{s}'].astype(float)
        D[f'a_{s}'] = D[f'p_{s}'].astype(float)
    for pos in ('WR', 'TE', 'RB'):
        for stat in STAT_RECAL_OWN_HISTORY[pos]:
            if stat not in W and stat not in REC:
                continue
            extra = VARIANTS[variant](stat) if stat in REC else []
            idx, b, a = held_out(pos, stat, extra)
            for pre, v in (('b_', b), ('a_', a)):
                if f'{pre}{stat}' not in D.columns:
                    D[f'{pre}{stat}'] = D[f'p_{stat}'].astype(float)
                D.loc[idx, f'{pre}{stat}'] = v
    yards_ratio = (D['a_receiving_yards'] / D['b_receiving_yards']).replace([np.inf, -np.inf], np.nan).fillna(1.0).clip(0.5, 2.0)
    if td_scale:
        D['a_receiving_tds'] = D['p_receiving_tds'] * yards_ratio
    for s in ('targets', 'receptions', 'receiving_yards', 'receiving_tds'):     # the shipped route rise, base side only
        D[f'b_{s}'] = D[f'b_{s}'] * D['_rr']
    D['b_pts'] = sum(w * D[f'b_{s}'].fillna(0) for s, w in W.items())
    D['a_pts'] = sum(w * D[f'a_{s}'].fillna(0) for s, w in W.items())
    return D


def report(D, label):
    out = []
    for yr in YEARS:
        for pos in ('WR', 'TE', 'RB', 'ALL'):
            for scope in ('every', 'START'):
                s = D[(D['year'] == yr) & ((D['pos'] == pos) if pos != 'ALL' else True)]
                if scope == 'START':
                    s = s[s['start'].fillna(False).astype(bool)]
                if len(s) < 30:
                    continue
                eb = ((s['b_pts'] - s['y_points']) ** 2).mean()
                ea = ((s['a_pts'] - s['y_points']) ** 2).mean()
                out.append((yr, pos, scope, len(s), int(s['moved'].sum()), eb, ea, 100 * (ea - eb) / eb))
    t = pd.DataFrame(out, columns=['year', 'pos', 'scope', 'n', 'moved', 'mse_base', 'mse_arm', 'pct'])
    t['label'] = label
    return t


tabs = []
for variant in VARIANTS:
    for td in (False, True):
        lab = f'{variant}{" +td" if td else ""}'
        D = score(variant, td)
        t = report(D, lab)
        tabs.append(t)
        h = t[t['year'].isin(HIST)]
        piv = h.groupby(['pos', 'scope']).apply(lambda g: pd.Series({
            'pct_pooled': 100 * ((g['mse_arm'] * g['n']).sum() - (g['mse_base'] * g['n']).sum()) / (g['mse_base'] * g['n']).sum(),
            'better': int((g['pct'] < 0).sum()), 'seasons': len(g)}))
        t26 = t[t['year'] == 2026].set_index(['pos', 'scope'])['pct']
        piv['pct_2026'] = t26.reindex(piv.index)
        print(f'\n== {lab}  (points MSE %, arm vs base; 2021-2025 pooled, seasons better, 2026)\n{piv.round(3).to_string()}', flush=True)
T = pd.concat(tabs, ignore_index=True)
T.to_csv(f'{OUT}/route_recal_points{_os.environ.get("TAG", "")}.csv', index=False)

# stat-level detail for the best variant on 2021-2025 ALL / every
best = (T[T['year'].isin(HIST) & (T['pos'] == 'ALL') & (T['scope'] == 'every')]
        .groupby('label').apply(lambda g: ((g['mse_arm'] - g['mse_base']) * g['n']).sum() / (g['mse_base'] * g['n']).sum())
        .idxmin())
print(f'\nbest on 2021-2025 ALL every-row points: {best}')
D = score(best.replace(' +td', ''), best.endswith('+td'))
for pos in ('WR', 'TE', 'RB'):
    for s in REC:
        line = []
        for yr in YEARS:
            g = D[(D['pos'] == pos) & (D['year'] == yr) & D[f'y_{s}'].notna()]
            eb = ((g[f'b_{s}'] - g[f'y_{s}']) ** 2).mean()
            ea = ((g[f'a_{s}'] - g[f'y_{s}']) ** 2).mean()
            line.append(f'{yr} {100 * (ea - eb) / eb:+.2f}')
        print(f'  {pos} {s:16s} ' + '  '.join(line))
D.to_pickle(f'{OUT}/route_recal_best{_os.environ.get("TAG", "")}.pkl')
