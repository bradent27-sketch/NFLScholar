"""Fit and out-of-sample check for v2_rain_adjustment (docs/rain_adjustment_2026-12-05.md). Read-only, 2026-12-05.

Board: the 2026-12-01 harness run's 'variant:noqwr' arm (the model as shipped 12-02): 2022-2025 weeks 3-17 for the fit,
2026 weeks 3-10 as a holdout. Rain: the archived Open-Meteo forecast over the game window
(data/cache/game_precip_archive.parquet) - what a board could have known, not what fell.
Three team-level factors: sum(actual) / sum(projected) in wet-forecast games over the same ratio in dry outdoor games -
pass yards (QB passing_yards), pass volume (QB passing_attempts), rush volume (RB rushing_attempts). A factor is kept only
when its 95% game-bootstrap CI excludes 1.0. Played rows only. Run from the repo root."""
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
logging.disable(logging.WARNING)
from data.loaders import load_box_score_stats  # noqa: E402
from data.transforms import score_projected_stats  # noqa: E402

WET_MM = 1.0
FACTORS = {'pass_yards': ('QB', 'passing_yards'), 'pass_volume': ('QB', 'passing_attempts'),
           'rush_volume': ('RB', 'rushing_attempts')}
# where each factor lands on the board (the flag's RAIN_STAT_FACTORS)
APPLY = {'pass_yards': {'QB': ['passing_yards'], 'WR': ['receiving_yards'], 'TE': ['receiving_yards'],
                        'RB': ['receiving_yards']},
         'pass_volume': {'QB': ['passing_attempts'], 'WR': ['targets', 'receptions'], 'TE': ['targets', 'receptions'],
                         'RB': ['targets', 'receptions']},
         'rush_volume': {'RB': ['rushing_attempts']}}
STAT_COLS = ['passing_attempts', 'passing_yards', 'rushing_attempts', 'targets', 'receptions', 'receiving_yards']
WEIGHT = {s: score_projected_stats({s: 1.0}, 'Full PPR') for s in STAT_COLS}   # linear scoring: points per unit
rng = np.random.default_rng(0)

arch = pd.read_parquet(ROOT / 'data' / 'cache' / 'game_precip_archive.parquet')
side = pd.concat([arch.assign(Team=arch['home_team']), arch.assign(Team=arch['away_team'])])
side['wx'] = np.where(side['precip_mm'] >= WET_MM, 'wet', 'dry')

# --- 1. forecast vs recorded weather text (no outcomes) ------------------------------------------------------------
RAIN = re.compile(r'\b(?:rain|showers?|drizzle|thunderstorms?|storms?)\b', re.I)
NOT_RAIN = re.compile(r'(?:chance of (?:rain|showers?)|no rain|rain (?:ending|ended)|\d+% chance)', re.I)
text = pd.concat([pd.read_parquet(ROOT / 'data' / 'cache' / f'pbp_{s}.parquet', columns=['game_id', 'weather'])
                  .groupby('game_id')['weather'].first() for s in range(2020, 2026)]).fillna('')
a = arch.set_index('game_id').join((text.str.contains(RAIN) & ~text.str.contains(NOT_RAIN)).rename('rec'), how='inner')
a['bin'] = pd.cut(a['precip_mm'], [-0.01, 0, 0.5, 1, 3, 1e9], labels=['0', '0-0.5', '0.5-1', '1-3', '3+'])
print(f'== 1. archived forecast (mm, game window) vs recorded rain text, {len(a)} outdoor games 2020-2025')
print(a.groupby('bin', observed=True)['rec'].agg(games='count', recorded_rain='sum').to_string())
print('wet-forecast games by season:', a[a['precip_mm'] >= WET_MM].groupby('season').size().to_dict())


# --- 2. boards + actuals ---------------------------------------------------------------------------------------------
def board_with_actuals(name, years):
    b = pd.read_parquet(ROOT / '.sweeps' / 'harness_boards' / name)
    b = b[b['variant'] == 'variant:noqwr']
    box = pd.concat([load_box_score_stats(y) for y in years])
    box = box[box['season_type'] == 'REG'].rename(columns={'player_display_name': 'Player', 'team': 'Team',
                                                           'season': 'year'})
    df = b.merge(box[['Player', 'Team', 'year', 'week', 'game_id', 'fantasy_points_ppr'] + STAT_COLS],
                 on=['Player', 'Team', 'year', 'week'], how='inner', suffixes=('', '_act'))
    df = df.merge(side[['season', 'week', 'Team', 'wx']], left_on=['year', 'week', 'Team'],
                  right_on=['season', 'week', 'Team'], how='left')
    df['wx'] = df['wx'].fillna('indoor')
    print(f'{name}: {len(b)} board rows, {len(df)} played; games by forecast',
          df.groupby('wx')['game_id'].nunique().to_dict())
    return df


fit_df = board_with_actuals('questionable_wr_removal_2022-2025_wk3-17.parquet', range(2022, 2026))
hold_df = board_with_actuals('questionable_wr_removal_2026_wk3-10.parquet', [2026])


def game_sums(df, pos, stat):
    s = df[(df['Pos'] == pos) & df['wx'].isin(['wet', 'dry'])][[stat, f'{stat}_act', 'wx', 'game_id']].dropna()
    return s.groupby(['wx', 'game_id'])[[stat, f'{stat}_act']].sum().reset_index()


def fit(df, boot=500):
    """{factor: (estimate, lo, hi)}"""
    out = {}
    for name, (pos, stat) in FACTORS.items():
        g = game_sums(df, pos, stat)
        ratio = lambda d: d[f'{stat}_act'].sum() / d[stat].sum()  # noqa: E731
        wet, dry = g[g['wx'] == 'wet'], g[g['wx'] == 'dry']
        boots = [ratio(wet.sample(len(wet), replace=True, random_state=rng)) /
                 ratio(dry.sample(len(dry), replace=True, random_state=rng)) for _ in range(boot)]
        out[name] = (ratio(wet) / ratio(dry), *np.percentile(boots, [2.5, 97.5]))
    return out


def kept(f):
    return {k: e for k, (e, lo, hi) in f.items() if lo > 1.0 or hi < 1.0}


def apply(df, factors):
    """the board's stat columns and points with the kept factors on wet-forecast rows"""
    out = df.copy()
    out['pts_adj'] = out['Model Proj Pts'].astype(float)
    wet = out['wx'] == 'wet'
    for name, f in factors.items():
        for pos, stats in APPLY[name].items():
            rows = wet & (out['Pos'] == pos)
            for stat in stats:
                before = out.loc[rows, stat].fillna(0.0)
                out.loc[rows, 'pts_adj'] += WEIGHT[stat] * before * (f - 1.0)
                out.loc[rows, stat] = before * f
    return out


def rmse(pred, act):
    return float(np.sqrt(np.mean((np.asarray(pred, float) - np.asarray(act, float)) ** 2)))


def score(base, adj):
    """RMSE base -> adjusted on wet-forecast played rows: fantasy points, QB passing yards, WR/TE receiving yards"""
    w = base['wx'] == 'wet'
    qb = w & (base['Pos'] == 'QB')
    rec = w & base['Pos'].isin(['WR', 'TE'])
    rb = w & (base['Pos'] == 'RB')
    return {'points': (rmse(base.loc[w, 'Model Proj Pts'], base.loc[w, 'fantasy_points_ppr']),
                       rmse(adj.loc[w, 'pts_adj'], adj.loc[w, 'fantasy_points_ppr'])),
            'QB passing_yards': (rmse(base.loc[qb, 'passing_yards'], base.loc[qb, 'passing_yards_act']),
                                 rmse(adj.loc[qb, 'passing_yards'], adj.loc[qb, 'passing_yards_act'])),
            'WR/TE receiving_yards': (rmse(base.loc[rec, 'receiving_yards'], base.loc[rec, 'receiving_yards_act']),
                                      rmse(adj.loc[rec, 'receiving_yards'], adj.loc[rec, 'receiving_yards_act'])),
            # informational, added after the fit: not part of the pre-set bar
            'RB rushing_attempts (info)': (rmse(base.loc[rb, 'rushing_attempts'], base.loc[rb, 'rushing_attempts_act']),
                                           rmse(adj.loc[rb, 'rushing_attempts'], adj.loc[rb, 'rushing_attempts_act'])),
            'rows': int(w.sum())}


print(f'\n== 2. fit on 2022-2025 (wet = >= {WET_MM} mm over the game window); factor [95% CI]')
full = fit(fit_df)
for k, (e, lo, hi) in full.items():
    print(f'  {k:12s} {e:.3f} [{lo:.3f}, {hi:.3f}]  {"KEPT" if lo > 1 or hi < 1 else "-> 1.0"}')
print('  kept:', {k: round(v, 3) for k, v in kept(full).items()})

print('\n== 3. leave one season out (fit on the other three, CI rule inside each fold)')
folds = []
for season in range(2022, 2026):
    f = kept(fit(fit_df[fit_df['year'] != season], boot=300))
    test = fit_df[fit_df['year'] == season]
    folds.append(apply(test, f))
    print(f'  {season}: kept {({k: round(v, 3) for k, v in f.items()})}; wet rows {int((test["wx"] == "wet").sum())}')
pooled = pd.concat(folds)          # keeps fit_df's row labels, so the base rows line up
res = score(pd.concat([fit_df[fit_df['year'] == s] for s in range(2022, 2026)]), pooled)
for k, v in res.items():
    print(f'  pooled {k}: {v if k == "rows" else f"{v[0]:.3f} -> {v[1]:.3f} ({v[1] - v[0]:+.3f})"}')

print('\n== 4. 2026 weeks 3-10 holdout (factors from all of 2022-2025; reported, not gated)')
res = score(hold_df, apply(hold_df, kept(full)))
for k, v in res.items():
    print(f'  {k}: {v if k == "rows" else f"{v[0]:.3f} -> {v[1]:.3f} ({v[1] - v[0]:+.3f})"}')

# 2026-12-06, the user's call: ship pass yards and rush volume without the CI rule ("a relatively clear movement,
# especially in a small sample"). The same out-of-sample checks for that form.
SHIP = ('pass_yards', 'rush_volume')
print(f'\n== 5. shipped form {SHIP}, no CI rule: leave one season out, then the 2026 holdout')
folds = []
for season in range(2022, 2026):
    f = {k: v[0] for k, v in fit(fit_df[fit_df['year'] != season], boot=50).items() if k in SHIP}
    folds.append(apply(fit_df[fit_df['year'] == season], f))
    print(f'  {season}: {({k: round(v, 3) for k, v in f.items()})}')
res = score(pd.concat([fit_df[fit_df['year'] == s] for s in range(2022, 2026)]), pd.concat(folds))
for k, v in res.items():
    print(f'  pooled {k}: {v if k == "rows" else f"{v[0]:.3f} -> {v[1]:.3f} ({v[1] - v[0]:+.3f})"}')
res = score(hold_df, apply(hold_df, {k: full[k][0] for k in SHIP}))
for k, v in res.items():
    print(f'  2026 {k}: {v if k == "rows" else f"{v[0]:.3f} -> {v[1]:.3f} ({v[1] - v[0]:+.3f})"}')
