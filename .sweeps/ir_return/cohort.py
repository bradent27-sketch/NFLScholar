"""Idea 6 re-measure (2026-11-23): bias of players back from an absence on the CURRENT model's boards.

Boards: the pass-snap trend harness run's 'pst' arm (= DEFAULT_FEATURES 88 + injury/reserve replay), 2022-2025 weeks 3-17
and 2026 weeks 3-10. Actuals and 'played' exactly as the harness scores them (box score, a silent game = 0).
Groups (RB/WR/TE, played rows): season debut (no game yet this season), back after 3+ missed team games, back after 1-2,
no gap. Reason = the player's latest weekly-roster code during the absence: IR (R01/R48), PUP (R04), NFI (R05/R27),
SUSP (R40), none (on the 53: inactive or active). Game back 1 = the return game, 2 = his next played game.
Writes rows.parquet next to this script for follow-up reads."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r'E:\NFLScholar')
sys.path.insert(0, str(ROOT))
from data.transforms import load_and_merge_data  # noqa: E402
from data.silent_games import played_players  # noqa: E402
from data.historical_availability import load_weekly_rosters  # noqa: E402
from data.utils import clean_name_exact  # noqa: E402
from scripts.harness_v2 import STARTABLE_N  # noqa: E402

OUT = Path(__file__).with_name('rows.parquet')
BOARDS = [ROOT / '.sweeps/harness_boards/pass_snap_trend_2022-2025_wk3-17.parquet',
          ROOT / '.sweeps/harness_boards/pass_snap_trend_2026_wk3-10.parquet']
REASON = {'R01': 'IR', 'R48': 'IR', 'R04': 'PUP', 'R05': 'NFI', 'R27': 'NFI', 'R40': 'SUSP'}

for p in BOARDS:
    if not p.exists():
        raise SystemExit(f'missing board file {p}: rerun the pass-snap trend harness with --variant-boards')
B = pd.concat([pd.read_parquet(p) for p in BOARDS], ignore_index=True)
B = B[B['variant'].eq('variant:pst')].rename(columns={'Games This Season': 'games_board', 'Expected Snap Share': 'proj_snap',
                                             'Model Proj Pts': 'proj'}).copy()
if B.empty:
    raise SystemExit("no 'variant:pst' rows in the board files")
B['start'] = False
for (y, w, pos), g in B.groupby(['year', 'week', 'Pos']):
    B.loc[g['proj'].nlargest(STARTABLE_N.get(pos, 40)).index, 'start'] = True
B = B[B['Pos'].isin(['RB', 'WR', 'TE'])]

rows = []
for year in sorted(B['year'].unique()):
    stats, team_col, name_col, _ = load_and_merge_data(int(year), 'Full PPR')
    prior, _, prior_name, _ = load_and_merge_data(int(year) - 1, 'Full PPR')
    wk = pd.to_numeric(stats['week'], errors='coerce')
    stats = stats.assign(_w=wk)
    weeks = sorted(int(w) for w in stats['_w'].dropna().unique() if w <= 17)
    played = {w: played_players(int(year), w, stats, name_col, team_col) for w in weeks}
    pts = {w: stats[stats['_w'] == w].groupby(name_col)['fantasy_points_ppr'].sum() for w in weeks}
    snap = {w: stats[stats['_w'] == w].groupby(name_col)['weekly_snap_pct'].max() for w in weeks}
    team_weeks = stats.groupby(team_col)['_w'].apply(lambda s: set(int(x) for x in s.dropna())).to_dict()
    pw = pd.to_numeric(prior['week'], errors='coerce')
    pr = prior[pw.between(1, 17)]
    prior_games = pr.groupby(prior_name)['week'].nunique()
    prior_snap = pr.groupby(prior_name)['weekly_snap_pct'].mean()
    ros = load_weekly_rosters(int(year))
    if ros.empty:
        raise SystemExit(f'{year}: no weekly rosters')
    ros = ros.assign(_w=pd.to_numeric(ros['week'], errors='coerce'), _k=clean_name_exact(ros['full_name'].astype(str)))
    codes = {(k, int(w)): c for k, w, c in zip(ros['_k'], ros['_w'], ros['status_description_abbr'].astype(str))}
    by = B[B['year'].eq(year)]
    keys = dict(zip(by['Player'], clean_name_exact(by['Player'].astype(str))))
    for r in by.itertuples():
        w = int(r.week)
        if w not in played or r.Player not in played[w]:
            continue
        earlier = [x for x in weeks if x < w and r.Player in played[x]]
        prev = earlier[-1] if earlier else None
        tw = team_weeks.get(r.Team, set())
        gap_weeks = [x for x in sorted(tw) if (prev is None or x > prev) and x < w]
        missed = len(gap_weeks)
        k = keys[r.Player]
        gap_codes = [codes.get((k, x), '') for x in gap_weeks]
        reason = next((REASON[c] for c in reversed(gap_codes) if c in REASON), 'none') if gap_weeks else 'none'
        grp = ('debut' if prev is None else 'back 3+' if missed >= 3 else 'back 1-2' if missed >= 1 else 'no gap')
        rows.append({'year': int(year), 'week': w, 'player': r.Player, 'pos': r.Pos, 'team': r.Team, 'start': r.start,
                     'proj': r.proj, 'actual': float(pts[w].get(r.Player, 0.0)),
                     'proj_snap': r.proj_snap, 'actual_snap': float(snap[w].get(r.Player, np.nan)),
                     'games_board': r.games_board, 'grp': grp, 'missed': missed, 'reason': reason,
                     'prev_week': prev, 'prior_games': float(prior_games.get(r.Player, 0)),
                     'prior_snap': float(prior_snap.get(r.Player, np.nan))})
    print(year, 'done', flush=True)

D = pd.DataFrame(rows)
# game back 2: the next played row after a debut / 3+ return
D = D.sort_values(['year', 'player', 'week']).reset_index(drop=True)
D['game_back'] = np.where(D['grp'].isin(['debut', 'back 3+']), 1, 0)
prev_grp = D.groupby(['year', 'player'])['grp'].shift(1)
prev_reason = D.groupby(['year', 'player'])['reason'].shift(1)
second = D['grp'].eq('no gap') & prev_grp.isin(['debut', 'back 3+'])
D.loc[second, 'game_back'] = 2
D.loc[second, 'reason'] = prev_reason[second]
D.loc[second, 'grp'] = prev_grp[second] + ' (2nd game)'
D['res'] = D['actual'] - D['proj']
D['snap_res'] = D['actual_snap'] - D['proj_snap']
D.to_parquet(OUT, index=False)

pd.set_option('display.width', 200)
est = D['prior_games'].ge(5) & D['prior_snap'].ge(0.5)
for scope, sub in (('START', D[D['start']]), ('every played', D)):
    g = sub[sub['grp'] != 'no gap']
    print(f'\n== {scope}: group x reason (res = actual - projected; snap_res = actual - projected snap share)')
    print(g.groupby(['grp', 'reason']).agg(n=('res', 'size'), res=('res', 'mean'), ratio=('actual', 'sum'),
                                           proj=('proj', 'sum'), snap_res=('snap_res', 'mean'))
          .assign(ratio=lambda t: (t['ratio'] / t['proj']).round(2)).drop(columns='proj').round(3).to_string())
    print(f'\n-- {scope}: established last season (5+ games, 50%+ snaps), debut / back 3+, by reason x pos')
    e = g[est.reindex(g.index) & g['game_back'].eq(1)]
    print(e.groupby(['grp', 'reason', 'pos']).agg(n=('res', 'size'), res=('res', 'mean'),
                                                  snap_res=('snap_res', 'mean')).round(3).to_string())
    print(f'\n-- {scope}: established debuts / back 3+, by season (res)')
    print(e.groupby(['grp', 'reason', 'year'])['res'].mean().unstack().round(2).to_string())
