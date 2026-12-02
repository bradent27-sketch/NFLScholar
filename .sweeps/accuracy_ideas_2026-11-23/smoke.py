"""Smoke: one board (2025 week 10 and 2026 week 9) with DEFAULT_FEATURES vs DEFAULT - route rise + v2_recal_pass_snap_trend."""
import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
sys.path.insert(0, r'E:\NFLScholar')
from data.weekly_projections import build_weekly_projections, DEFAULT_FEATURES  # noqa: E402
from data.pass_snaps import pass_snap_rows  # noqa: E402
from data.utils import clean_name_exact  # noqa: E402

arm = (set(DEFAULT_FEATURES) - {'v2_wr_route_rise', 'v2_te_route_rise'}) | {'v2_recal_pass_snap_trend'}
for year, week in ((2025, 10), (2026, 9)):
    out = {}
    for name, feats in (('base', set(DEFAULT_FEATURES)), ('arm', arm)):
        build_weekly_projections.clear()
        proj, meta = build_weekly_projections(year, week, 'Full PPR', as_of_week=week, apply_injury=False, features=frozenset(feats))
        out[name] = proj.set_index(['Player', 'Pos', 'Team'])
    b, a = out['base'], out['arm']
    j = b[['Model Proj Pts', 'targets', 'receptions', 'receiving_yards']].join(
        a[['Model Proj Pts', 'targets', 'receptions', 'receiving_yards']], rsuffix='_arm', how='inner')
    j['d_pts'] = j['Model Proj Pts_arm'] - j['Model Proj Pts']
    moved = j[j['d_pts'].abs() > 0.005]
    pos = j.index.get_level_values('Pos')
    print(f"\n{year} week {week}: rows {len(j)}, moved {len(moved)}; by pos {pd.Series(moved.index.get_level_values('Pos')).value_counts().to_dict()}")
    print(f"  only receiving moved? QB rows moved: {int((moved.index.get_level_values('Pos') == 'QB').sum())}")
    print(f"  d_pts mean {moved['d_pts'].mean():+.3f}, sd {moved['d_pts'].std():.3f}, min {moved['d_pts'].min():+.2f}, max {moved['d_pts'].max():+.2f}")
    print(moved.sort_values('d_pts')[['Model Proj Pts', 'Model Proj Pts_arm', 'targets', 'targets_arm', 'd_pts']].iloc[np.r_[0:5, -5:0]].round(2).to_string())
    # name join coverage: board WR/TE/RB with 3+ points vs pass-snap rows
    rows = pass_snap_rows(year, week)
    keys = set(zip(rows['Team'], rows['_key']))
    from data.pff_alignment import _canonical_team_key
    top = b[(b.index.get_level_values('Pos').isin(['WR', 'TE', 'RB'])) & (b['Model Proj Pts'] >= 3)]
    hit = [(_canonical_team_key(t), k) in keys for t, k in zip(top.index.get_level_values('Team'),
                                                             clean_name_exact(pd.Series(top.index.get_level_values('Player'))))]
    print(f"  board WR/TE/RB 3+ pts found in pass-snap rows: {np.mean(hit):.3f} of {len(top)}; misses: "
          f"{[p for p, h in zip(top.index.get_level_values('Player'), hit) if not h][:12]}")
