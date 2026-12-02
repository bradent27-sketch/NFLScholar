"""Why 2026 reads worse: (1) week bands per season, (2) 2024-2025 held-out seasons scored with PFF inputs (fit on
participation in the other seasons), variant last_x_s2d +td."""
import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
sys.path.insert(0, r'E:\NFLScholar')
from data.pass_snaps import pass_snap_trend  # noqa: E402
from data.route_participation import weekly_route_rows  # noqa: E402
from data.loaders import load_pbp  # noqa: E402
from data.pff_alignment import _canonical_team_key  # noqa: E402

OUT = r'E:\NFLScholar\.sweeps\accuracy_ideas_2026-11-23'
D = pd.read_pickle(f'{OUT}/route_recal_best.pkl')
D['band'] = pd.cut(D['week'], [0, 7, 12, 17], labels=['wk3-7', 'wk8-12', 'wk13-17'])
print('-- (1) points MSE % arm vs base by week band (every row WR/TE/RB, START in brackets)')
for yr in sorted(D['year'].unique()):
    line = []
    for band in ('wk3-7', 'wk8-12', 'wk13-17'):
        for scope in ('every', 'START'):
            s = D[(D['year'] == yr) & (D['band'] == band)]
            if scope == 'START':
                s = s[s['start'].fillna(False).astype(bool)]
            if len(s) < 30:
                continue
            eb, ea = ((s.b_pts - s.y_points) ** 2).mean(), ((s.a_pts - s.y_points) ** 2).mean()
            line.append(f"{band} {scope} {100*(ea-eb)/eb:+.2f} (n {len(s)}, moved {int(s.moved.sum())})")
    print(yr, ' | '.join(line))

# (2) source swap: PFF pass_plays trend for 2024-2025, compared with participation's, on the same player-weeks
print('\n-- (2) 2024-2025 trend ratio, participation vs PFF on the same player-weeks')
from data.pass_snaps import participation_pass_snaps  # noqa: E402
for yr in (2024, 2025):
    pbp = load_pbp(yr)
    pbp = pbp.loc[pbp['season_type'] == 'REG', ['week', 'posteam']].dropna().drop_duplicates()
    pbp['Team'] = pbp['posteam'].map(_canonical_team_key)
    part = participation_pass_snaps(yr)
    rows = []
    for wk in range(4, 18):
        tl = pbp[pbp['week'] < wk].groupby('Team')['week'].max()
        a = pass_snap_trend(part[part['week'] < wk][['week', 'Team', '_key', 'pass_snaps', 'team_db']])
        r = weekly_route_rows(yr, wk)
        r = r[r['pass_plays'] > 0].rename(columns={'pass_plays': 'pass_snaps'})
        b = pass_snap_trend(r[['week', 'Team', '_key', 'pass_snaps', 'team_db']])
        pos = r.drop_duplicates(['Team', '_key'])[['Team', '_key', 'position']]
        m = a.merge(b, on=['Team', '_key'], suffixes=('_p', '_f')).merge(pos, on=['Team', '_key'])
        m = m[(m['last_week_p'] == m['last_week_f']) & (m['last_week_p'].to_numpy() == tl.reindex(m['Team']).to_numpy())]
        rows.append(m.assign(week=wk))
    M = pd.concat(rows, ignore_index=True)
    for p in ('WR', 'TE', 'HB'):
        s = M[M['position'] == p]
        rp = (s.ps_last_p / s.ps_before_p - 1).clip(-0.8, 1.5)
        rf = (s.ps_last_f / s.ps_before_f - 1).clip(-0.8, 1.5)
        print(f"  {yr} {p}: n {len(s)}  corr {np.corrcoef(rp, rf)[0,1]:.3f}  mean part {rp.mean():+.3f} pff {rf.mean():+.3f}  "
              f"sd part {rp.std():.3f} pff {rf.std():.3f}  slope pff~part {np.polyfit(rp, rf, 1)[0]:.2f}")
