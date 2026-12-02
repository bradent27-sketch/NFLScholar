"""Build the participation pass-snap caches (2021-2025) and compare them with the PFF weekly pass_plays (2024-2025)."""
import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
sys.path.insert(0, r'E:\NFLScholar')
from data.pass_snaps import participation_pass_snaps  # noqa: E402
from data.route_participation import weekly_route_rows  # noqa: E402

for yr in (2021, 2022, 2023, 2024, 2025):
    d = participation_pass_snaps(yr)
    print(yr, len(d), 'rows', d['week'].nunique() if len(d) else 0, 'weeks', d['_key'].nunique() if len(d) else 0, 'players')
for yr in (2024, 2025):
    p = participation_pass_snaps(yr)
    f = weekly_route_rows(yr, 19)
    pos = f[['week', 'Team', '_key', 'position']]
    m = p.merge(f, on=['week', 'Team', '_key'], how='inner')
    print(f"\n{yr}: matched {len(m)} player-games (PFF rows {len(f)}, participation {len(p)})")
    team = m.groupby(['week', 'Team'])[['team_db_x', 'team_db_y']].first()
    print(f"  team dropbacks: participation {team['team_db_x'].mean():.1f} vs PFF max pass_plays {team['team_db_y'].mean():.1f}, "
          f"corr {team.corr().iloc[0,1]:.3f}")
    for ps in ('WR', 'TE', 'HB', 'RB', 'FB'):
        s = m[m['position'] == ps]
        if len(s) < 50:
            continue
        a = s['pass_snaps'] / s['team_db_x']
        b = s['pass_plays'] / s['team_db_y']
        r = s['routes'] / s['team_db_y']
        print(f"  {ps}: n {len(s)}  share participation {a.mean():.3f} PFF pass_plays {b.mean():.3f} PFF routes {r.mean():.3f}; "
              f"corr part~pff {np.corrcoef(a, b)[0,1]:.3f}, part~routes {np.corrcoef(a, r)[0,1]:.3f}; "
              f"|diff| p90 {np.percentile((a-b).abs(), 90):.3f}")
