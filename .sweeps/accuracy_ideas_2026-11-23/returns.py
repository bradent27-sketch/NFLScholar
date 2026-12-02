"""Bias for players back from missed team games / season debuts (panel, played rows, weeks 3-17)."""
import numpy as np, pandas as pd
START_N = {'QB': 12, 'RB': 30, 'WR': 40, 'TE': 14}
P = pd.read_parquet(r'E:\NFLScholar\.sweeps\deep_audit\panel.parquet',
    columns=['key','pos','team','year','week','played','p_points','y_points','h_games','Expected Snap Share','a_weekly_snap_pct','h_ps_games'])
P = P[P['week'].between(1, 17)].sort_values(['year','key','week'])
team_weeks = P.groupby(['year','team'])['week'].apply(lambda s: sorted(set(s))).to_dict()
last, prevs = {}, []
for r in P.itertuples():
    prevs.append(last.get((r.year, r.key), np.nan))
    if r.played: last[(r.year, r.key)] = r.week
P['prev_w'] = prevs
P['missed'] = [np.nan if np.isnan(r.prev_w) else sum(1 for w in team_weeks.get((r.year, r.team), []) if r.prev_w < w < r.week)
               for r in P.itertuples()]
P['start'] = False
for (y, w, pos), g in P.groupby(['year','week','pos']):
    P.loc[g['p_points'].nlargest(START_N.get(pos,30)).index, 'start'] = True
D = P[P['played'] & P['week'].between(3,17) & P['pos'].isin(['RB','WR','TE'])].copy()
D['grp'] = np.select([D['h_games'].fillna(0).eq(0) & D['h_ps_games'].fillna(0).gt(4), D['missed'].ge(3), D['missed'].ge(1)],
                     ['debut', 'back after 3+ missed', 'back after 1-2 missed'], 'no gap')
D['res'] = D['y_points'] - D['p_points']
for scope, sub in (('START', D[D['start']]), ('every played', D)):
    print(scope); print(sub.groupby(['grp','pos'])['res'].agg(['size','mean']).round(3).to_string())
    print(sub[sub['grp']!='no gap'].groupby(['grp','year'])['res'].mean().unstack().round(2).to_string())
