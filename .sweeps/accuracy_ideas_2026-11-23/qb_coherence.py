"""QB line vs the sum of his pass-catchers' lines (team-week), held out by season: weight on the receivers' sum."""
import numpy as np, pandas as pd
P = pd.read_parquet(r'E:\NFLScholar\.sweeps\deep_audit\panel.parquet',
    columns=['key','pos','team','year','week','played','p_passing_yards','y_passing_yards','p_receiving_yards','p_targets',
             'p_passing_attempts','y_passing_attempts','p_passing_tds','y_passing_tds','p_receiving_tds','Availability'])
P = P[P['week'].between(3, 17)]
qb = P[P['pos'].eq('QB') & P['played']].sort_values('p_passing_attempts').groupby(['year','week','team']).tail(1)
qb = qb[qb['p_passing_attempts'] > 20]
rec = P[P['pos'].isin(['RB','WR','TE'])].copy()
for c in ['p_receiving_yards','p_targets','p_receiving_tds']:
    rec[c] = rec[c] * rec['Availability'].fillna(1.0)
rs = rec.groupby(['year','week','team'])[['p_receiving_yards','p_targets','p_receiving_tds']].sum().reset_index()
D = qb.merge(rs, on=['year','week','team'], suffixes=('', '_sum'))
for qcol, scol, ycol, lab in (('p_passing_yards','p_receiving_yards_sum','y_passing_yards','passing yards'),
                              ('p_passing_attempts','p_targets_sum','y_passing_attempts','attempts vs targets'),
                              ('p_passing_tds','p_receiving_tds_sum','y_passing_tds','passing TDs')):
    d = D[[qcol, scol, ycol, 'year']].dropna()
    out = []
    for yr in sorted(d['year'].unique()):
        tr, te = d[d['year']!=yr], d[d['year']==yr]
        k = tr[qcol].mean() / tr[scol].mean()
        best = min(np.linspace(0, 1, 21), key=lambda w: (((1-w)*tr[qcol] + w*k*tr[scol] - tr[ycol])**2).mean())
        base = ((te[qcol]-te[ycol])**2).mean(); new = (((1-best)*te[qcol] + best*k*te[scol] - te[ycol])**2).mean()
        out.append((int(yr), round(float(best),2), round(100*(new-base)/base, 2)))
    print(lab, out)
