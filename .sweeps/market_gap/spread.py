"""Idea 10 follow-up: are our numbers too spread out? Slope of actual on each source (1 = calibrated, under 1 = too
spread out), the same against the other source's gap, and the per-half RMSE. START pool, both projected him."""
import numpy as np
import pandas as pd

D = r'E:\NFLScholar\.sweeps\market_gap'
exec(open(fr'{D}\analyze.py', encoding='utf-8').read().split('def confirmed')[0])   # same rows and columns as analyze.py
s = f[f['start'] & ~f['zeroed']]
for pos, x in [('all', s)] + list(s.groupby('Pos')):
    bm = np.polyfit(x['model_pts'], x['actual_pts'], 1)[0]
    bk = np.polyfit(x['market_pts'], x['actual_pts'], 1)[0]
    both = np.linalg.lstsq(np.c_[np.ones(len(x)), x['model_pts'], x['market_pts']], x['actual_pts'], rcond=None)[0]
    print(f"{pos:>3}: n {len(x):4d}  slope on ours {bm:.2f}  on market {bk:.2f}  together: ours {both[1]:+.2f} market {both[2]:+.2f}"
          f"  sd ours {x['model_pts'].std():.2f} market {x['market_pts'].std():.2f}")
for h, x in s.groupby('half'):
    print(h, f"RMSE ours {np.sqrt(((x['model_pts'] - x['actual_pts']) ** 2).mean()):.3f} market "
             f"{np.sqrt(((x['market_pts'] - x['actual_pts']) ** 2).mean()):.3f}, ours closer on {((x['model_pts'] - x['actual_pts']).abs() < (x['market_pts'] - x['actual_pts']).abs()).mean():.1%}")
q = s[s['tag'].eq('Questionable')]
print('Questionable by week:', q.groupby('week').size().to_dict(), 'by Pos:', q.groupby('Pos').size().to_dict())
print('Questionable bias by Pos:', q.groupby('Pos').apply(lambda x: pd.Series({'model': (x['model_pts'] - x['actual_pts']).mean(), 'market': (x['market_pts'] - x['actual_pts']).mean()}), include_groups=False).round(2).to_dict('index'))
