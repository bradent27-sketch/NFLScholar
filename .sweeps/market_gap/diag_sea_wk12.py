"""Why did the returning-starter rule not pick Sam Darnold for SEA week 12 (back from injury)?"""
import logging
import sys
sys.path.insert(0, r'E:\NFLScholar')
logging.disable(logging.WARNING)
import pandas as pd  # noqa: E402
import data.weekly_projections as wp  # noqa: E402
from data.transforms import load_and_merge_data  # noqa: E402
from data.loaders import load_schedule  # noqa: E402

stats, tc, nc, _ = load_and_merge_data(2026, 'Full PPR')
prior, ptc, pnc, _ = load_and_merge_data(2025, 'Full PPR')
ret = wp.qb1_returning_inputs(2026, 12, stats, nc, tc, prior, pnc, ptc, load_schedule(2026))
k = wp.clean_name_exact(pd.Series(['Sam Darnold'])).iloc[0]
print('prior share', {t: v for (t, kk), v in ret['prior_share'].items() if kk == k})
print('listed out by week', [w for w, s in ret['out_by_week'].items() if k in s])
q = stats[stats['position'].astype(str).eq('QB') & stats[tc].eq('SEA')]
print(q[['week', nc, 'weekly_snap_pct', 'passing_attempts']].sort_values('week').to_string(index=False))
