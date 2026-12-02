import warnings; warnings.filterwarnings('ignore')
import logging; logging.disable(logging.WARNING)
import pandas as pd
pd.set_option('display.width', 200)
from data.loaders import load_schedule
from data.transforms import load_and_merge_data
import data.ledger_scorecard as lsc
stats_df, _t, name_col, _ = load_and_merge_data(2026, 'Full PPR')
frame, info = lsc.load_scored_ledger(2026, stats_df, name_col, load_schedule(2026))
print(info, len(frame), sorted(frame['week'].unique()))
for pos in (None, 'QB', 'RB', 'WR', 'TE'):
    t = lsc.weekly_comparison(frame, 'Market', pos=pos)
    a = t[t['week'] == 'All']
    print(pos or 'ALL', a[['n','model_rmse','bench_rmse','model_bias','bench_bias','model_pairwise','bench_pairwise']].round(3).to_string(index=False, header=pos is None))
print()
t = lsc.weekly_comparison(frame, 'Market')
print(t.round(3).to_string(index=False))
frame.to_pickle(r'E:\NFLScholar\.sweeps\accuracy_ideas_2026-11-23\scored_2026.pkl')
