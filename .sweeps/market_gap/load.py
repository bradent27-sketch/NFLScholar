"""Idea 10 (2026-12-01): the 2026 live record, paired model / market / actual, from the pre-kickoff ledger boards
(data.ledger_scorecard, the Track Record page's loader). Run from the repo root. Writes .sweeps/market_gap/scored_2026.pkl."""
import logging
import sys
sys.path.insert(0, r'E:\NFLScholar')
logging.disable(logging.WARNING)
import pandas as pd  # noqa: E402
import data.ledger_scorecard as lsc  # noqa: E402
from data.loaders import load_schedule  # noqa: E402
from data.transforms import load_and_merge_data  # noqa: E402

stats, _t, name_col, _ = load_and_merge_data(2026, 'Full PPR')
frame, info = lsc.load_scored_ledger(2026, stats, name_col, load_schedule(2026))
print(info)
print('weeks with box scores:', sorted(frame['week'].unique().tolist()))
live = frame[frame['pre_kickoff']]
print('pre-kickoff rows by week:', live.groupby('week').size().to_dict())
print('with a full market line:', live['market_pts'].notna().groupby(live['week']).sum().to_dict())
print('feature hashes / git shas in use:', live.groupby('week')['git_sha'].nunique().to_dict())
frame.to_pickle(r'E:\NFLScholar\.sweeps\market_gap\scored_2026.pkl')
