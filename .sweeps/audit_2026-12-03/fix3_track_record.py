"""Audit fix 3, Track Record after dropping the stale-line boards' market side (ledger_scorecard.STALE_MARKET_FILES,
2026-12-04). Prints model vs market and model vs FantasyPros by week, as the page shows them. Read-only. Run from the
repo root (E:\\NFLScholar)."""
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.disable(logging.WARNING)
from data.ledger_scorecard import load_scored_ledger, weekly_comparison  # noqa: E402
from data.loaders import load_schedule  # noqa: E402
from data.weekly_projections import load_and_merge_data  # noqa: E402

YEAR = 2026
stats, _tc, name_col, _ = load_and_merge_data(YEAR, 'Full PPR')
frame, info = load_scored_ledger(YEAR, stats, name_col, load_schedule(YEAR))
print(info)
pd.set_option('display.width', 200)
for source in ('Market', 'FantasyPros'):
    print(f'\n== Model vs {source} (pre-kickoff, startable, paired)')
    print(weekly_comparison(frame, source).to_string(index=False))
