"""Audit fix 3 (2026-12-04): re-score the live market benchmark without the stale pick'em lines. Read-only: data/ledger is
never written.

For each 2026 ledger file in weeks 11-13: the archived snapshot it was built from (the latest non-empty one pulled at or
before its build time), the books in it read from a saved file older than that slate (data.odds_weekly.slate_start), and
the market projection rebuilt the way the board builds it (weekly_market_frame, Full PPR) - with every book (a check that
it reproduces the ledger's 'Mkt Market Pts') and without the stale books. Then the Track Record's model-vs-market numbers
(data.ledger_scorecard, pre-kickoff boards, startable pool, coverage >= 0.9) with the old and the rebuilt market column.
A counterfactual, not what a fixed pull would have shown: with the guard, Underdog would have gone live for that week's
lines, which nobody archived. Run from the repo root (E:\\NFLScholar).
"""
import glob
import json
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.disable(logging.WARNING)
from data.draft_board import DEFAULT_SCORING  # noqa: E402
from data.ledger_scorecard import load_scored_ledger, weekly_comparison  # noqa: E402
from data.loaders import load_schedule  # noqa: E402
from data.odds_weekly import PROPS_ARCHIVE_DIR, _parse_time, slate_start, weekly_market_frame  # noqa: E402
from data.prediction_ledger import LEDGER_DIR  # noqa: E402
from data.utils import clean_name_exact  # noqa: E402
from data.weekly_projections import load_and_merge_data  # noqa: E402

YEAR, WEEKS = 2026, (11, 12, 13)
SCORING = {**DEFAULT_SCORING, 'rec': 1.0}       # every 2026 ledger file is Full PPR (checked below)

archive = []
for path in sorted(glob.glob(os.path.join(PROPS_ARCHIVE_DIR, f'{YEAR}_wk*.json'))):
    if os.path.getsize(path) < 10_000:
        continue
    try:
        blob = json.load(open(path, encoding='utf-8'))
    except json.JSONDecodeError:
        continue
    archive.append((pd.Timestamp(_parse_time(blob['fetched_at'])), path, blob))
archive.sort(key=lambda t: t[0])

stats, _tc, name_col, _ = load_and_merge_data(YEAR, 'Full PPR')
frame, info = load_scored_ledger(YEAR, stats, name_col, load_schedule(YEAR))
assert info['scoring'] == 'Full PPR' and not info['mixed_scoring'], info
frame['build'] = pd.to_datetime(frame['build_ts'], utc=True)
frame['market_new'] = frame['market_pts']

print('== ledger files, their snapshot and the stale books in it')
for path in sorted(glob.glob(os.path.join(LEDGER_DIR, f'{YEAR}_wk*.parquet'))):
    week = int(os.path.basename(path).split('_wk')[1][:2])
    if week not in WEEKS:
        continue
    led = pd.read_parquet(path)
    build = pd.Timestamp(led['build_ts'].iloc[0]).tz_convert('UTC')
    before = [a for a in archive if a[0] <= build]
    if not before:
        print(f'  {os.path.basename(path)}: no snapshot before the build')
        continue
    fetched, snap_path, blob = before[-1]
    start = slate_start(fetched)
    stale = sorted(b for b, s in (blob.get('status') or {}).items()
                   if isinstance(s, dict) and s.get('saved_at') and _parse_time(s['saved_at']) < start)
    props = pd.DataFrame(blob['rows'])
    pool = led[['Player', 'Pos']]
    old = weekly_market_frame(props, SCORING, name_pool=pool)
    led['_key'] = clean_name_exact(led['Player'])
    chk = led.merge(old.assign(_key=clean_name_exact(old['Player']))[['_key', 'Market Pts']], on='_key', how='inner')
    both = chk['Mkt Market Pts'].notna() & chk['Market Pts'].notna()
    same = float((np.abs(chk.loc[both, 'Mkt Market Pts'] - chk.loc[both, 'Market Pts']) < 0.05).mean()) if both.any() else np.nan
    line = (f'  {os.path.basename(path)} (week {week}, built {build:%m-%d %H:%M}Z) <- {os.path.basename(snap_path)}; '
            f'stale: {", ".join(stale) or "none"}; rebuild reproduces the ledger on {same:.0%} of {int(both.sum())} rows')
    if not stale:
        print(line)
        continue
    book = props['provider'].astype(str).str.split(' (', regex=False).str[0]
    new = weekly_market_frame(props[~book.isin(stale)], SCORING, name_pool=pool)
    new = new.assign(_key=clean_name_exact(new['Player']))
    pts = new.set_index('_key')['Market Pts'].where(pd.to_numeric(new.set_index('_key')['Coverage'], errors='coerce') >= 0.9)
    pts = pts[~pts.index.duplicated()]
    rows = frame['build'].eq(build) & frame['week'].eq(week)
    frame.loc[rows, 'market_new'] = frame.loc[rows, '_key'].map(pts).to_numpy()
    o, n = frame.loc[rows, 'market_pts'], frame.loc[rows, 'market_new']
    moved = o.notna() & n.notna()
    print(line + f'\n      scored rows from this file {int(rows.sum())}: market priced {int(o.notna().sum())} -> {int(n.notna().sum())}; '
          f'on rows priced both ways mean |change| {float((o[moved] - n[moved]).abs().mean()):.2f}, '
          f'> 1 pt {int(((o[moved] - n[moved]).abs() > 1).sum())}')

print('\n== Track Record, model vs market (pre-kickoff, startable, paired)')
for label, col in (('ledger as saved', 'market_pts'), ('without the stale books', 'market_new')):
    t = weekly_comparison(frame.assign(market_pts=frame[col]), 'Market')
    t = t[t['week'].isin([*WEEKS, 'All'])]
    print(f'  {label}:')
    print(t[['week', 'n', 'model_rmse', 'bench_rmse', 'model_bias', 'bench_bias']].round(3).to_string(index=False))
