"""Audit fix 3 (2026-12-04): every 2026 ledger file whose market side came from a snapshot that read a saved book file
older than that slate (data.odds_weekly.slate_start). The snapshot is the latest non-empty archived pull at or before the
file's build time (fix3_rescore.py shows this reproduces the ledger's market on 100% of rows). Read-only. Run from the
repo root (E:\\NFLScholar)."""
import glob
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.odds_weekly import PROPS_ARCHIVE_DIR, _parse_time, slate_start  # noqa: E402
from data.prediction_ledger import LEDGER_DIR  # noqa: E402

archive = []
for path in sorted(glob.glob(os.path.join(PROPS_ARCHIVE_DIR, '2026_wk*.json'))):
    if os.path.getsize(path) < 10_000:
        continue
    try:
        blob = json.load(open(path, encoding='utf-8'))
    except json.JSONDecodeError:
        continue
    archive.append((pd.Timestamp(_parse_time(blob['fetched_at'])), os.path.basename(path), blob.get('status') or {}))
archive.sort(key=lambda t: t[0])

stale_files = []
for path in sorted(glob.glob(os.path.join(LEDGER_DIR, '2026_wk*.parquet'))):
    build = pd.Timestamp(pd.read_parquet(path, columns=['build_ts'])['build_ts'].iloc[0]).tz_convert('UTC')
    before = [a for a in archive if a[0] <= build]
    if not before:
        print(f'  {os.path.basename(path)}: no archived snapshot before it')
        continue
    fetched, snap, status = before[-1]
    start = slate_start(fetched)
    stale = sorted(b for b, s in status.items() if isinstance(s, dict) and s.get('saved_at')
                   and _parse_time(s['saved_at']) < start)
    if stale:
        stale_files.append(os.path.basename(path))
        print(f'  STALE {os.path.basename(path)} <- {snap}: {", ".join(stale)}')
print(f'{len(stale_files)} ledger files with a stale market side:')
print('\n'.join(f"    '{f}'," for f in stale_files))
