"""Audit fix 3 (2026-12-04): which archived weekly snapshots read a saved book file written before that slate began
(data.odds_weekly.slate_start at the pull's own time - the rule fetch_weekly_props now applies). Read-only. Run from the
repo root (E:\\NFLScholar).

    python .sweeps/audit_2026-12-03/fix3_stale_payloads.py [first_week]
"""
import functools
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.odds_weekly import PROPS_ARCHIVE_DIR, _parse_time, slate_start  # noqa: E402

FIRST = int(sys.argv[1]) if len(sys.argv) > 1 else 1
boundary = functools.lru_cache(maxsize=None)(slate_start)
rows = []
for path in sorted(Path(PROPS_ARCHIVE_DIR).glob('2026_wk*.json')):
    week = int(path.name.split('_wk')[1][:2])
    if week < FIRST or path.stat().st_size < 10_000:      # the 1 KB files are empty pulls
        continue
    try:
        blob = json.loads(path.read_text(encoding='utf-8'))
    except json.JSONDecodeError as exc:
        print(f'  UNREADABLE {path.name}: {exc}')
        continue
    fetched = _parse_time(blob.get('fetched_at'))
    start = boundary(fetched)
    for book, s in (blob.get('status') or {}).items():
        if not isinstance(s, dict) or not s.get('saved_at'):
            continue
        saved = _parse_time(s['saved_at'])
        rows.append((path.name, book, s.get('rows', 0), saved, start is not None and saved < start,
                     (fetched - saved).total_seconds() / 3600))
stale = [r for r in rows if r[4]]
print(f'snapshots from week {FIRST}: {len({r[0] for r in rows})} with a saved book file; {len(stale)} book-reads stale '
      f'({len({r[0] for r in stale})} snapshots)')
for name, book, n, saved, is_stale, age in rows:
    print(f"  {name}  {book:<11} rows {n:>5}  saved {saved:%Y-%m-%d %H:%M}Z  age {age:>5.0f}h  {'STALE' if is_stale else 'ok'}")
