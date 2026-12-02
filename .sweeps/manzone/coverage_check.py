"""Idea 9 step 1: which seasons of nflverse participation carry man/zone coverage, and how complete is it on pass plays."""
import sys
import nflreadpy
import pandas as pd

for year in range(2016, 2026):
    try:
        p = nflreadpy.load_participation(seasons=[year]).to_pandas()
    except Exception as err:  # report and continue: this is a coverage census, not a pipeline
        print(year, 'load failed:', type(err).__name__, str(err)[:120]); continue
    cols = [c for c in p.columns if 'man_zone' in c or 'coverage' in c]
    line = f'{year}: {len(p):,} plays, columns {cols}'
    for c in cols:
        s = p[c]
        filled = s.notna() & s.astype(str).str.strip().ne('')
        line += f' | {c} filled {filled.mean():.1%}, values {sorted(s[filled].astype(str).unique())[:6]}'
    print(line)
    sys.stdout.flush()
