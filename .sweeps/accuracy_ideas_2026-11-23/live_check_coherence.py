"""Ship check for v2_receiving_yards_coherence: the live 2026 week 12 and 13 boards, the 88-flag set and the 89-flag set back to
back (odds drift between builds otherwise). Only RB/WR/TE receiving yards and the points scored from them should move."""
import logging
import sys
sys.path.insert(0, r'E:\NFLScholar')
logging.disable(logging.WARNING)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import data.weekly_projections as wp  # noqa: E402

NEW = frozenset(wp.DEFAULT_FEATURES)
OLD = NEW - {'v2_receiving_yards_coherence'}
assert len(NEW) == 89 and len(OLD) == 88
keys = ['Player', 'Pos', 'Team']
for week in (12, 13):
    boards = []
    for feats in (OLD, NEW):
        wp.build_weekly_projections.clear()
        b, _ = wp.build_weekly_projections(2026, week, 'Full PPR', as_of_week=week, apply_injury=True, features=feats)
        boards.append(b.set_index(keys).sort_index())
    old, new = boards
    if not old.index.equals(new.index):
        raise SystemExit(f'week {week}: the two boards list different players')
    changed = []
    for c in old.columns:
        a, z = old[c], new[c]
        an, zn = pd.to_numeric(a, errors='coerce'), pd.to_numeric(z, errors='coerce')
        num = an.notna().sum() == a.notna().sum() and zn.notna().sum() == z.notna().sum()
        # a blank on both sides is equal (pandas keeps NaN through astype(str), and NaN != NaN)
        diff = (~np.isclose(an, zn, atol=1e-9, equal_nan=True) if num
                else ~((a.astype(object) == z.astype(object)) | (a.isna() & z.isna())))
        if diff.any():
            pos = sorted(set(old.index[diff].get_level_values('Pos')))
            changed.append(f'{c} ({int(diff.sum())} rows: {"/".join(pos)})')
    print(f'week {week}: {len(old)} rows; columns that differ: {changed}')
    d = (pd.to_numeric(new['Model Proj Pts']) - pd.to_numeric(old['Model Proj Pts']))
    f = pd.to_numeric(new['receiving_yards']) / pd.to_numeric(old['receiving_yards']).replace(0, np.nan)
    print(f'  points moved: {int((d.abs() > 0.05).sum())} rows, range {d.min():+.2f} .. {d.max():+.2f}; '
          f'receiving-yard factors {f.min():.3f} .. {f.max():.3f}')
    top = d.abs().sort_values(ascending=False).head(5).index
    print(pd.DataFrame({'old pts': old.loc[top, 'Model Proj Pts'], 'new pts': new.loc[top, 'Model Proj Pts'],
                        'old rec yds': old.loc[top, 'receiving_yards'], 'new rec yds': new.loc[top, 'receiving_yards']})
          .round(2).to_string())
