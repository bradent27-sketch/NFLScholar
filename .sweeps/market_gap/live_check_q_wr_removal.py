"""Live check for the 2026-12-02 removal of the Questionable WR cut (v2_questionable_workload + v2_questionable_stat_cut):
the 2026 week 13 board built with the old defaults (cut on) and the new ones (cut off), back to back. Prints every row whose
points move, with its injury status. Only Questionable WRs should move. Run from the repo root (E:\\NFLScholar)."""
import logging
import sys
sys.path.insert(0, r'E:\NFLScholar')
logging.disable(logging.WARNING)
import pandas as pd  # noqa: E402
import data.weekly_projections as wp  # noqa: E402

CUT = {'v2_questionable_workload', 'v2_questionable_stat_cut'}
NEW = frozenset(wp.DEFAULT_FEATURES)
OLD = NEW | CUT
assert not (CUT & NEW), 'the cut is still in DEFAULT_FEATURES'
WEEK = int(sys.argv[1]) if len(sys.argv) > 1 else 13

boards = {}
for name, feats in (('old', OLD), ('new', NEW)):
    wp.build_weekly_projections.clear()
    boards[name], _ = wp.build_weekly_projections(2026, WEEK, 'Full PPR', as_of_week=WEEK, apply_injury=True, features=feats)

k = ['Player', 'Pos', 'Team']
cols = ['Model Proj Pts', 'receiving_yards', 'receptions']
m = boards['old'][k + cols].merge(boards['new'][k + cols], on=k, suffixes=('_old', '_new'), how='outer', indicator=True)
assert m['_merge'].eq('both').all(), f"rows differ between the boards: {m.loc[~m['_merge'].eq('both'), k].values.tolist()}"
m['d'] = pd.to_numeric(m['Model Proj Pts_new']) - pd.to_numeric(m['Model Proj Pts_old'])
moved = m[m['d'].abs() > 0.005].sort_values('d', ascending=False)
status = boards['new'].set_index(k).get('Injury Status')
print(f'week {WEEK}: {len(m)} rows; points moved on {len(moved)}')
for _, r in moved.iterrows():
    s = status.get(tuple(r[k])) if status is not None else '?'
    print(f"  {r['Player']:<24} {r['Pos']} {r['Team']:<4} {str(s):<14} {r['Model Proj Pts_old']:6.2f} -> "
          f"{r['Model Proj Pts_new']:6.2f} ({r['d']:+.2f})  rec yds {r['receiving_yards_old']:.1f} -> {r['receiving_yards_new']:.1f}")
print('positions moved:', moved['Pos'].value_counts().to_dict())
