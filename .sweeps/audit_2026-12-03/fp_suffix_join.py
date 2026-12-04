"""FantasyPros suffix join (2026-12-04): which board players the ledger's new suffix-stripped tier gives a FantasyPros
number, on the latest week-13 board with a live FantasyPros weekly pull (4 calls). The pull is saved under data/cache/
(git-ignored: FantasyPros data never goes in this public repo) so a re-run can read it with --saved. Nothing is written to
the ledger. Run from the repo root."""
import glob
import logging
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.disable(logging.WARNING)
import pandas as pd  # noqa: E402

from data.prediction_ledger import build_ledger_frame  # noqa: E402
from data.utils import clean_name_exact, clean_name_for_merge  # noqa: E402

SAVED = Path(__file__).resolve().parents[2] / 'data' / 'cache' / 'fp_weekly_2026_wk13_suffix_check.csv'
if '--saved' in sys.argv:
    fp = pd.read_csv(SAVED)
else:
    from data.draft_sources import fetch_fantasypros_weekly_projections, get_fantasypros_api_key
    fp, meta = fetch_fantasypros_weekly_projections(get_fantasypros_api_key()[0], 2026, 13)
    assert not fp.empty, meta
    fp.to_csv(SAVED, index=False)

path = sorted(glob.glob('data/ledger/2026_wk13_*.parquet'))[-1]
board = pd.read_parquet(path)
model = board[[c for c in board.columns if not c.startswith('FP ')]]
frame = build_ledger_frame(2026, 13, model, fp_weekly=fp, scoring='Full PPR')
exact = clean_name_exact(frame['Player']).isin(set(clean_name_exact(fp['Player'])))
new = frame['FP Proj Pts PPR'].notna()
print(f'{os.path.basename(path)}: {len(frame)} rows; FantasyPros number on {int(exact.sum())} by exact name, '
      f'{int(new.sum())} with the suffix tier')
fp_by_loose = dict(zip(clean_name_for_merge(fp['Player']), fp['Player']))
gained = frame[new & ~exact]
gained = gained.assign(fp_name=clean_name_for_merge(gained['Player']).map(fp_by_loose))
print(gained[['Player', 'fp_name', 'Pos', 'Team', 'Model Proj Pts']]          # no FantasyPros numbers in the repo
      .sort_values('Model Proj Pts', ascending=False).to_string(index=False))
fp_pos = dict(zip(fp['Player'], fp['Pos']))
bad = gained[gained['fp_name'].map(fp_pos) != gained['Pos']]
print('position mismatches:', bad[['Player', 'Pos', 'fp_name']].to_dict('records') if len(bad) else 'none')
startable = {'QB': 24, 'RB': 40, 'WR': 55, 'TE': 20}
top = frame.groupby('Pos', group_keys=False).apply(lambda g: g.nlargest(startable.get(g.name, 0), 'Model Proj Pts'))
print(f"startable rows with a FantasyPros number: {int(top['FP Proj Pts PPR'].notna().sum())} of {len(top)} "
      f"(exact only: {int(top['Player'].isin(frame.loc[exact, 'Player']).sum())})")
print('startable still without one:', top.loc[top['FP Proj Pts PPR'].isna(), 'Player'].tolist())
