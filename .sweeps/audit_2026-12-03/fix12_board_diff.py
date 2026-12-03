"""Audit fixes 1-2 (2026-12-03): what the team-code and silent-game identity fixes move on the live week-13 board.
Builds the Full PPR board with the old code (HEAD's _team_key and silent_game_rows patched back in) or the new code, one per
process, back to back, then compares. Run from the repo root (E:\\NFLScholar).

  python .sweeps/audit_2026-12-03/fix12_board_diff.py build old|new <out_dir>
  python .sweeps/audit_2026-12-03/fix12_board_diff.py compare <out_dir>
"""
import logging
import pickle
import subprocess
import sys
import time
import types
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
logging.disable(logging.WARNING)
YEAR, WEEK, SCORING = 2026, 13, 'Full PPR'
KEY = ['Player', 'Pos', 'Team']


def _old_module(path):
    """HEAD's version of a module, loaded under a throwaway name (the working tree has the fix)."""
    mod = types.ModuleType('old_' + Path(path).stem)
    mod.__file__ = str(Path(path).resolve())   # the module reads its own path (sibling CSVs)
    exec(subprocess.check_output(['git', 'show', f'HEAD:{path}'], text=True), mod.__dict__)
    return mod


if sys.argv[1] == 'build':
    arm, out = sys.argv[2], Path(sys.argv[3])
    if arm == 'old':
        import data.availability_overrides as ao
        import data.silent_games as sg
        ao._team_key = _old_module('data/availability_overrides.py')._team_key
        sg.silent_game_rows = _old_module('data/silent_games.py').silent_game_rows
    from data.weekly_projections import build_weekly_projections
    from ui.board_session import board_inputs
    t = time.time()
    df, meta = build_weekly_projections(YEAR, WEEK, SCORING, availability_fingerprint=board_inputs(YEAR, WEEK)[0])
    warn = (meta.get('source_contract') or {}).get('availability', {})
    with open(out / f'fix12_{arm}.pkl', 'wb') as fh:
        pickle.dump({'df': df, 'availability': warn}, fh)
    print(f'{arm}: {len(df)} rows, {time.time() - t:.0f} s', flush=True)
else:
    out = Path(sys.argv[2])
    a = pickle.load(open(out / 'fix12_old.pkl', 'rb'))
    b = pickle.load(open(out / 'fix12_new.pkl', 'rb'))
    for arm, d in (('old', a), ('new', b)):
        w = [x for x in (d['availability'].get('warnings') or []) if 'ignored' in str(x)]
        print(f'{arm}: availability warnings (tag ignored): {len(w)}')
        for x in w[:60]:
            print('   ', x)
    x = a['df'].set_index(KEY)
    z = b['df'].set_index(KEY)
    print('rows only in old:', len(x.index.difference(z.index)), '| only in new:', len(z.index.difference(x.index)))
    common = x.index.intersection(z.index)
    pts = pd.to_numeric(z.loc[common, 'Model Proj Pts'], errors='coerce') - pd.to_numeric(x.loc[common, 'Model Proj Pts'], errors='coerce')
    status_changed = x.loc[common, 'Injury Status'].astype(str).ne(z.loc[common, 'Injury Status'].astype(str))
    moved = (pts.abs() > 0.05) | status_changed
    print(f'rows moved > 0.05 pts or status changed: {int(moved.sum())}; by team:',
          moved[moved].index.get_level_values('Team').value_counts().to_dict())
    t = pd.DataFrame({'old pts': x.loc[common, 'Model Proj Pts'], 'new pts': z.loc[common, 'Model Proj Pts'], 'delta': pts,
                      'old status': x.loc[common, 'Injury Status'], 'new status': z.loc[common, 'Injury Status']})[moved]
    print(t.sort_values('delta', key=abs, ascending=False).round(2).to_string())
