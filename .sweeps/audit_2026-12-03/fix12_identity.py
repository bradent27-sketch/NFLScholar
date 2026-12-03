"""Audit fixes 1-2 (2026-12-03): do they move historical (backtest) boards? board_identity.py's build for the old code (HEAD's
_team_key and silent_game_rows patched back in) or the new code. Compare with board_identity.py compare fix12_old fix12_new.
Run from the repo root (E:\\NFLScholar).

  python .sweeps/audit_2026-12-03/fix12_identity.py old|new <scenario-index ...>
"""
import subprocess
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # .sweeps, for board_identity
import board_identity  # noqa: E402  (chdirs to the repo root)


def _old_module(path):
    mod = types.ModuleType('old_' + Path(path).stem)
    mod.__file__ = str(Path(path).resolve())   # the module reads its own path (sibling CSVs)
    exec(subprocess.check_output(['git', 'show', f'HEAD:{path}'], text=True), mod.__dict__)
    return mod


arm = sys.argv[1]
if arm == 'old':
    import data.availability_overrides as ao
    import data.silent_games as sg
    ao._team_key = _old_module('data/availability_overrides.py')._team_key
    sg.silent_game_rows = _old_module('data/silent_games.py').silent_game_rows
board_identity.build(f'fix12_{arm}', {int(x) for x in sys.argv[2:]})
