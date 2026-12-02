"""NFL Scholar for a UI look only (2026-10-23): the real app with ledger recording switched off in memory, so a board built
here for a screenshot never writes a file to data/ledger. Nothing on disk is changed."""
import os
import runpy
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import data.prediction_ledger as _ledger  # noqa: E402

_ledger.record_board = lambda *args, **kwargs: None
import ui.tabs.rankings as _rankings  # noqa: E402

_rankings.record_board = lambda *args, **kwargs: None
# Boards built here are kept apart from the real app's saved boards (ui/board_pin.py), so the real app never shows a board
# that this copy built and did not record.
import ui.board_pin as _board_pin  # noqa: E402

_board_pin.CACHE_DIR = os.path.join(ROOT, '.sweeps', 'board_cache_no_ledger')
runpy.run_path(os.path.join(ROOT, 'app.py'), run_name='__main__')
