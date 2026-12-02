"""Smoke build before the audit harness (2026-10-26): one team-week with v2_share_prior_shrink, v2_partial_game_role_carry and
v2_share_recency on, against the default; exits 1 on an error or when nothing moved."""
import logging, os, sys
sys.path.insert(0, r'E:\NFLScholar'); os.chdir(r'E:\NFLScholar'); logging.disable(logging.WARNING)
import numpy as np
from data.weekly_projections import DEFAULT_FEATURES, build_weekly_projections
base_feats = frozenset(DEFAULT_FEATURES | {'v2_historical_injury_replay', 'v2_historical_reserve_replay'})
out = {}
for label, extra in (('base', set()), ('all3', {'v2_share_prior_shrink', 'v2_partial_game_role_carry', 'v2_share_recency'})):
    build_weekly_projections.clear()
    board, _ = build_weekly_projections(2025, 6, 'Full PPR', as_of_week=6, apply_injury=False, features=frozenset(base_feats | extra))
    out[label] = board.set_index(['Player', 'Pos', 'Team'])['Model Proj Pts']
m = out['base'].to_frame('base').join(out['all3'].rename('all3'), how='inner')
moved = (m['all3'] - m['base']).abs() > 0.05
print(f'rows {len(m)}, moved {int(moved.sum())}, mean change {float((m.all3 - m.base).mean()):+.3f}')
print(m[moved].assign(d=m.all3 - m.base).sort_values('d').head(8).to_string())
print(m[moved].assign(d=m.all3 - m.base).sort_values('d').tail(8).to_string())
sys.exit(0 if moved.sum() > 0 else 1)
