"""Live check for v2_qb1_override_yields_to_newer_start: the 2026 week 10-13 boards with DEFAULT_FEATURES and with the flag
added, back to back. Prints each team whose board QB1 (most projected attempts) changes, the QB1 warnings the flag adds, and
how many rows moved. Run from the repo root (E:\\NFLScholar)."""
import logging
import sys
sys.path.insert(0, r'E:\NFLScholar')
logging.disable(logging.WARNING)
import pandas as pd  # noqa: E402
import data.weekly_projections as wp  # noqa: E402

FLAG = 'v2_qb1_override_yields_to_newer_start'
OFF = frozenset(wp.DEFAULT_FEATURES) - {FLAG}
ON = OFF | {FLAG}
assert FLAG in wp.DEFAULT_FEATURES


def qb1(board):
    q = board[board['Pos'].astype(str).eq('QB')].copy()
    q['att'] = pd.to_numeric(q['passing_attempts'], errors='coerce').fillna(0.0)
    q = q[q['att'] > 0].sort_values('att')
    return q.groupby(q['Team'].astype(str))[['Player', 'att', 'Model Proj Pts']].last()


for week in (10, 11, 12, 13):
    out = {}
    for name, feats in (('off', OFF), ('on', ON)):
        wp.build_weekly_projections.clear()
        b, contract = wp.build_weekly_projections(2026, week, 'Full PPR', as_of_week=week, apply_injury=True, features=feats)
        out[name] = (b, set((contract or {}).get('qb1_override_warnings', [])))
    (b0, w0), (b1, w1) = out['off'], out['on']
    q0, q1 = qb1(b0), qb1(b1)
    teams = sorted(set(q0.index) | set(q1.index))
    print(f'\nweek {week}: board QB1 changes')
    for t in teams:
        a = q0.loc[t] if t in q0.index else None
        z = q1.loc[t] if t in q1.index else None
        if a is None or z is None or a['Player'] != z['Player']:
            fmt = lambda r: 'none' if r is None else f"{r['Player']} ({r['att']:.1f} att, {r['Model Proj Pts']:.1f} pts)"  # noqa: E731
            print(f'  {t}: {fmt(a)} -> {fmt(z)}')
    for msg in sorted(w1 - w0):
        print(f'  + warning: {msg}')
    k = ['Player', 'Pos', 'Team']
    m = b0[k + ['Model Proj Pts']].merge(b1[k + ['Model Proj Pts']], on=k, suffixes=('_off', '_on'))
    d = pd.to_numeric(m['Model Proj Pts_on']) - pd.to_numeric(m['Model Proj Pts_off'])
    print(f'  rows {len(b0)} / {len(b1)}; points moved on {int((d.abs() > 0.05).sum())} rows, '
          f'teams {sorted(set(m.loc[d.abs() > 0.05, "Team"].astype(str)))}')
