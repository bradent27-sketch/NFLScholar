"""Board identity check for the flag retirement (2026-11-03): build the DEFAULT boards for a fixed scenario list and save them,
or compare two saved runs exactly.

  python .sweeps/board_identity.py build <tag> [scenario-index ...]   -> .sweeps/identity/<tag>/<n>.pkl
  python .sweeps/board_identity.py compare <tagA> <tagB>              -> exit 1 when any board or explanation differs

Removing the branches of flags that are off must change no projection: every column of every row, and the explanation payloads.
Historical scenarios use the harness' base feature set (DEFAULT + the injury / reserve replay switches); live ones the plain default.
"""
import hashlib
import logging
import os
import pickle
import sys
import time

logging.disable(logging.WARNING)
os.chdir('E:/NFLScholar')
sys.path.insert(0, 'E:/NFLScholar')
import numpy as np
import pandas as pd

SCENARIOS = [
    # (label, year, week, historical)
    ('h2022w1', 2022, 1, True), ('h2022w2', 2022, 2, True), ('h2022w5', 2022, 5, True),
    ('h2023w3', 2023, 3, True), ('h2023w9', 2023, 9, True), ('h2024w1', 2024, 1, True),
    ('h2024w12', 2024, 12, True), ('h2025w2', 2025, 2, True), ('h2025w6', 2025, 6, True), ('h2025w15', 2025, 15, True),
    ('l2026w2', 2026, 2, False), ('l2026w5', 2026, 5, False), ('l2026w9', 2026, 9, False),
    # added 2026-11-03 for the cold-start retirements: the live week-1 board and a historical week 1 with the Ourlads charts
    ('l2026w1', 2026, 1, False), ('h2025w1o', 2025, 1, True, ('v2_historical_ourlads',)),
]
OUT = '.sweeps/identity'


IGNORE_KEYS = {k for k in os.environ.get('IDENTITY_IGNORE_KEYS', '').split(',') if k}   # keys a retirement removed on purpose


def _strip(o):
    """``o`` without the IGNORE_KEYS anywhere in nested dicts (a no-op when the list is empty)."""
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k not in IGNORE_KEYS}
    if isinstance(o, (list, tuple)):
        return type(o)(_strip(v) for v in o)
    return o


def _digest(obj):
    return hashlib.sha256(repr(_strip(obj)).encode('utf-8')).hexdigest()


def _norm(v):
    """A comparable form of a cell: every missing value is None, everything else its repr."""
    try:
        if pd.isna(v) is True:
            return None
    except (TypeError, ValueError):
        pass
    return repr(v)


def build(tag, picks):
    import importlib
    wp = importlib.import_module(os.environ.get('WP_MODULE', 'data.weekly_projections'))
    os.makedirs(f'{OUT}/{tag}', exist_ok=True)
    for i, (label, year, week, hist, *extra) in enumerate(SCENARIOS):
        if picks and i not in picks:
            continue
        t0 = time.time()
        feats = frozenset(wp.DEFAULT_FEATURES | ({'v2_historical_injury_replay', 'v2_historical_reserve_replay'} if hist else set())
                          | set(extra[0] if extra else ()))
        wp.build_weekly_projections.clear()
        board, meta = wp.build_weekly_projections(year, week, 'Full PPR', as_of_week=week, apply_injury=not hist, features=feats)
        expl = meta.get('explanations', {}) if isinstance(meta, dict) else {}
        payload = {'board': board.reset_index(drop=True),
                   'expl': {k: _digest(sorted(v.items(), key=lambda kv: str(kv[0])) if isinstance(v, dict) else v) for k, v in expl.items()},
                   'meta_keys': sorted(map(str, meta.keys())) if isinstance(meta, dict) else None}
        with open(f'{OUT}/{tag}/{i:02d}_{label}.pkl', 'wb') as f:
            pickle.dump(payload, f)
        print(f'{label}: {len(board)} rows, {len(expl)} explanations, {time.time() - t0:.0f}s', flush=True)


def compare(a, b):
    bad = 0
    names = sorted(os.listdir(f'{OUT}/{b}'))      # the scenarios built for the second tag (a subset is fine)
    for n in names:
        pa = f'{OUT}/{a}/{n}'
        pb = f'{OUT}/{b}/{n}'
        if not os.path.exists(pa):
            print(n, 'MISSING in', a)
            bad += 1
            continue
        A, B = pickle.load(open(pa, 'rb')), pickle.load(open(pb, 'rb'))
        ba, bb = A['board'], B['board']
        problems = []
        if list(ba.columns) != list(bb.columns):
            problems.append(f'columns differ: {sorted(set(ba.columns) ^ set(bb.columns))[:8]}')
        elif ba.shape != bb.shape:
            problems.append(f'shape {ba.shape} vs {bb.shape}')
        else:
            for c in ba.columns:
                x, y = ba[c], bb[c]
                if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                    same = (x.to_numpy(dtype=float) == y.to_numpy(dtype=float)) | (x.isna().to_numpy() & y.isna().to_numpy())
                else:
                    same = np.array([_norm(u) == _norm(v) for u, v in zip(x.tolist(), y.tolist())], dtype=bool)
                if not same.all():
                    d = np.nan
                    if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
                        d = float(np.nanmax(np.abs(x.to_numpy(dtype=float) - y.to_numpy(dtype=float))))
                    problems.append(f'{c}: {int((~same).sum())} rows differ (max abs {d:.6g})')
        if A['expl'] != B['expl'] and not os.environ.get('IDENTITY_SKIP_EXPL'):
            keys = set(A['expl']) | set(B['expl'])
            nd = sum(1 for k in keys if A['expl'].get(k) != B['expl'].get(k))
            problems.append(f'explanations: {nd} of {len(keys)} differ')
        if A['meta_keys'] != B['meta_keys']:
            problems.append(f"meta keys {A['meta_keys']} vs {B['meta_keys']}")
        print(n, 'IDENTICAL' if not problems else 'DIFFERENT: ' + '; '.join(problems[:6]))
        bad += bool(problems)
    print('RESULT', 'all identical' if not bad else f'{bad} scenario(s) differ')
    return bad


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'build':
        build(sys.argv[2], {int(x) for x in sys.argv[3:]})
    else:
        sys.exit(1 if compare(sys.argv[2], sys.argv[3]) else 0)
