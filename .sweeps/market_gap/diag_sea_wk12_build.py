"""Capture the QB1 resolver's inputs and result for SEA in the 2026 week-12 build with the expiry flag on."""
import logging
import sys
sys.path.insert(0, r'E:\NFLScholar')
logging.disable(logging.WARNING)
import pandas as pd  # noqa: E402
import data.weekly_projections as wp  # noqa: E402

seen = {}
real = wp.resolve_inseason_qb1s


def spy(*a, **kw):
    out = real(*a, **kw)
    seen['kw'], seen['out'], seen['args'] = kw, out, a
    return out


wp.resolve_inseason_qb1s = spy
wp.build_weekly_projections.clear()
wp.build_weekly_projections(2026, 12, 'Full PPR', as_of_week=12, apply_injury=True,
                            features=frozenset(wp.DEFAULT_FEATURES) | {'v2_qb1_override_yields_to_newer_start'})
kw, out = seen['kw'], seen['out']
print('returning passed:', kw.get('returning') is not None)
print('unavailable has darnold:', any('Darnold' in str(x) for x in (kw.get('unavailable_players') or [])))
print('SEA by_team:', out['by_team'].get('SEA'))
print('SEA warnings:', [w for w in out['warnings'] if w.startswith('SEA')])
cur = seen['args'][0]
print(cur[cur[seen['args'][2]].astype(str).eq('SEA')][[seen['args'][1], seen['args'][2]]].to_string(index=False))
if kw.get('returning') is not None:
    k = wp.clean_name_exact(pd.Series(['Sam Darnold'])).iloc[0]
    r = kw['returning']
    print('prior', {t: v for (t, kk), v in r['prior_share'].items() if kk == k}, 'out weeks', [w for w, s in r['out_by_week'].items() if k in s])
    print('roster SEA', r['roster'][r['roster']['_team'].eq('SEA')].to_dict('records'))
