"""Is the Questionable WR cut worth having? (user 2026-12-01: "i wonder if the cases in which it helps are if the receiver
doesn't play or if they do play and get reinjured...generally we should be assuming health"). Run from the repo root.

Panel: scripts/study_questionable_wr_rb.panel() - harness base boards 2022-2025 weeks 3-17 + the 2026 live ledger, the shipped
cut undone (pre_pts), official Friday Questionable tag (2026 live: the FantasyPros tag the board read), PLAYED rows only.
factor = actual / pre-cut projection relative to untagged WRs who played, same season (1.00 = produced like a healthy WR).

1. Who is in the fit: did-not-play rows are excluded by construction; count them anyway.
2. Split the played Q WRs: left early (offence share under half of expected; 2022-2025 only, the live board has no expected
   share), missed the next game (aggravated injury), and clean (neither).
3. In the clean games: volume (snap share against expected) vs production per snap.
4. Worth having: held out by season, START Q WRs, points MSE for no cut, the shipped 0.83, and a factor refit on the other
   seasons; the same on clean rows only, to show what the cut does where health is not in doubt."""
import os
import sys

sys.path.insert(0, r'E:\NFLScholar')
sys.path.insert(0, r'E:\NFLScholar\scripts')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import study_questionable_wr_rb as st  # noqa: E402

OUT = os.path.join('.sweeps', 'market_gap', 'q_wr_cut.txt')
pd.set_option('display.width', 200)
p = st.panel()
w = p[p['Pos'] == 'WR'].copy()
w['exp'] = pd.to_numeric(w['Expected Snap Share'], errors='coerce')
base = w[w['status'] == 'unlisted']
q = w[np.where(w['season'] == st.LIVE, w['tag_live'].fillna(False).astype(bool), w['q'])]   # the tag the board keys on
lines = [__doc__.split('\n\n')[0], '']

# 1. the did-not-play side: panel() keeps players with an offensive snap only
lines.append(f'Played rows in the fit: {len(q):,} Q WRs ({int(q["start"].sum())} START); untagged {len(base):,}. '
             'Did-not-play rows are not in the fit or in any scoring (the harness and the ledger score players who played).')

# 2. the split
hist = q[q['season'] < st.LIVE]
hb = base[base['season'] < st.LIVE]
groups = [
    ('all played, 2022-2025', hist, hb),
    ('left early (under half of expected snaps)', hist[hist['early_exit'] == 1], hb[hb['early_exit'] != 1]),
    ('full game', hist[hist['early_exit'] == 0], hb[hb['early_exit'] != 1]),
    ('missed the next game', hist[hist['next_missed'] == 1], hb[hb['next_missed'] != 1]),
    ('played the next game', hist[hist['next_missed'] == 0], hb[hb['next_missed'] != 1]),
    ('clean: full game and played the next', hist[(hist['early_exit'] == 0) & (hist['next_missed'] == 0)],
     hb[(hb['early_exit'] != 1) & (hb['next_missed'] != 1)]),
    ('2026 live, all played (FantasyPros tag)', q[q['season'] == st.LIVE], base[base['season'] == st.LIVE]),
    ('2026 live, played the next game', q[(q['season'] == st.LIVE) & (q['next_missed'] == 0)],
     base[(base['season'] == st.LIVE) & (base['next_missed'] != 1)]),
]
rows = []
total_short = (hist['pre_pts'].sum() * (1 - st.rel_factor(hist, hb, 'actual_pts', 'pre_pts')))
for label, g, b in groups:
    s = g[g['start']]
    f_all = st.rel_factor(g, b, 'actual_pts', 'pre_pts')
    short = g['pre_pts'].sum() * (1 - f_all) if g['season'].max() < st.LIVE else np.nan
    rows.append({'Q WRs who played': label, 'rows': len(g), 'START rows': len(s), 'factor': f_all,
                 'factor START': st.rel_factor(s, b[b['start']], 'actual_pts', 'pre_pts'),
                 'share of the shortfall': short / total_short if label != 'all played, 2022-2025' else 1.0})
lines += ['', '== WHERE THE SHORTFALL IS (factor 1.00 = like a healthy WR at that projection)',
          pd.DataFrame(rows).round(3).to_string(index=False)]
lines.append(f"early-exit rate: Q {hist['early_exit'].mean():.3f} vs untagged {hb['early_exit'].mean():.3f}; "
             f"next game missed: Q {hist['next_missed'].mean():.3f} vs untagged {hb['next_missed'].mean():.3f}")

# 3. the clean games: volume vs per-snap production
c = hist[(hist['early_exit'] == 0) & (hist['next_missed'] == 0)]
cb = hb[(hb['early_exit'] == 0) & (hb['next_missed'] == 0)]
snap_rel = (c['offense_pct'] / c['exp']).median() / (cb['offense_pct'] / cb['exp']).median()
c, cb = c.assign(pps=c['pre_pts'] * c['offense_pct'] / c['exp']), cb.assign(pps=cb['pre_pts'] * cb['offense_pct'] / cb['exp'])
per_snap = st.rel_factor(c, cb, 'actual_pts', 'pps')
lines.append(f'\n== CLEAN GAMES: snap share against expected, Q relative to untagged (median) {snap_rel:.3f}; '
             f'points per expected-adjusted snap {per_snap:.3f}')
for stat in ('targets', 'receptions', 'receiving_yards', 'receiving_tds'):
    lines.append(f"   {stat}: {st.rel_factor(c, cb, f'actual_{stat}', f'pre_{stat}'):.3f}")

# 4. worth having: held out by season, START Q WRs
def mse(g, f):
    return float(((g['actual_pts'] - f * g['pre_pts']) ** 2).mean())


res = []
for label, sel in (('START, all played', lambda d: d['start']),
                   ('START, clean games only', lambda d: d['start'] & (d['early_exit'] == 0) & (d['next_missed'] == 0))):
    qq = q[sel(q)] if 'clean' not in label else q[sel(q) & (q['season'] < st.LIVE)]
    for s in sorted(qq['season'].unique()):
        tr, te = qq[qq['season'] != s], qq[qq['season'] == s]
        f_ho = st.ls(tr['actual_pts'], tr['pre_pts'])
        res.append({'rows': label, 'season': s, 'n': len(te), 'no cut': mse(te, 1.0), 'shipped 0.83': mse(te, st.CUT),
                    'refit held out': mse(te, f_ho), 'refit factor': f_ho})
r = pd.DataFrame(res)
lines += ['\n== WORTH HAVING? held out by season, points MSE on Questionable START WRs who played', r.round(3).to_string(index=False)]
for label, g in r.groupby('rows', sort=False):
    n = g['n']
    pooled = {k: float((g[k] * n).sum() / n.sum()) for k in ('no cut', 'shipped 0.83', 'refit held out')}
    better = int((g['shipped 0.83'] < g['no cut']).sum())
    lines.append(f"{label}: pooled MSE no cut {pooled['no cut']:.2f}, 0.83 {pooled['shipped 0.83']:.2f}, held-out refit "
                 f"{pooled['refit held out']:.2f}; 0.83 better than no cut in {better} of {len(g)} seasons")
text = '\n'.join(lines)
print(text)
open(OUT, 'w', encoding='utf-8').write(text + '\n')
