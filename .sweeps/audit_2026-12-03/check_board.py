"""Whole-model audit 2026-12-03, step 3: internal consistency of the built week-13 boards (build_boards.py). Read-only.
Run from the repo root (E:\\NFLScholar)."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.transforms import score_projected_stats  # noqa: E402

HERE = Path(__file__).resolve().parent
WEEK = int(sys.argv[1]) if len(sys.argv) > 1 else 13
MODES = {'Full PPR': 'Full_PPR', 'Half-PPR': 'Half-PPR', 'Standard': 'Standard'}
boards = {m: pickle.load(open(HERE / f'board_{WEEK}_{f}.pkl', 'rb')) for m, f in MODES.items()}
df = boards['Full PPR']['df'].copy()
meta = boards['Full PPR']['meta']
STATS = ['passing_attempts', 'passing_completions', 'passing_yards', 'passing_tds', 'passing_interceptions',
         'rushing_attempts', 'rushing_yards', 'rushing_tds', 'targets', 'receptions', 'receiving_yards', 'receiving_tds']
num = lambda s: pd.to_numeric(s, errors='coerce')  # noqa: E731
key = ['Player', 'Pos', 'Team']
show = lambda d, cols: print(d[cols].to_string(index=False) if len(d) else '   none')  # noqa: E731

print(f'== board: {len(df)} rows; positions {df["Pos"].value_counts().to_dict()}')
print('== 1. duplicates')
print('   (Player, Team) repeated:', int(df.duplicated(['Player', 'Team']).sum()),
      '| player on 2+ teams:', int((df.groupby('Player')['Team'].nunique() > 1).sum()))

print('== 2. missing / negative / impossible values')
for c in STATS + ['Model Proj Pts']:
    v = num(df[c])
    if v.isna().any() or (v < 0).any():
        print(f'   {c}: NaN {int(v.isna().sum())}, negative {int((v < 0).sum())}')
bad = df[num(df['receptions']) > num(df['targets']) + 1e-9]
print('   receptions > targets:', len(bad)); show(bad.head(8), key + ['targets', 'receptions'])
bad = df[num(df['passing_completions']) > num(df['passing_attempts']) + 1e-9]
print('   completions > attempts:', len(bad)); show(bad.head(8), key + ['passing_attempts', 'passing_completions'])
ypc = num(df['receiving_yards']) / num(df['receptions'])
bad = df[(num(df['receptions']) >= 1) & ((ypc > 25) | (ypc < 3))]
print('   yards per catch outside 3-25 (1+ catches):', len(bad)); show(bad.head(8), key + ['receptions', 'receiving_yards'])
ypc = num(df['rushing_yards']) / num(df['rushing_attempts'])
bad = df[(num(df['rushing_attempts']) >= 2) & ((ypc > 9) | (ypc < 1.5))]
print('   yards per carry outside 1.5-9 (2+ carries):', len(bad)); show(bad.head(8), key + ['rushing_attempts', 'rushing_yards'])

print('== 3. points = the stat line scored (v2_points_from_stat_line)')
for mode, b in boards.items():
    d = b['df']
    scored = np.array([max(0.0, score_projected_stats(r, mode)) for r in d[STATS].fillna(0.0).to_dict('records')])
    gap = num(d['Model Proj Pts']).to_numpy() - scored
    off = d[np.abs(gap) > 0.051].assign(scored=scored[np.abs(gap) > 0.051], gap=gap[np.abs(gap) > 0.051])
    print(f'   {mode}: rows off by > 0.05: {len(off)} (max |gap| {np.abs(gap).max():.2f})')
    show(off.sort_values('gap', key=abs, ascending=False).head(8), key + ['Model Proj Pts', 'scored', 'gap', 'Injury Status'])

print('== 4. the three scoring modes: same stat lines, points differ by receptions only')
full = boards['Full PPR']['df'].set_index(key)
for mode in ('Half-PPR', 'Standard'):
    other = boards[mode]['df'].set_index(key)
    common = full.index.intersection(other.index)
    print(f'   {mode}: rows {len(other)} vs {len(full)}; only in one: {len(full.index.symmetric_difference(other.index))}')
    sdiff = (full.loc[common, STATS].apply(num) - other.loc[common, STATS].apply(num)).abs().max()
    print('   stat columns that differ (max abs):', {k: round(float(v), 3) for k, v in sdiff.items() if v > 1e-6} or 'none')
    mult = 0.5 if mode == 'Half-PPR' else 1.0
    exp = num(full.loc[common, 'Model Proj Pts']) - mult * num(full.loc[common, 'receptions'])
    g = (num(other.loc[common, 'Model Proj Pts']) - exp)
    print(f'   points vs Full minus {mult} x receptions: max |gap| {g.abs().max():.2f}, rows > 0.1: {int((g.abs() > 0.1).sum())}')

print('== 5. team totals: passing side vs receiving side')
d = df.copy()
for c in STATS:
    d[c] = num(d[c]).fillna(0.0)
t = d.groupby('Team').agg(pa=('passing_attempts', 'sum'), cmp=('passing_completions', 'sum'), py=('passing_yards', 'sum'),
                          ptd=('passing_tds', 'sum'), tg=('targets', 'sum'), rec=('receptions', 'sum'),
                          ry=('receiving_yards', 'sum'), rtd=('receiving_tds', 'sum'), ra=('rushing_attempts', 'sum'),
                          pts=('Model Proj Pts', 'sum'))
t = t[t['pa'] > 0]
for a, b, label in (('tg', 'pa', 'targets / pass attempts'), ('rec', 'cmp', 'receptions / completions'),
                    ('ry', 'py', 'receiving yards / passing yards'), ('rtd', 'ptd', 'receiving TDs / passing TDs')):
    r = t[a] / t[b]
    print(f'   {label}: median {r.median():.3f}, min {r.min():.3f} ({r.idxmin()}), max {r.max():.3f} ({r.idxmax()})')
print('   team pass attempts', t['pa'].round(1).describe()[['min', '50%', 'max']].to_dict(),
      '| rushing attempts', t['ra'].round(1).describe()[['min', '50%', 'max']].to_dict())
teams_no_qb = sorted(set(df['Team']) - set(t.index))
print('   teams with no projected pass attempts:', teams_no_qb)

print('== 6. QB1 per team (most projected attempts) and the QB rows with volume')
q = d[d['Pos'].eq('QB')].sort_values('passing_attempts', ascending=False)
q1 = q.groupby('Team').head(1).set_index('Team')
second = q.groupby('Team').nth(1).set_index('Team')
for team, r in q1.sort_index().iterrows():
    s = second.loc[team] if team in second.index else None
    extra = f"; next {s['Player']} {s['passing_attempts']:.1f} att" if s is not None and s['passing_attempts'] > 1 else ''
    src = r.get('QB1 Workload Source', '')
    print(f"   {team}: {r['Player']} {r['passing_attempts']:.1f} att {r['Model Proj Pts']:.1f} pts [{src}]{extra}")
print('   QB1 warnings:', (meta.get('source_contract') or {}).get('qb1_override_warnings'))
print('   selection required:', (meta.get('source_contract') or {}).get('qb1_selection_required_teams'))

print('== 7. injury handling')
st = df['Injury Status'].fillna('').astype(str)
avail = num(df['Availability'])
out = df[st.str.lower().isin(['out', 'ir', 'doubtful', 'suspended', 'pup'])]
print('   status counts:', st.replace('', '(none)').value_counts().to_dict())
o = out[(num(out['Model Proj Pts']) > 0.05) | (out[STATS].apply(num).fillna(0).abs().sum(axis=1) > 0.05)]
print('   Out/Doubtful/IR rows with points or stats left:', len(o)); show(o.head(10), key + ['Injury Status', 'Availability', 'Model Proj Pts'])
qq = df[st.str.lower().eq('questionable')]
print('   Questionable rows:'); show(qq, key + ['Availability', 'Workload If Active', 'Model Proj Pts', 'rushing_attempts', 'targets'])
z = df[(avail <= 0.0) & ~st.str.lower().isin(['out', 'ir', 'doubtful', 'suspended', 'pup'])]
print('   Availability 0 with no Out-type status:', len(z)); show(z.head(10), key + ['Injury Status', '_availability_source', 'Model Proj Pts'])

print('== 8. points by position, top of the board')
for pos, g in df.groupby('Pos'):
    v = num(g['Model Proj Pts']).sort_values(ascending=False)
    print(f'   {pos}: n {len(v)}, top {v.iloc[0]:.1f}, 12th {v.iloc[min(11, len(v) - 1)]:.1f}, 24th {v.iloc[min(23, len(v) - 1)]:.1f},'
          f' zero rows {int((v <= 0.05).sum())}')
