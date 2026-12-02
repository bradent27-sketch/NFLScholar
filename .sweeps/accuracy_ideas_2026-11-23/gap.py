"""Where the 2026 live gap to the market sits (pre-kickoff ledger rows, full market coverage, weeks 3-11)."""
import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
sys.path.insert(0, r'E:\NFLScholar')

f = pd.read_pickle(r'E:\NFLScholar\.sweeps\accuracy_ideas_2026-11-23\scored_2026.pkl')
f = f[f['pre_kickoff'] & f['week'].between(3, 17) & f['model_pts'].notna() & f['market_pts'].notna()].copy()
START_N = {'QB': 12, 'RB': 30, 'WR': 40, 'TE': 14}
f['start'] = False
for (w, pos), g in f.groupby(['week', 'Pos']):
    n = START_N.get(pos, 30)
    f.loc[g['model_pts'].nlargest(n).index, 'start'] = True
    f.loc[g['market_pts'].nlargest(n).index, 'start'] = True
s = f[f['start']].copy()
s['em'] = s['model_pts'] - s['actual_pts']
s['ek'] = s['market_pts'] - s['actual_pts']
s['dmse'] = s['em'] ** 2 - s['ek'] ** 2          # > 0 = the market did better on this row
tot = s['dmse'].sum()
print(f"START rows {len(s)}: model MSE {np.mean(s['em']**2):.2f}, market {np.mean(s['ek']**2):.2f}, gap {s['dmse'].mean():+.2f}")


def share(by, label):
    g = s.groupby(by).agg(n=('dmse', 'size'), gap_sum=('dmse', 'sum'), gap_mean=('dmse', 'mean'),
                          model_bias=('em', 'mean'), mkt_bias=('ek', 'mean'))
    g['share_of_gap'] = g['gap_sum'] / tot
    print(f"\n-- by {label}\n" + g.round(3).to_string())


share('Pos', 'position')
s['gapbin'] = pd.cut(s['model_pts'] - s['market_pts'], [-99, -3, -1.5, -0.5, 0.5, 1.5, 3, 99])
share('gapbin', 'model minus market (points)')
s['inj'] = s['Injury Status'].fillna('').astype(str).str.strip().replace('', 'none')
s['inj'] = np.where(s['inj'].str.lower().isin(['none', 'no current designation', 'healthy', 'nan']), 'none', s['inj'])
share('inj', 'injury status')
s['gms'] = pd.cut(pd.to_numeric(s['Games This Season'], errors='coerce'), [-1, 0, 2, 5, 20])
share('gms', 'games this season')

# stat-level: points-weighted squared error by stat, model vs market implied means
W = {'receptions': 1.0, 'receiving_yards': 0.1, 'receiving_tds': 6.0, 'rushing_yards': 0.1, 'rushing_tds': 6.0,
     'passing_yards': 0.04, 'passing_tds': 4.0}
MK = {'receptions': 'Mkt receptions', 'receiving_yards': 'Mkt receiving_yards', 'receiving_tds': 'Mkt receiving_tds',
      'rushing_yards': 'Mkt rushing_yards', 'rushing_tds': 'Mkt rushing_tds', 'passing_yards': 'Mkt passing_yards',
      'passing_tds': 'Mkt passing_tds'}
print("\n-- by stat (START rows where both sides have the stat), points-weighted MSE")
for stat, w in W.items():
    a = pd.to_numeric(s.get(f'actual_{stat}'), errors='coerce')
    m = pd.to_numeric(s[stat], errors='coerce')
    k = pd.to_numeric(s[MK[stat]], errors='coerce')
    ok = a.notna() & m.notna() & k.notna() & (k > 0)
    if ok.sum() < 30:
        continue
    em, ek = (m[ok] - a[ok]) * w, (k[ok] - a[ok]) * w
    print(f"  {stat:16s} n {ok.sum():4d}  model {np.mean(em**2):6.2f}  market {np.mean(ek**2):6.2f}  "
          f"gap {np.mean(em**2 - ek**2):+6.2f}  bias model {np.mean(em)/w:+6.2f} market {np.mean(ek)/w:+6.2f}")

# team level vs within-team split: every paired row (not only START), per team-week
t = f.groupby(['week', 'Team']).agg(m=('model_pts', 'sum'), k=('market_pts', 'sum'), a=('actual_pts', 'sum'),
                                    n=('model_pts', 'size'))
t = t[t['n'] >= 4]
print(f"\n-- team-week sums of paired players ({len(t)} team-weeks): RMSE model {np.sqrt(((t.m-t.a)**2).mean()):.2f}, "
      f"market {np.sqrt(((t.k-t.a)**2).mean()):.2f}; corr(model, actual) {t[['m','a']].corr().iloc[0,1]:.3f}, "
      f"corr(market, actual) {t[['k','a']].corr().iloc[0,1]:.3f}")
# within-team: rescale each side to the actual team sum, compare the remaining (share) error
f2 = f.merge(t[['m', 'k', 'a']].reset_index(), on=['week', 'Team'])
f2['m_sh'] = f2['model_pts'] / f2['m'] * f2['a']
f2['k_sh'] = f2['market_pts'] / f2['k'] * f2['a']
f2 = f2[f2['start']]
print(f"-- START rows with the team total fixed to the actual (share error only): model MSE {((f2.m_sh-f2.actual_pts)**2).mean():.2f}, "
      f"market {((f2.k_sh-f2.actual_pts)**2).mean():.2f}")
# and each side's own team total but the other's shares
f2['m_tot_k_sh'] = f2['market_pts'] / f2['k'] * f2['m']
print(f"-- model team totals with market shares: MSE {((f2.m_tot_k_sh-f2.actual_pts)**2).mean():.2f}; "
      f"model as is {((f2.model_pts-f2.actual_pts)**2).mean():.2f}; market as is {((f2.market_pts-f2.actual_pts)**2).mean():.2f}")
# rank agreement within team: how often market and model order teammates differently and who is right

pd.set_option('display.width', 220)
cols = ['week', 'Player', 'Pos', 'Team', 'Injury Status', 'Games This Season', 'Availability', 'model_pts', 'market_pts', 'actual_pts', 'targets', 'Mkt receptions', 'actual_targets']
big = s[(s['model_pts'] - s['market_pts']).abs() >= 3].sort_values('dmse', ascending=False)
print("\n-- 3+ point disagreements, largest market win first")
print(big[cols + ['dmse']].head(45).round(2).to_string(index=False))
lo = big[big['model_pts'] < big['market_pts']]
print(f"\nmodel lower by 3+: {len(lo)} rows; model closer {np.mean(lo.em.abs() < lo.ek.abs()):.2f}; "
      f"availability<1 {np.mean(pd.to_numeric(lo['Availability'], errors='coerce') < 0.99):.2f}")
