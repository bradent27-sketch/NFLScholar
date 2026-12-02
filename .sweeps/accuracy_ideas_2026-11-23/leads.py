"""First reads for the 2026-11-23 accuracy brainstorm: first-read share, schedule faced, depth-aware efficiency.
Residual = actual - the deep-audit panel's projection (2026-10-28 model). One linear term, fit on the other seasons,
scored on the held-out season (START pool: top-N by projection per position-week, played rows, weeks 3-17)."""
import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd

sys.path.insert(0, r'E:\NFLScholar')
from data.utils import clean_name_exact  # noqa: E402

CACHE = r'E:\NFLScholar\data\cache'
START_N = {'QB': 12, 'RB': 30, 'WR': 40, 'TE': 14}

P = pd.read_parquet(r'E:\NFLScholar\.sweeps\deep_audit\panel.parquet')
P = P[P['week'].between(1, 17)].copy()
P['res_pts'] = P['y_points'] - P['p_points']
# START pool by projection, per position-week
P['start'] = False
for (y, w, pos), g in P.groupby(['year', 'week', 'pos']):
    P.loc[g['p_points'].nlargest(START_N.get(pos, 30)).index, 'start'] = True


def held_out(df, feat, res, label, min_rows=50):
    """Leave-one-season-out slope of res on feat (no intercept), MSE change on the held-out season."""
    d = df[[feat, res, 'year']].dropna()
    d = d[np.isfinite(d[feat])]
    out = []
    for yr in sorted(d['year'].unique()):
        tr, te = d[d['year'] != yr], d[d['year'] == yr]
        if len(te) < min_rows or (tr[feat] ** 2).sum() == 0:
            continue
        b = (tr[feat] * tr[res]).sum() / (tr[feat] ** 2).sum()
        b_in = (te[feat] * te[res]).sum() / (te[feat] ** 2).sum() if (te[feat] ** 2).sum() else np.nan
        base = (te[res] ** 2).mean()
        new = ((te[res] - b * te[feat]) ** 2).mean()
        out.append((int(yr), len(te), b, b_in, 100 * (new - base) / base))
    t = pd.DataFrame(out, columns=['year', 'n', 'slope_train', 'slope_own', 'mse_pct'])
    better = int((t['mse_pct'] < 0).sum())
    pooled = np.average(t['mse_pct'], weights=t['n']) if len(t) else np.nan
    print(f"\n{label}: held-out MSE {pooled:+.2f}% ({better}/{len(t)} seasons better)")
    print(t.round(4).to_string(index=False))
    return t


# ---------------------------------------------------------------- R1 first-read share (FTN 2022+)
def first_read_table(year):
    import nflreadpy as n
    ftn = n.load_ftn_charting(seasons=[year]).to_pandas()
    ftn = ftn[['nflverse_game_id', 'nflverse_play_id', 'read_thrown']].rename(
        columns={'nflverse_game_id': 'game_id', 'nflverse_play_id': 'play_id'})
    pbp = pd.read_parquet(f'{CACHE}/pbp_{year}.parquet',
                          columns=['game_id', 'play_id', 'week', 'season_type', 'posteam', 'pass_attempt', 'sack',
                                   'receiver_player_id'])
    pbp = pbp[(pbp['season_type'] == 'REG') & (pbp['pass_attempt'] == 1) & (pbp['sack'] != 1)]
    ftn['play_id'] = pd.to_numeric(ftn['play_id'], errors='coerce')
    pbp['play_id'] = pd.to_numeric(pbp['play_id'], errors='coerce')
    m = pbp.merge(ftn, on=['game_id', 'play_id'], how='inner')
    m = m[m['receiver_player_id'].notna()]
    m['fr'] = m['read_thrown'].astype(str).str.strip().eq('1')
    pg = m.groupby(['week', 'posteam', 'receiver_player_id']).agg(tgt=('fr', 'size'), fr=('fr', 'sum')).reset_index()
    tg = m.groupby(['week', 'posteam']).agg(team_tgt=('fr', 'size'), team_fr=('fr', 'sum')).reset_index()
    pg = pg.merge(tg, on=['week', 'posteam'])
    ros = pd.read_parquet(f'{CACHE}/rosters_weekly_{year}.parquet', columns=['gsis_id', 'full_name'])
    ros = ros.dropna().drop_duplicates('gsis_id')
    ros['key'] = clean_name_exact(ros['full_name']).to_numpy()
    pg = pg.merge(ros[['gsis_id', 'key']], left_on='receiver_player_id', right_on='gsis_id', how='left')
    pg['year'] = year
    print(f"  FTN {year}: {len(m)} charted targets, first-read share of targets {m['fr'].mean():.3f}, "
          f"weeks {pg['week'].min()}-{pg['week'].max()}, unmapped ids {pg['key'].isna().mean():.3f}")
    return pg


fr_rows = []
for yr in (2022, 2023, 2024, 2025, 2026):
    try:
        fr_rows.append(first_read_table(yr))
    except Exception as e:  # noqa: BLE001
        print('  FTN', yr, 'failed', repr(e)[:120])
FR = pd.concat(fr_rows, ignore_index=True).dropna(subset=['key'])


def to_date(frame, keys, cols):
    """Season-to-date sums before each week (point in time) for every week 1-18."""
    out = []
    for wk in range(2, 19):
        prev = frame[frame['week'] < wk].groupby(keys)[cols].sum().reset_index()
        prev['week'] = wk
        out.append(prev)
    return pd.concat(out, ignore_index=True)


s2d = to_date(FR, ['year', 'key'], ['tgt', 'fr', 'team_tgt', 'team_fr'])
s2d['tgt_share'] = s2d['tgt'] / s2d['team_tgt']
s2d['fr_share'] = s2d['fr'] / s2d['team_fr']
s2d['fr_minus_tgt'] = s2d['fr_share'] - s2d['tgt_share']
R1 = P[P['pos'].isin(['WR', 'TE']) & P['played'] & P['week'].between(3, 17) & (P['year'] >= 2022)].merge(
    s2d[['year', 'key', 'week', 'fr_minus_tgt', 'tgt', 'fr_share', 'tgt_share']], on=['year', 'key', 'week'], how='left')
R1 = R1[R1['tgt'] >= 8]
R1['res_tgt'] = R1['y_targets'] - R1['p_targets']
R1['f_tgt'] = R1['fr_minus_tgt'] * R1['t_pass_att']         # share gap x team pass attempts = targets
R1['f_pts'] = R1['fr_minus_tgt'] * R1['t_pass_att']
print(f"\nR1 rows: {len(R1)}, START {int(R1['start'].sum())}; corr(fr_share, tgt_share) "
      f"{R1[['fr_share', 'tgt_share']].corr().iloc[0, 1]:.3f}; sd(fr-tgt) {R1['fr_minus_tgt'].std():.4f}")
held_out(R1[R1['start']], 'f_tgt', 'res_tgt', 'R1 first-read minus target share -> targets residual (START WR/TE)')
held_out(R1[R1['start']], 'f_pts', 'res_pts', 'R1 first-read minus target share -> points residual (START WR/TE)')
held_out(R1, 'f_tgt', 'res_tgt', 'R1 -> targets residual (every played WR/TE)')

# ---------------------------------------------------------------- R2 schedule faced (opponent allowance in past games)
pl = P[P['played'] & P['y_points'].notna()]
allowed = pl.groupby(['year', 'week', 'opp', 'pos'])['y_points'].sum().reset_index(name='allowed')
lg = allowed.groupby(['year', 'pos'])['allowed'].transform('mean')
allowed['ratio'] = allowed['allowed'] / lg
rows = []
for wk in range(2, 19):
    prev = allowed[allowed['week'] < wk].groupby(['year', 'opp', 'pos']).agg(r=('ratio', 'mean'), n=('ratio', 'size'))
    prev = prev.reset_index()
    prev['r_shrunk'] = (prev['n'] * prev['r'] + 4.0) / (prev['n'] + 4.0)   # 4 neutral games
    prev['asof'] = wk
    rows.append(prev)
DEF = pd.concat(rows, ignore_index=True)
games = pl[['year', 'week', 'key', 'pos', 'opp']].rename(columns={'week': 'g_week', 'opp': 'g_opp'})
sos_rows = []
for wk in range(3, 18):
    g = games[games['g_week'] < wk].merge(
        DEF[DEF['asof'] == wk][['year', 'opp', 'pos', 'r_shrunk']], left_on=['year', 'g_opp', 'pos'],
        right_on=['year', 'opp', 'pos'], how='left')
    s = g.groupby(['year', 'key', 'pos'])['r_shrunk'].agg(['mean', 'size']).reset_index()
    s['week'] = wk
    sos_rows.append(s)
SOS = pd.concat(sos_rows, ignore_index=True).rename(columns={'mean': 'sos', 'size': 'sos_games'})
R2 = P[P['played'] & P['week'].between(3, 17)].merge(SOS, on=['year', 'key', 'pos', 'week'], how='left')
R2 = R2[R2['sos_games'] >= 2]
R2['f'] = np.log(R2['sos']) * R2['p_points']
# the model's history is the season to date blended with last season; weight the feature by this season's share of the history
R2['f_w'] = R2['f'] * (R2['sos_games'] / (R2['sos_games'] + 4.0))
print(f"\nR2 rows {len(R2)}, sd(log sos) {np.log(R2['sos']).std():.4f}")
for pos in ('QB', 'RB', 'WR', 'TE'):
    held_out(R2[R2['start'] & R2['pos'].eq(pos)], 'f_w', 'res_pts', f'R2 schedule faced (log SOS x proj, games-weighted) START {pos}')
held_out(R2[R2['start']], 'f_w', 'res_pts', 'R2 schedule faced START-ALL')

# ---------------------------------------------------------------- R3 depth-aware efficiency (aDOT -> expected catch rate / YPT)
R3 = P[P['pos'].isin(['WR', 'TE']) & P['played'] & P['week'].between(3, 17)].copy()
R3 = R3[(R3['h_games'] >= 2) & (R3['h_s2d_targets'] > 0)]
R3['adot'] = R3['h_s2d_receiving_air_yards'] / R3['h_s2d_targets']
R3['ypt'] = R3['h_s2d_receiving_yards'] / R3['h_s2d_targets']
R3['cr'] = R3['h_s2d_receptions'] / R3['h_s2d_targets']
R3['tgt_n'] = R3['h_s2d_targets'] * R3['h_games']
R3 = R3[R3['tgt_n'] >= 8]
R3['res_yds'] = R3['y_receiving_yards'] - R3['p_receiving_yards']
R3['res_rec'] = R3['y_receptions'] - R3['p_receptions']
exp_cols = []
for yr in sorted(R3['year'].unique()):           # league curve from the OTHER seasons (no peeking)
    tr = R3[R3['year'] != yr]
    w = tr['tgt_n']
    bins = pd.cut(tr['adot'].clip(-2, 22), np.arange(-2, 23, 2))
    cur_y = (tr['ypt'] * w).groupby(bins).sum() / w.groupby(bins).sum()
    cur_c = (tr['cr'] * w).groupby(bins).sum() / w.groupby(bins).sum()
    te = R3['year'] == yr
    b = pd.cut(R3.loc[te, 'adot'].clip(-2, 22), np.arange(-2, 23, 2))
    R3.loc[te, 'ypt_exp'] = b.map(cur_y).astype(float).to_numpy()
    R3.loc[te, 'cr_exp'] = b.map(cur_c).astype(float).to_numpy()
rel = R3['tgt_n'] / (R3['tgt_n'] + 40.0)          # this season's sample weight (the model already shrinks somewhat)
R3['f_yds'] = (R3['ypt_exp'] - R3['ypt']) * R3['p_targets']
R3['f_rec'] = (R3['cr_exp'] - R3['cr']) * R3['p_targets']
print(f"\nR3 rows {len(R3)}; corr(adot, ypt) {R3[['adot', 'ypt']].corr().iloc[0, 1]:.3f}")
held_out(R3[R3['start']], 'f_yds', 'res_yds', 'R3 aDOT-expected YPT minus own -> receiving yards residual (START WR/TE)')
held_out(R3[R3['start']], 'f_rec', 'res_rec', 'R3 aDOT-expected catch rate minus own -> receptions residual (START WR/TE)')
held_out(R3[R3['start']], 'f_yds', 'res_pts', 'R3 YPT gap -> points residual (START WR/TE)')
