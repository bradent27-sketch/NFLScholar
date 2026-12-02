"""First read: pass-play snap share (on the field on dropbacks) from nflverse participation, 2021-2025, against the
panel's target / carry / points residuals. Held out by season, START pool and every played row."""
import sys
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
sys.path.insert(0, r'E:\NFLScholar')
sys.path.insert(0, r'E:\NFLScholar\.sweeps\accuracy_ideas_2026-11-23')
from data.utils import clean_name_exact  # noqa: E402
import nflreadpy as n  # noqa: E402

CACHE = r'E:\NFLScholar\data\cache'
START_N = {'QB': 12, 'RB': 30, 'WR': 40, 'TE': 14}


def held_out(df, feat, res, label, min_rows=50):
    d = df[[feat, res, 'year']].dropna()
    d = d[np.isfinite(d[feat])]
    out = []
    for yr in sorted(d['year'].unique()):
        tr, te = d[d['year'] != yr], d[d['year'] == yr]
        if len(te) < min_rows:
            continue
        b = (tr[feat] * tr[res]).sum() / (tr[feat] ** 2).sum()
        base = (te[res] ** 2).mean()
        out.append((int(yr), len(te), round(b, 4), round(100 * (((te[res] - b * te[feat]) ** 2).mean() - base) / base, 3)))
    t = pd.DataFrame(out, columns=['year', 'n', 'slope', 'mse_pct'])
    print(f"{label}: held-out MSE {np.average(t['mse_pct'], weights=t['n']):+.3f}% "
          f"({int((t['mse_pct'] < 0).sum())}/{len(t)} better)  slopes {t['slope'].tolist()}  by season {t['mse_pct'].tolist()}")


rows = []
for yr in (2021, 2022, 2023, 2024, 2025):
    part = n.load_participation(seasons=[yr]).to_pandas()[['nflverse_game_id', 'play_id', 'offense_players']]
    part = part.rename(columns={'nflverse_game_id': 'game_id'})
    pbp = pd.read_parquet(f'{CACHE}/pbp_{yr}.parquet', columns=['game_id', 'play_id', 'week', 'season_type', 'posteam',
                                                                  'qb_dropback', 'rush', 'play_type'])
    pbp = pbp[(pbp['season_type'] == 'REG') & pbp['play_type'].isin(['pass', 'run'])]
    pbp['kind'] = np.where(pbp['qb_dropback'] == 1, 'pass', 'run')
    part['play_id'] = pd.to_numeric(part['play_id'], errors='coerce')
    m = pbp.merge(part, on=['game_id', 'play_id'], how='inner')
    m = m[m['offense_players'].astype(str).str.len() > 5]
    team_plays = m.groupby(['week', 'posteam', 'kind']).size().unstack(fill_value=0).add_prefix('team_')
    ex = m[['week', 'posteam', 'kind', 'offense_players']].copy()
    ex['pid'] = ex['offense_players'].astype(str).str.split(';')
    ex = ex.explode('pid')
    pc = ex.groupby(['week', 'posteam', 'pid', 'kind']).size().unstack(fill_value=0).reset_index()
    pc = pc.merge(team_plays.reset_index(), on=['week', 'posteam'])
    ros = pd.read_parquet(f'{CACHE}/rosters_weekly_{yr}.parquet', columns=['gsis_id', 'full_name']).dropna()
    ros = ros.drop_duplicates('gsis_id')
    ros['key'] = clean_name_exact(ros['full_name']).to_numpy()
    pc = pc.merge(ros[['gsis_id', 'key']], left_on='pid', right_on='gsis_id', how='inner')
    pc['year'] = yr
    rows.append(pc[['year', 'week', 'key', 'pass', 'run', 'team_pass', 'team_run']])
    print(f"participation {yr}: {len(m)} plays matched, {pc['key'].nunique()} players")
PC = pd.concat(rows, ignore_index=True)

# season to date before week w (games he was on the field for at least one play)
acc = []
for wk in range(3, 18):
    prev = PC[PC['week'] < wk].groupby(['year', 'key'])[['pass', 'run', 'team_pass', 'team_run']].sum().reset_index()
    last = PC[PC['week'] < wk].sort_values('week').groupby(['year', 'key']).tail(1)[['year', 'key', 'pass', 'team_pass']]
    last = last.rename(columns={'pass': 'l_pass', 'team_pass': 'l_team_pass'})
    prev = prev.merge(last, on=['year', 'key'], how='left')
    prev['week'] = wk
    acc.append(prev)
S = pd.concat(acc, ignore_index=True)
S['pass_sh'] = S['pass'] / S['team_pass']
S['run_sh'] = S['run'] / S['team_run']
S['all_sh'] = (S['pass'] + S['run']) / (S['team_pass'] + S['team_run'])
S['last_pass_sh'] = S['l_pass'] / S['l_team_pass']

P = pd.read_parquet(r'E:\NFLScholar\.sweeps\deep_audit\panel.parquet')
P = P[P['week'].between(3, 17) & P['played'] & (P['year'] <= 2025)].copy()
P['start'] = False
for (y, w, pos), g in P.groupby(['year', 'week', 'pos']):
    P.loc[g['p_points'].nlargest(START_N.get(pos, 30)).index, 'start'] = True
D = P.merge(S, on=['year', 'key', 'week'], how='inner')
D = D[D['team_pass'] >= 40]
D['res_tgt'] = D['y_targets'] - D['p_targets']
D['res_car'] = D['y_rushing_attempts'] - D['p_rushing_attempts']
D['res_pts'] = D['y_points'] - D['p_points']
# observed targets per pass snap this season, league mean by position: the share gap converts to targets with it
for pos in ('RB', 'WR', 'TE'):
    sub = D[D['pos'] == pos]
    tpps = (sub['h_s2d_targets'] * sub['h_games']).sum() / sub['pass'].sum()
    D.loc[D['pos'] == pos, 'tpps'] = tpps
D['f_passgap'] = (D['pass_sh'] - D['all_sh']) * D['t_pass_att'] * D['tpps']
D['f_lastpass'] = (D['last_pass_sh'] - D['pass_sh']) * D['t_pass_att'] * D['tpps']
# expected targets from pass snaps x the player's own targets per pass snap, minus the board
D['own_tpps'] = (D['h_s2d_targets'] * D['h_games']) / D['pass']
D['f_routes'] = D['pass_sh'] * D['t_pass_att'] * D['own_tpps'] - D['p_targets']
print(f"\nrows {len(D)}; corr(pass_sh, all_sh) WR {D[D.pos=='WR'][['pass_sh','all_sh']].corr().iloc[0,1]:.3f} "
      f"TE {D[D.pos=='TE'][['pass_sh','all_sh']].corr().iloc[0,1]:.3f} RB {D[D.pos=='RB'][['pass_sh','all_sh']].corr().iloc[0,1]:.3f}")
for pos in ('RB', 'WR', 'TE'):
    for scope, sub in (('START', D[D['start'] & (D['pos'] == pos)]), ('every', D[D['pos'] == pos])):
        held_out(sub, 'f_passgap', 'res_tgt', f"{pos} {scope:5s} pass-snap minus all-snap share -> targets")
        held_out(sub, 'f_lastpass', 'res_tgt', f"{pos} {scope:5s} last game pass-snap share jump -> targets")
        held_out(sub, 'f_routes', 'res_tgt', f"{pos} {scope:5s} pass snaps x own targets/pass snap minus board -> targets")
    held_out(D[D['start'] & (D['pos'] == pos)], 'f_passgap', 'res_pts', f"{pos} START pass-snap gap -> points")
rb = D[D['pos'] == 'RB'].copy()
rb['f_run'] = (rb['run_sh'] - rb['all_sh']) * rb['t_carries']
held_out(rb[rb['start']], 'f_run', 'res_car', "RB START run-snap minus all-snap share -> carries")
