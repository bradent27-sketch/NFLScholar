"""Idea 10: pre-game facts for every 2026 ledger row (all from before the player's game). Run from the repo root.
Reads scored_2026.pkl (load.py); writes features_2026.pkl.

rookie, new_team (his 2026 team is not his last 2025 team), games_before (games with an offensive snap before this week),
returning (missed his team's latest game, had played earlier this season), last_pct / prior_pct / role_move (his latest
game's snap share against his earlier games' average), qb_change (the board's QB1 is not who threw most in the team's
latest game), injury tag from the board."""
import logging
import sys
sys.path.insert(0, r'E:\NFLScholar')
logging.disable(logging.WARNING)
import nflreadpy  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from data.transforms import load_and_merge_data  # noqa: E402
from data.utils import clean_name_exact  # noqa: E402

D = r'E:\NFLScholar\.sweeps\market_gap'
f = pd.read_pickle(fr'{D}\scored_2026.pkl')
f = f[f['pre_kickoff'] & f['week'].between(3, 17)].copy()

# rookie: the 2026 season roster's experience
ros = nflreadpy.load_rosters(seasons=[2026]).to_pandas()
for col in ('full_name', 'team', 'years_exp'):
    if col not in ros.columns:
        raise SystemExit(f'2026 roster has no {col!r} column: {list(ros.columns)}')
ros['_key'] = clean_name_exact(ros['full_name'].astype(str))
rookie = ros.drop_duplicates(['_key', 'team']).set_index(['_key', 'team'])['years_exp'].eq(0)
f['rookie'] = [bool(rookie.get((k, t), False)) for k, t in zip(f['_key'], f['Team'])]

# new team: last 2025 regular-season roster team
r25 = pd.read_parquet(r'E:\NFLScholar\data\cache\rosters_weekly_2025.parquet')
r25 = r25[r25['week'] <= 18].sort_values('week').assign(_key=lambda x: clean_name_exact(x['full_name'].astype(str)))
last25 = r25.groupby('_key')['team'].last()
f['team_2025'] = f['_key'].map(last25)
f['new_team'] = f['team_2025'].notna() & (f['team_2025'] != f['Team'])

# snaps: games before, returning, role move
sn = pd.read_parquet(r'E:\NFLScholar\data\cache\snap_counts_2026.parquet')
sn = sn[sn['game_type'].astype(str).eq('REG')].assign(_key=lambda x: clean_name_exact(x['player'].astype(str)))
sn['pct'] = pd.to_numeric(sn['offense_pct'], errors='coerce').fillna(0.0)
sn['pct'] = np.where(sn['pct'] > 1.0, sn['pct'] / 100.0, sn['pct'])
team_weeks = sn.groupby('team')['week'].apply(lambda w: sorted(set(w))).to_dict()
by_player = {k: g.set_index('week')['pct'] for k, g in sn[sn['offense_snaps'] > 0].groupby(['_key', 'team'])}
rows = []
for k, t, w in zip(f['_key'], f['Team'], f['week']):
    tw = [x for x in team_weeks.get(t, []) if x < w]
    s = by_player.get((k, t), pd.Series(dtype=float))
    before = s[s.index < w]
    latest = tw[-1] if tw else None
    played_latest = latest is not None and latest in before.index
    last_pct = float(before.loc[latest]) if played_latest else np.nan
    prior = before[before.index != latest] if played_latest else before
    rows.append({'games_before': int(len(before)), 'returning': (latest is not None) and not played_latest and len(before) > 0,
                 'last_pct': last_pct, 'prior_pct': float(prior.mean()) if len(prior) >= 2 else np.nan})
f = pd.concat([f.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
f['role_move'] = f['last_pct'] - f['prior_pct']

# QB change: the board's QB1 (most projected attempts) against who threw most in the team's latest game
stats, team_col, name_col, _ = load_and_merge_data(2026, 'Full PPR')
st = stats.assign(week=pd.to_numeric(stats['week'], errors='coerce'),
                  att=pd.to_numeric(stats['passing_attempts'], errors='coerce').fillna(0.0))
st = st[st['att'] > 0]
st['_key'] = clean_name_exact(st[name_col].astype(str))
top_passer = st.sort_values('att').groupby([team_col, 'week'])['_key'].last()
board_qb1 = (f[f['Pos'] == 'QB'].assign(pa=pd.to_numeric(f['passing_attempts'], errors='coerce'))
             .sort_values('pa').groupby(['week', 'Team'])['_key'].last())
qb_change = {}
for (w, t), qb in board_qb1.items():
    tw = [x for x in team_weeks.get(t, []) if x < w]
    last = top_passer.get((t, tw[-1])) if tw else None
    qb_change[(w, t)] = last is not None and last != qb
f['qb_change'] = [qb_change.get((w, t), False) for w, t in zip(f['week'], f['Team'])]
f['injury_tag'] = f['Injury Status'].fillna('').astype(str).str.strip().replace('', 'none')

print(f'rows {len(f):,}; rookie {f["rookie"].mean():.1%}, new team {f["new_team"].mean():.1%}, '
      f'returning {f["returning"].mean():.1%}, with a role move {f["role_move"].notna().mean():.1%}, '
      f'QB change team-weeks {f.drop_duplicates(["week", "Team"])["qb_change"].mean():.1%}, '
      f'2025 team found {f["team_2025"].notna().mean():.1%}, snaps found (games_before>0) {(f["games_before"] > 0).mean():.1%}')
print('injury tags:', f['injury_tag'].value_counts().to_dict())
f.to_pickle(fr'{D}\features_2026.pkl')
