"""Whole-model audit 2026-12-03, step 2: the hand-entered and pulled inputs for 2026 week 13, read straight from disk.
Read-only. Run from the repo root (E:\\NFLScholar).

1. QB1 overrides against who actually started each team's latest game (most pass attempts).
2. Injury report and availability overrides: names that match no player on that team's latest weekly roster (an Out tag that
   names nobody on the board does nothing).
3. Stats, snaps, team stats and play-by-play: teams per week against the schedule (a team that played but has no rows).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from data.loaders import load_schedule  # noqa: E402

YEAR, WEEK = 2026, 13
C = Path('data/cache')
ps = pd.read_parquet(C / f'player_stats_{YEAR}.parquet')
ros = pd.read_parquet(C / f'rosters_weekly_{YEAR}.parquet')
sched = load_schedule(YEAR)

print('== 1. QB1 overrides vs latest starters')
qb = ps[ps['position'].eq('QB')].copy()
qb['att'] = pd.to_numeric(qb['attempts'], errors='coerce').fillna(0)
starters = qb.sort_values('att').groupby(['team', 'week']).tail(1)
ov = pd.read_csv('data/qb1_overrides.csv')
for team, g in ov.groupby('team'):
    last_wk = starters.loc[starters['team'].eq(team), 'week'].max()
    last = starters[(starters['team'] == team) & (starters['week'] == last_wk)]
    live = g[(g['from_week'].isna() | (g['from_week'] <= WEEK)) & (g['through_week'].isna() | (g['through_week'] >= WEEK))]
    pick = ', '.join(live['player']) if len(live) else '(none for week 13)'
    lname = last['player_display_name'].iloc[0] if len(last) else '?'
    flag = '' if pick == lname else '   <-- differs'
    print(f'  {team}: override for wk{WEEK} = {pick}; started wk{last_wk} = {lname} ({int(last["att"].iloc[0]) if len(last) else 0} att){flag}')

print('\n== 2. Injury / availability names not on the team roster')
latest_roster_wk = ros['week'].max()
names = ros.groupby('team')['full_name'].apply(lambda s: set(s.str.lower()))
all_names = ros.groupby(ros['full_name'].str.lower())['team'].apply(lambda s: sorted(set(s)))
ir = pd.read_csv('data/fantasypros_injury_report.csv')
av = pd.read_csv('data/availability_overrides.csv')
for label, t in (('injury report', ir), ('availability overrides', av)):
    t = t[(t['year'] == YEAR) & (t['week'] == WEEK)]
    miss = t[[p.lower() not in names.get(tm, set()) for p, tm in zip(t['player'], t['team'])]]
    print(f'  {label} week {WEEK}: {len(t)} rows, {len(miss)} not on that team''s 2026 roster (any week)')
    for _, r in miss.iterrows():
        other = all_names.get(r['player'].lower())
        print(f"    {r['team']} {r['player']} ({r['status']}): {'on ' + ', '.join(other) if other else 'no roster match at all'}")

print('\n== 3. Teams per week: schedule vs each data source')
reg = sched[sched['game_type'].eq('REG')] if 'game_type' in sched else sched
played = reg[reg['week'] <= 12]
want = {w: set(g['home_team']) | set(g['away_team']) for w, g in played.groupby('week')}
srcs = {
    'player_stats': ps.groupby('week')['team'].apply(set).to_dict(),
    'snaps': pd.read_parquet(C / f'snap_counts_{YEAR}.parquet').groupby('week')['team'].apply(set).to_dict(),
    'team_stats': pd.read_parquet(C / f'team_stats_week_{YEAR}.parquet').groupby('week')['team'].apply(set).to_dict(),
    'pbp': pd.read_parquet(C / f'pbp_{YEAR}.parquet', columns=['week', 'posteam']).dropna().groupby('week')['posteam'].apply(set).to_dict(),
}
bad = 0
for w, teams in sorted(want.items()):
    for name, got in srcs.items():
        g = got.get(w, set())
        if g != teams:
            bad += 1
            print(f'  week {w} {name}: missing {sorted(teams - g)} extra {sorted(g - teams)}')
print(f'  weeks 1-12: {bad} mismatches')
wk13 = reg[reg['week'] == WEEK]
byes = sorted(set(sched['home_team']) | set(sched['away_team']))
byes = sorted(set(byes) - set(wk13['home_team']) - set(wk13['away_team']))
print(f'  week {WEEK}: {len(wk13)} games, bye teams {byes}')
