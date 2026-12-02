"""Idea 9 data: every regular-season target 2018-2025 (weeks 1-17) with the defense's man/zone label from nflverse
participation and the receiver's roster position. Writes .sweeps/manzone/targets.parquet. Project caches are read, never
written (2020-2025 play-by-play from data/cache; 2018-2019 straight from nflverse)."""
from pathlib import Path

import nflreadpy
import pandas as pd

ROOT = Path(r'E:\NFLScholar')
OUT = ROOT / '.sweeps' / 'manzone' / 'targets.parquet'
COLS = ['season', 'week', 'game_id', 'play_id', 'posteam', 'defteam', 'season_type', 'pass_attempt', 'sack',
        'two_point_attempt', 'receiver_player_id', 'complete_pass', 'receiving_yards']

parts = []
for year in range(2018, 2026):
    cache = ROOT / 'data' / 'cache' / f'pbp_{year}.parquet'
    pbp = (pd.read_parquet(cache, columns=COLS) if cache.exists()
           else nflreadpy.load_pbp(seasons=[year]).select(COLS).to_pandas())
    t = pbp[(pbp['season_type'] == 'REG') & (pbp['pass_attempt'] == 1) & (pbp['sack'] != 1)
            & (pbp['two_point_attempt'] != 1) & pbp['receiver_player_id'].notna() & (pbp['week'] <= 17)].copy()
    part = nflreadpy.load_participation(seasons=[year]).select(
        ['nflverse_game_id', 'play_id', 'defense_man_zone_type']).to_pandas()
    t = t.merge(part, left_on=['game_id', 'play_id'], right_on=['nflverse_game_id', 'play_id'], how='left')
    ros = nflreadpy.load_rosters(seasons=[year]).select(['gsis_id', 'position']).to_pandas().dropna()
    pos = ros.drop_duplicates('gsis_id').set_index('gsis_id')['position']
    t['pos'] = t['receiver_player_id'].map(pos)
    t['cov'] = t['defense_man_zone_type'].map({'MAN_COVERAGE': 'M', 'ZONE_COVERAGE': 'Z'})
    t['yds'] = pd.to_numeric(t['receiving_yards'], errors='coerce').fillna(0.0)
    if t.empty:
        raise SystemExit(f'{year}: no targets read')
    print(f"{year}: {len(t):,} targets, labeled {t['cov'].notna().mean():.1%}, position known {t['pos'].notna().mean():.1%}, "
          f"WR {int((t['pos'] == 'WR').sum()):,} TE {int((t['pos'] == 'TE').sum()):,}", flush=True)
    parts.append(t[['season', 'week', 'game_id', 'posteam', 'defteam', 'receiver_player_id', 'pos', 'cov', 'yds',
                    'complete_pass']])
out = pd.concat(parts, ignore_index=True)
out.to_parquet(OUT)
print(f'wrote {OUT} ({len(out):,} rows)')
