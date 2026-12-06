"""Archived pre-kickoff precipitation for every played outdoor regular-season game, weeks 1-17: the backtest's rain
input for v2_rain_adjustment. It reads Open-Meteo's archive of past forecasts over the same game window the live
board reads (data/weather.py, open_meteo_game_precip), so a backtest sees a forecast, not the rain that fell.

    python scripts/build_precip_archive.py 2022 2023 2024 2025

Writes data/cache/game_precip_archive.parquet (git-ignored, rebuildable). Seasons already in the file are kept unless
named again. One request per game; any failed request stops the build. Run from the repo root.
"""
import logging
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
logging.disable(logging.WARNING)

from data.loaders import load_schedule  # noqa: E402
from data.weather import (OPEN_METEO_ARCHIVED_FORECAST, _kickoff_utc, game_is_outdoor, game_venue,  # noqa: E402
                          open_meteo_game_precip)

OUT = ROOT / 'data' / 'cache' / 'game_precip_archive.parquet'


def build_season(season: int) -> pd.DataFrame:
    sched = load_schedule(season)
    games = sched[(sched['game_type'] == 'REG') & (pd.to_numeric(sched['week']) <= 17) & sched['result'].notna()]
    if games.empty:
        raise ValueError(f'{season}: no played regular-season games in the schedule')
    rows = []
    for _, g in games.iterrows():
        if not game_is_outdoor(g):
            continue
        venue = game_venue(g)
        if venue is None:
            raise ValueError(f"{g['game_id']}: no venue coordinates - add the stadium to data/weather.py")
        _, lat, lon = venue
        kickoff = _kickoff_utc(g)
        precip_mm, snow_cm = open_meteo_game_precip(lat, lon, kickoff, OPEN_METEO_ARCHIVED_FORECAST)
        rows.append({'game_id': g['game_id'], 'season': season, 'week': int(g['week']), 'home_team': g['home_team'],
                     'away_team': g['away_team'], 'kickoff_utc': kickoff, 'precip_mm': precip_mm, 'snow_cm': snow_cm})
    out = pd.DataFrame(rows)
    print(f'{season}: {len(out)} outdoor games of {len(games)}; precip >0 in {int((out["precip_mm"] > 0).sum())}, '
          f'>=2.5 mm in {int((out["precip_mm"] >= 2.5).sum())}, snow in {int((out["snow_cm"] > 0).sum())}', flush=True)
    return out


def main(seasons: list[int]) -> None:
    if not seasons:
        raise SystemExit('name the seasons to build, e.g. 2022 2023 2024 2025')
    built = pd.concat([build_season(s) for s in seasons], ignore_index=True)
    if OUT.exists():
        kept = pd.read_parquet(OUT)
        built = pd.concat([kept[~kept['season'].isin(seasons)], built], ignore_index=True)
    built.sort_values(['season', 'week', 'game_id']).to_parquet(OUT, index=False)
    print(f'wrote {OUT} ({len(built)} games, seasons {sorted(built["season"].unique().tolist())})')


if __name__ == '__main__':
    main([int(a) for a in sys.argv[1:]])
