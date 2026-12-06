"""Archived pre-kickoff precipitation for every outdoor regular-season game of each finished week, weeks 1-17: the rain
input v2_rain_adjustment reads for a played week. It uses Open-Meteo's archive of past forecasts over the same game window
the live board reads (data/weather.py, archive_rows / open_meteo_game_precip), so a backtest sees a forecast, not the rain
that fell. A board build fills a finished week that is missing on its own (archived_game_precip); this script is the bulk
build.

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
from data.weather import GAME_PRECIP_ARCHIVE, archive_rows, save_archive  # noqa: E402


def build_season(season: int) -> pd.DataFrame:
    sched = load_schedule(season)
    reg = sched[(sched['game_type'] == 'REG') & (pd.to_numeric(sched['week']) <= 17)]
    finished = reg.groupby('week')['result'].apply(lambda r: r.notna().all())   # never archive half a week
    games = reg[reg['week'].isin(finished[finished].index)]
    if games.empty:
        raise ValueError(f'{season}: no finished regular-season weeks in the schedule')
    out = archive_rows(games)
    print(f'{season}: {len(out)} outdoor games of {len(games)}; precip >0 in {int((out["precip_mm"] > 0).sum())}, '
          f'>=2.5 mm in {int((out["precip_mm"] >= 2.5).sum())}, snow in {int((out["snow_cm"] > 0).sum())}', flush=True)
    return out


def main(seasons: list[int]) -> None:
    if not seasons:
        raise SystemExit('name the seasons to build, e.g. 2022 2023 2024 2025')
    built = pd.concat([build_season(s) for s in seasons], ignore_index=True)
    if Path(GAME_PRECIP_ARCHIVE).exists():
        kept = pd.read_parquet(GAME_PRECIP_ARCHIVE)
        built = pd.concat([kept[~kept['season'].isin(seasons)], built], ignore_index=True)
    save_archive(built)
    print(f'wrote {GAME_PRECIP_ARCHIVE} ({len(built)} games, seasons {sorted(built["season"].unique().tolist())})')


if __name__ == '__main__':
    main([int(a) for a in sys.argv[1:]])
