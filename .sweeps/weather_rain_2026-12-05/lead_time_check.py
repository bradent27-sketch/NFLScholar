"""How much does a rain forecast made days ahead agree with the one made on game day? Read-only, 2026-12-05.

Open-Meteo's previous-runs API keeps, for each hour, the forecast made 1, 2, 3 and 5 days earlier (from 2024 on). For every
played outdoor 2024-2025 game (weeks 1-17), the game-window total (same window as data/weather.open_meteo_game_precip)
at each lead, against the game-day value and the recorded weather text. Tells how far to trust a rain read on a board
built early in the week. Writes lead_time_check.parquet next to this file. Run from the repo root."""
import datetime as dt
import logging
import sys
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
logging.disable(logging.WARNING)
from data.loaders import load_schedule  # noqa: E402
from data.weather import GAME_WINDOW_HOURS, _kickoff_utc, game_is_outdoor, game_venue  # noqa: E402

URL = 'https://previous-runs-api.open-meteo.com/v1/forecast'
LEADS = {'d0': 'precipitation', 'd1': 'precipitation_previous_day1', 'd2': 'precipitation_previous_day2',
         'd3': 'precipitation_previous_day3', 'd5': 'precipitation_previous_day5'}
rows = []
for season in (2024, 2025):
    s = load_schedule(season)
    s = s[(s['game_type'] == 'REG') & (pd.to_numeric(s['week']) <= 17) & s['result'].notna()]
    for _, g in s.iterrows():
        if not game_is_outdoor(g):
            continue
        _, lat, lon = game_venue(g)
        start = _kickoff_utc(g).replace(minute=0)
        hours = [(start + dt.timedelta(hours=h)).strftime('%Y-%m-%dT%H:%M') for h in range(1, GAME_WINDOW_HOURS + 1)]
        r = requests.get(URL, params={'latitude': round(lat, 3), 'longitude': round(lon, 3), 'timezone': 'UTC',
                                      'hourly': ','.join(LEADS.values()), 'start_date': hours[0][:10],
                                      'end_date': hours[-1][:10]}, timeout=20)
        r.raise_for_status()
        h = r.json()['hourly']
        idx = [h['time'].index(t) for t in hours]
        row = {'game_id': g['game_id'], 'season': season, 'week': int(g['week'])}
        for lead, var in LEADS.items():
            vals = [h[var][i] for i in idx]
            row[lead] = None if any(v is None for v in vals) else float(sum(vals))
        rows.append(row)
out = pd.DataFrame(rows)
out.to_parquet(Path(__file__).with_name('lead_time_check.parquet'), index=False)
print(f'{len(out)} games; nulls per lead: {out[list(LEADS)].isna().sum().to_dict()}')
