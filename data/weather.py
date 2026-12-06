"""Game-day weather for the weekly model (wind + temperature).

Two sources behind one interface:

  * RECORDED - nflverse `load_schedules()` fills `temp` / `wind` / `roof`
    AFTER a game is played. Perfect for a backtest (the recorded value is
    what a good forecast would have converged to) and free.
  * FORECAST - a `WeatherProvider` for games that have not happened yet.
    `OpenMeteoProvider` is the default: keyless, no signup, hourly wind/temp
    by lat/lon (https://open-meteo.com). `VisualCrossingProvider` and
    `NWSProvider` are adapters you can enable later (the first needs a key).

`resolve_game_weather(schedule_df, week, provider=...)` returns
    {team_abbr: GameWeather(wind_mph, temp_f, is_outdoor, source)}
using the recorded columns when they are present for that week and falling
back to the forecast provider only for the rows that are still blank. Every
failure path degrades to an empty dict / neutral GameWeather so a caller can
treat "no weather" as "no adjustment" - never as a crash.

The module is import-safe with no network at import time; a provider only
touches the network when `.fetch()` is called.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import os
import time
from typing import Iterable

import pandas as pd

# --- stadium coordinates ---------------------------------------------------
# lat, lon, is_dome_default. Retractable roofs (ATL, DAL, HOU, ARI, LV, LAC/LA
# SoFi is a fixed open-air canopy) are marked dome=False here and the per-game
# `roof` column decides open/closed; a fixed dome (MIN, DET, NO, IND) is
# dome=True. Coordinates are the stadium centroid to ~0.02 deg (~1.5 mi),
# which is far finer than any weather grid this feeds.
STADIUM_COORDS: dict[str, tuple[float, float, bool]] = {
    "ARI": (33.53, -112.26, False),  # State Farm - retractable
    "ATL": (33.76, -84.40, False),   # Mercedes-Benz - retractable
    "BAL": (39.28, -76.62, False),
    "BUF": (42.77, -78.79, False),
    "CAR": (35.23, -80.85, False),
    "CHI": (41.86, -87.62, False),
    "CIN": (39.10, -84.52, False),
    "CLE": (41.51, -81.70, False),
    "DAL": (32.75, -97.09, False),   # AT&T - retractable
    "DEN": (39.74, -105.02, False),
    "DET": (42.34, -83.05, True),    # Ford Field - fixed dome
    "GB": (44.50, -88.06, False),
    "HOU": (29.68, -95.41, False),   # NRG - retractable
    "IND": (39.76, -86.16, True),    # Lucas Oil - retractable but ~always closed; treat dome
    "JAX": (30.32, -81.64, False),
    "KC": (39.05, -94.48, False),
    "LA": (33.95, -118.34, True),    # SoFi - roofed (open-air sides); no wind/rain -> dome-like
    "LAC": (33.95, -118.34, True),
    "LV": (36.09, -115.18, True),    # Allegiant - fixed dome
    "MIA": (25.96, -80.24, False),
    "MIN": (44.97, -93.26, True),    # U.S. Bank - fixed
    "NE": (42.09, -71.26, False),
    "NO": (29.95, -90.08, True),     # Superdome - fixed
    "NYG": (40.81, -74.07, False),
    "NYJ": (40.81, -74.07, False),
    "PHI": (39.90, -75.17, False),
    "PIT": (40.45, -80.02, False),
    "SEA": (47.60, -122.33, False),
    "SF": (37.40, -121.97, False),
    "TB": (27.98, -82.50, False),
    "TEN": (36.17, -86.77, False),
    "WAS": (38.91, -76.86, False),
}

# Venues that are NOT the nominal home team's stadium: international games (and any other neutral site) are
# scheduled with a "home" team that is really just a designation - PHI @ JAX in week 5 of 2026 is played at
# Tottenham Hotspur Stadium in London, not in Jacksonville. Matched on the schedule's `stadium` NAME (lower-case
# substring), NOT on `location` / `stadium_id`: nflverse carries location="Home" and the home club's stadium_id
# for that London game, and only the stadium name is right. Whether the roof is closed still comes from the
# schedule's own `roof` column (it reads "dome" for Paris and Munich), so the third field is only the fallback.
# Added 2026-10-07 after the user asked whether the week-5 Eagles-Jaguars game used London weather; it used
# Jacksonville's (a 30.3N forecast for a game in Britain).
VENUE_COORDS: dict[str, tuple[float, float, bool]] = {
    "tottenham hotspur": (51.604, -0.066, False),     # London
    "wembley": (51.556, -0.280, False),               # London
    "stade de france": (48.924, 2.360, False),        # Paris
    "bernabeu": (40.453, -3.688, False),              # Madrid - retractable
    "bayern munich": (48.219, 11.625, False),         # Munich (Allianz Arena)
    "allianz arena": (48.219, 11.625, False),
    "deutsche bank park": (50.069, 8.645, False),     # Frankfurt
    "banorte": (19.303, -99.150, False),              # Mexico City (Estadio Azteca), 2,200 m up
    "azteca": (19.303, -99.150, False),
    "maracana": (-22.912, -43.230, False),            # Rio de Janeiro
    "neo quimica": (-23.545, -46.474, False),         # Sao Paulo (Corinthians Arena)
    "melbourne cricket": (-37.820, 144.983, False),   # Melbourne
    "croke park": (53.361, -6.251, False),            # Dublin
    "hall of fame": (40.821, -81.399, False),         # Canton
}

INDOOR_ROOF_VALUES = {"dome", "closed", "indoor", "indoors", "retractable-closed"}
OUTDOOR_ROOF_VALUES = {"outdoors", "open", "outdoor"}

_CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "nflscholar_weather")
_FORECAST_TTL = 6 * 3600  # a forecast older than 6h for an upcoming game is refetched


@dataclasses.dataclass(frozen=True)
class GameWeather:
    wind_mph: float | None = None
    temp_f: float | None = None
    is_outdoor: bool = True
    source: str = "none"

    @property
    def usable(self) -> bool:
        return self.is_outdoor and (self.wind_mph is not None or self.temp_f is not None)


def game_venue(game) -> tuple[str, float, float] | None:
    """(cache key, lat, lon) of where one schedule row is actually played, or None when unknown.

    A venue listed in VENUE_COORDS (an international or neutral-site stadium, matched on the schedule's stadium
    name) wins over the nominal home team's own stadium; otherwise the home team's STADIUM_COORDS entry."""
    stadium = str(game.get("stadium") or "").lower()
    if stadium:
        for needle, (lat, lon, _dome) in VENUE_COORDS.items():
            if needle in stadium:
                return f"venue:{needle}", lat, lon
    home = game.get("home_team")
    if isinstance(home, str) and home in STADIUM_COORDS:
        lat, lon, _dome = STADIUM_COORDS[home]
        return home, lat, lon
    return None


# --- recorded (schedule) path -------------------------------------------------
def _roof_is_outdoor(roof: object) -> bool:
    r = str(roof or "").strip().lower()
    if r in INDOOR_ROOF_VALUES:
        return False
    if r in OUTDOOR_ROOF_VALUES:
        return True
    return True  # unknown roof string -> assume outdoor (conservative: weather can apply)


# Retractable-roof stadiums played with the roof CLOSED in 143 of 167 home games 2021-2025 (68 of 68 in 2024-2025). The
# schedule posts `roof` only after the game, so before kickoff it is blank; a blank roof at one of these venues reads as
# closed, not as open air (backlog D7, 2026-10-19: a forecast 79.6 F "outdoor" game in Dallas that was played indoors).
RETRACTABLE_HOME_TEAMS = frozenset({"ARI", "ATL", "DAL", "HOU"})


def _roof_unposted(roof: object) -> bool:
    return str(roof if roof is not None else "").strip().lower() in {"", "nan", "none", "<na>", "nat"}


def game_is_outdoor(game) -> bool:
    """True when weather applies to one schedule row: the posted roof decides; a blank roof at a retractable-roof home
    stadium (played at its own venue, not an international site) counts as closed."""
    roof = game.get("roof")
    if _roof_unposted(roof):
        home = game.get("home_team")
        venue = game_venue(game)
        if home in RETRACTABLE_HOME_TEAMS and venue is not None and venue[0] == home:
            return False
    return _roof_is_outdoor(roof)


def recorded_game_weather(schedule_df: pd.DataFrame, week: int) -> dict[str, GameWeather]:
    """{team: GameWeather} from the schedule's post-game `temp`/`wind`/`roof`."""
    if schedule_df is None or schedule_df.empty:
        return {}
    need = {"week", "home_team", "away_team", "roof"}
    if not need.issubset(schedule_df.columns):
        return {}
    wk = schedule_df[pd.to_numeric(schedule_df["week"], errors="coerce") == week]
    out: dict[str, GameWeather] = {}
    for _, g in wk.iterrows():
        outdoor = game_is_outdoor(g)
        temp = pd.to_numeric(pd.Series([g.get("temp")]), errors="coerce").iloc[0]
        wind = pd.to_numeric(pd.Series([g.get("wind")]), errors="coerce").iloc[0]
        obs = GameWeather(
            wind_mph=float(wind) if pd.notna(wind) else None,
            temp_f=float(temp) if pd.notna(temp) else None,
            is_outdoor=outdoor,
            source="schedule-recorded" if (pd.notna(temp) or pd.notna(wind) or not outdoor) else "none",
        )
        for team in (g.get("home_team"), g.get("away_team")):
            if isinstance(team, str) and team:
                out[team] = obs
    return out


# --- forecast providers -----------------------------------------------------
class WeatherProvider:
    name = "abstract"

    def fetch(self, lat: float, lon: float, when_utc: _dt.datetime) -> tuple[float | None, float | None]:
        """Return (wind_mph, temp_f) nearest `when_utc`, or (None, None)."""
        raise NotImplementedError


class OpenMeteoProvider(WeatherProvider):
    """https://open-meteo.com - keyless. Hourly `wind_speed_10m` + `temperature_2m`
    in imperial units; we pick the hour closest to kickoff. Forecast horizon is
    ~16 days, which covers every scheduled NFL week."""
    name = "open-meteo"
    ENDPOINT = "https://api.open-meteo.com/v1/forecast"

    def fetch(self, lat, lon, when_utc):
        try:
            import requests
        except Exception:
            return (None, None)
        day = when_utc.date().isoformat()
        params = {
            "latitude": round(lat, 3), "longitude": round(lon, 3),
            "hourly": "temperature_2m,wind_speed_10m",
            "temperature_unit": "fahrenheit", "wind_speed_unit": "mph",
            "start_date": day, "end_date": day, "timezone": "UTC",
        }
        try:
            r = requests.get(self.ENDPOINT, params=params, timeout=12)
            r.raise_for_status()
            h = r.json().get("hourly", {})
            times = h.get("time", [])
            if not times:
                return (None, None)
            target = when_utc.replace(minute=0, second=0, microsecond=0, tzinfo=None)
            idx = min(range(len(times)),
                      key=lambda i: abs(_dt.datetime.fromisoformat(times[i]) - target))
            temps = h.get("temperature_2m", [])
            winds = h.get("wind_speed_10m", [])
            return (float(winds[idx]) if idx < len(winds) else None,
                    float(temps[idx]) if idx < len(temps) else None)
        except Exception:
            return (None, None)


class VisualCrossingProvider(WeatherProvider):
    """https://www.visualcrossing.com/weather-api - needs an API key
    (VISUAL_CROSSING_API_KEY env var or explicit arg). Historical + forecast in
    one call; enable it only once a key is provided."""
    name = "visual-crossing"
    ENDPOINT = ("https://weather.visualcrossing.com/VisualCrossing/rest/services/"
                "timeline/{lat},{lon}/{date}")

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("VISUAL_CROSSING_API_KEY")

    def fetch(self, lat, lon, when_utc):
        if not self.api_key:
            return (None, None)
        try:
            import requests
            url = self.ENDPOINT.format(lat=lat, lon=lon, date=when_utc.date().isoformat())
            r = requests.get(url, params={"key": self.api_key, "unitGroup": "us",
                                          "include": "hours", "elements": "datetime,temp,windspeed"},
                             timeout=12)
            r.raise_for_status()
            hours = (r.json().get("days") or [{}])[0].get("hours", [])
            if not hours:
                return (None, None)
            tgt = when_utc.hour
            hh = min(hours, key=lambda h: abs(int(str(h.get("datetime", "12:00:00"))[:2]) - tgt))
            return (float(hh.get("windspeed")) if hh.get("windspeed") is not None else None,
                    float(hh.get("temp")) if hh.get("temp") is not None else None)
        except Exception:
            return (None, None)


class NWSProvider(WeatherProvider):
    """https://www.weather.gov/documentation/services-web-api - keyless, US only.
    Two hops (point -> gridpoint -> forecastHourly); left as an adapter, Open-Meteo
    is lighter for this use."""
    name = "nws"

    def fetch(self, lat, lon, when_utc):
        return (None, None)


PROVIDERS = {"open-meteo": OpenMeteoProvider, "visual-crossing": VisualCrossingProvider,
             "nws": NWSProvider}


def get_provider(name: str | None = None, **kw) -> WeatherProvider:
    return PROVIDERS.get((name or "open-meteo").lower(), OpenMeteoProvider)(**kw)


def _cache_path(key: str) -> str:
    os.makedirs(_CACHE_DIR, exist_ok=True)
    return os.path.join(_CACHE_DIR, key + ".json")


def _kickoff_utc(row) -> _dt.datetime:
    """Best-effort kickoff in UTC from the schedule row; if gametime/gameday are
    missing, fall back to 18:00 UTC (~1pm ET) on the season-week's Sunday."""
    gd = str(row.get("gameday") or row.get("gsis") or "")
    gt = str(row.get("gametime") or "13:00")
    try:
        base = _dt.datetime.fromisoformat(gd)
    except ValueError:
        return _dt.datetime.now()
    try:
        hh, mm = (int(x) for x in gt.split(":")[:2])
    except Exception:
        hh, mm = 13, 0
    # schedule gametime is US Eastern; +5h is a fine approximation for a
    # weather hour-bucket (DST error is at most 1h, sub-bucket).
    return base.replace(hour=hh, minute=mm) + _dt.timedelta(hours=5)


def forecast_game_weather(schedule_df: pd.DataFrame, week: int,
                          provider: WeatherProvider | str | None = None,
                          use_cache: bool = True) -> dict[str, GameWeather]:
    if schedule_df is None or schedule_df.empty:
        return {}
    prov = provider if isinstance(provider, WeatherProvider) else get_provider(provider)
    wk = schedule_df[pd.to_numeric(schedule_df["week"], errors="coerce") == week]
    if wk.empty:
        return {}
    season = int(pd.to_numeric(wk["season"], errors="coerce").dropna().iloc[0]) if "season" in wk else 0
    ckey = f"{prov.name}_{season}_wk{week}"
    cache = {}
    if use_cache:
        p = _cache_path(ckey)
        if os.path.exists(p) and (time.time() - os.path.getmtime(p)) < _FORECAST_TTL:
            try:
                cache = json.load(open(p))
            except Exception:
                cache = {}

    out: dict[str, GameWeather] = {}
    dirty = False
    for _, g in wk.iterrows():
        venue = game_venue(g)
        if venue is None:
            continue
        vkey, lat, lon = venue
        outdoor = game_is_outdoor(g)
        if not outdoor:
            obs = GameWeather(is_outdoor=False, source=f"{prov.name}-roof")
        elif vkey in cache:
            c = cache[vkey]
            obs = GameWeather(c.get("wind_mph"), c.get("temp_f"), True, f"{prov.name}-cache")
        else:
            try:
                wind, temp = prov.fetch(lat, lon, _kickoff_utc(g))
            except Exception:
                wind, temp = None, None
            obs = GameWeather(wind, temp, True, prov.name)
            cache[vkey] = {"wind_mph": wind, "temp_f": temp}
            dirty = True
        for team in (g.get("home_team"), g.get("away_team")):
            if isinstance(team, str) and team:
                out[team] = obs
    if use_cache and dirty:
        try:
            json.dump(cache, open(_cache_path(ckey), "w"))
        except Exception:
            pass
    return out


def resolve_game_weather(schedule_df: pd.DataFrame, week: int,
                         provider: WeatherProvider | str | None = None,
                         allow_forecast: bool = True) -> dict[str, GameWeather]:
    """Recorded weather where the schedule already has it; forecast only for
    the rows still blank (and only if `allow_forecast`)."""
    rec = recorded_game_weather(schedule_df, week)
    have = {t: o for t, o in rec.items() if o.source != "none"}
    missing_outdoor = [t for t, o in rec.items()
                       if o.source == "none" and o.is_outdoor]
    if allow_forecast and (missing_outdoor or not rec):
        fc = forecast_game_weather(schedule_df, week, provider=provider)
        for t, o in fc.items():
            if t not in have:
                have[t] = o
    # carry through any indoor rows the recorded pass already resolved
    for t, o in rec.items():
        have.setdefault(t, o)
    return have


# --- precipitation (forecast-only) ------------------------------------------
# A separate function, not a field folded into GameWeather/resolve_game_
# weather - the schedule's own RECORDED columns (temp/wind/roof) carry no
# precipitation field at all, only Open-Meteo's FORECAST does, so a fourth
# GameWeather field would silently read None for every already-played game
# and every provider but one. Kept additive on purpose: WeatherProvider.fetch
# and every existing caller/test of it (weather_stat_multipliers, the wind/
# temp model adjustment) are untouched.
_PRECIP_BUCKETS = ("dry", "light_rain", "heavy_rain", "snow")


def _precip_bucket(precip_mm: float | None, snowfall_cm: float | None) -> str | None:
    if snowfall_cm is not None and snowfall_cm > 0:
        return "snow"
    if precip_mm is None:
        return None
    if precip_mm <= 0:
        return "dry"
    if precip_mm < 2.5:
        return "light_rain"
    return "heavy_rain"


def _open_meteo_precip(lat: float, lon: float, when_utc: _dt.datetime) -> str | None:
    try:
        import requests
    except Exception:
        return None
    day = when_utc.date().isoformat()
    params = {
        "latitude": round(lat, 3), "longitude": round(lon, 3),
        "hourly": "precipitation,snowfall",
        "precipitation_unit": "mm",
        "start_date": day, "end_date": day, "timezone": "UTC",
    }
    try:
        r = requests.get(OpenMeteoProvider.ENDPOINT, params=params, timeout=12)
        r.raise_for_status()
        h = r.json().get("hourly", {})
        times = h.get("time", [])
        if not times:
            return None
        target = when_utc.replace(minute=0, second=0, microsecond=0, tzinfo=None)
        idx = min(range(len(times)),
                  key=lambda i: abs(_dt.datetime.fromisoformat(times[i]) - target))
        precip = h.get("precipitation", [])
        snow = h.get("snowfall", [])
        p = precip[idx] if idx < len(precip) else None
        s = snow[idx] if idx < len(snow) else None
        return _precip_bucket(p, s)
    except Exception:
        return None


def resolve_game_precip(schedule_df: pd.DataFrame, week: int, use_cache: bool = True) -> dict[str, str | None]:
    """{team: 'dry'|'light_rain'|'heavy_rain'|'snow'|None} for the weekly
    board's Precip column - forecast-only (Open-Meteo), since the schedule's
    own recorded columns carry no precipitation field. None means indoor or
    unknown, NOT "confirmed dry" - a caller that also has resolve_game_
    weather's is_outdoor for the same team should treat that as the real
    dome signal and only consult this bucket for an outdoor game."""
    if schedule_df is None or schedule_df.empty:
        return {}
    need = {"week", "home_team", "away_team"}
    if not need.issubset(schedule_df.columns):
        return {}
    wk = schedule_df[pd.to_numeric(schedule_df["week"], errors="coerce") == week]
    if wk.empty:
        return {}
    season = int(pd.to_numeric(wk["season"], errors="coerce").dropna().iloc[0]) if "season" in wk else 0
    ckey = f"precip_{season}_wk{week}"
    cache = {}
    if use_cache:
        p = _cache_path(ckey)
        if os.path.exists(p) and (time.time() - os.path.getmtime(p)) < _FORECAST_TTL:
            try:
                cache = json.load(open(p))
            except Exception:
                cache = {}

    out: dict[str, str | None] = {}
    dirty = False
    for _, g in wk.iterrows():
        venue = game_venue(g)
        if venue is None:
            continue
        vkey, lat, lon = venue
        if not game_is_outdoor(g):
            bucket = None
        elif vkey in cache:
            bucket = cache[vkey]
        else:
            try:
                bucket = _open_meteo_precip(lat, lon, _kickoff_utc(g))
            except Exception:
                bucket = None
            cache[vkey] = bucket
            dirty = True
        for team in (g.get("home_team"), g.get("away_team")):
            if isinstance(team, str) and team:
                out[team] = bucket
    if use_cache and dirty:
        try:
            json.dump(cache, open(_cache_path(ckey), "w"))
        except Exception:
            pass
    return out


# --- precipitation over the game window (v2_rain_adjustment) ----------------
# The model's rain input. One function for both sides, so a backtest reads rain the way a live board does: the live
# forecast endpoint for an upcoming game, Open-Meteo's archive of past forecasts for a played one (built into
# data/cache/game_precip_archive.parquet by scripts/build_precip_archive.py). Not the recorded weather: a rain fit on
# what fell would credit the model with hindsight a pre-kickoff board does not have.
OPEN_METEO_ARCHIVED_FORECAST = "https://historical-forecast-api.open-meteo.com/v1/forecast"
GAME_WINDOW_HOURS = 3


def open_meteo_game_precip(lat: float, lon: float, kickoff_utc: _dt.datetime,
                           endpoint: str = OpenMeteoProvider.ENDPOINT) -> tuple[float, float]:
    """(precipitation mm, snowfall cm) over the GAME_WINDOW_HOURS after kickoff at one venue. Open-Meteo's hourly
    value at hour H is the total for the hour ending at H, so the window is the hours ending kickoff+1 ..
    kickoff+GAME_WINDOW_HOURS. Raises on a failed request or a missing hour: the caller decides what no feed means."""
    import requests
    start = kickoff_utc.replace(minute=0, second=0, microsecond=0, tzinfo=None)
    hours = [(start + _dt.timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M") for h in range(1, GAME_WINDOW_HOURS + 1)]
    params = {"latitude": round(lat, 3), "longitude": round(lon, 3), "hourly": "precipitation,snowfall",
              "precipitation_unit": "mm", "timezone": "UTC", "start_date": hours[0][:10], "end_date": hours[-1][:10]}
    r = requests.get(endpoint, params=params, timeout=20)
    r.raise_for_status()
    h = r.json()["hourly"]
    row = {t: i for i, t in enumerate(h["time"])}
    missing = [t for t in hours if t not in row or h["precipitation"][row[t]] is None]
    if missing:
        raise ValueError(f"Open-Meteo ({endpoint}) has no precipitation for {missing} at {lat},{lon}")
    return (float(sum(h["precipitation"][row[t]] for t in hours)),
            float(sum(h["snowfall"][row[t]] or 0.0 for t in hours)))


GAME_PRECIP_ARCHIVE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache", "game_precip_archive.parquet")
ARCHIVE_COLUMNS = ["game_id", "season", "week", "home_team", "away_team", "kickoff_utc", "precip_mm", "snow_cm"]


def archive_rows(games: pd.DataFrame) -> pd.DataFrame:
    """One archive row per outdoor game in ``games`` (schedule rows of played games): Open-Meteo's archived forecast over
    the game window. Any failed request raises."""
    rows = []
    for _, g in games.iterrows():
        if not game_is_outdoor(g):
            continue
        venue = game_venue(g)
        if venue is None:
            raise ValueError(f"{g['game_id']}: no venue coordinates - add the stadium to data/weather.py")
        kickoff = _kickoff_utc(g)
        precip_mm, snow_cm = open_meteo_game_precip(venue[1], venue[2], kickoff, OPEN_METEO_ARCHIVED_FORECAST)
        rows.append({"game_id": g["game_id"], "season": int(g["season"]), "week": int(g["week"]),
                     "home_team": g["home_team"], "away_team": g["away_team"], "kickoff_utc": kickoff,
                     "precip_mm": precip_mm, "snow_cm": snow_cm})
    return pd.DataFrame(rows, columns=ARCHIVE_COLUMNS)


def save_archive(arch: pd.DataFrame) -> None:
    """Write the whole archive through a temp file, so a board build reading it never sees half a file."""
    tmp = GAME_PRECIP_ARCHIVE + ".tmp"
    arch.sort_values(["season", "week", "game_id"]).to_parquet(tmp, index=False)
    os.replace(tmp, GAME_PRECIP_ARCHIVE)


def archived_game_precip(season: int, week: int) -> dict[str, float]:
    """{team: archived forecast precipitation mm over the game window} for one finished week's outdoor games. Indoor games
    are not in the archive (there is no rain to read). A finished week not archived yet (the latest one) is fetched from
    Open-Meteo's archive once and appended; a week with no played games raises."""
    arch = (pd.read_parquet(GAME_PRECIP_ARCHIVE) if os.path.exists(GAME_PRECIP_ARCHIVE)
            else pd.DataFrame(columns=ARCHIVE_COLUMNS))
    wk = arch[(arch["season"] == season) & (arch["week"] == week)]
    if wk.empty:
        from data.loaders import load_schedule
        sched = load_schedule(season)
        games = sched[(pd.to_numeric(sched["week"]) == week) & (sched["game_type"] == "REG") & sched["result"].notna()]
        if games.empty:
            raise ValueError(f"{season} week {week} has no played games to read archived rain for")
        wk = archive_rows(games)
        save_archive(pd.concat([arch, wk], ignore_index=True) if not arch.empty else wk)
    out = dict(zip(wk["home_team"], wk["precip_mm"].astype(float)))
    out.update(zip(wk["away_team"], wk["precip_mm"].astype(float)))
    return out


def forecast_game_precip(schedule_df: pd.DataFrame, week: int, use_cache: bool = True) -> dict[str, float]:
    """{team: forecast precipitation mm over the game window} for a live week's outdoor games (Open-Meteo, cached 6 h like
    the wind). A game whose forecast cannot be fetched is left out with a warning: no rain read, no rain adjustment."""
    import logging
    missing = {"season", "week", "home_team", "away_team", "gameday", "gametime"} - set(schedule_df.columns)
    if missing:
        raise KeyError(f"forecast_game_precip: the schedule has no {sorted(missing)} - a rain forecast needs each game's date "
                       "and kickoff (data.loaders.load_schedule)")
    wk = schedule_df[pd.to_numeric(schedule_df["week"], errors="coerce") == week]
    season = int(pd.to_numeric(wk["season"], errors="coerce").dropna().iloc[0])
    path = _cache_path(f"precip_window_{season}_wk{week}")
    cache = {}
    if use_cache and os.path.exists(path) and (time.time() - os.path.getmtime(path)) < _FORECAST_TTL:
        with open(path) as fh:
            cache = json.load(fh)
    out: dict[str, float] = {}
    for _, g in wk.iterrows():
        venue = game_venue(g)
        if venue is None or not game_is_outdoor(g):
            continue
        vkey, lat, lon = venue
        if vkey not in cache:
            try:
                cache[vkey] = open_meteo_game_precip(lat, lon, _kickoff_utc(g))[0]
            except Exception as exc:  # a feed outage must not stop a board build; the log says which game went unread
                logging.getLogger(__name__).warning("rain forecast unavailable for %s: %s", g.get("game_id"), exc)
                continue
        for team in (g["home_team"], g["away_team"]):
            out[team] = float(cache[vkey])
    if use_cache:
        with open(path, "w") as fh:
            json.dump(cache, fh)
    return out


if __name__ == "__main__":
    import sys
    import nflreadpy as nfl
    yr = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
    wk = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    sch = nfl.load_schedules(seasons=[yr]).to_pandas()
    print(f"--- recorded {yr} wk{wk} ---")
    for t, o in sorted(recorded_game_weather(sch, wk).items()):
        print(f"  {t:>4}  {o}")
