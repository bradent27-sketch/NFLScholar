"""data/weather.py provider abstraction + the weekly model's per-STAT weather
redistribution.

Contract:
  * recorded_game_weather reads the schedule's post-game temp/wind/roof and is
    keyed by BOTH teams in a game (it is the game's environment, not a
    stadium property);
  * an indoor game / missing weather / feed down -> empty dict, never a crash;
  * wind pushes pass stats DOWN and QB+RB rush stats UP (a redistribution, not
    a flat penalty), monotone in wind speed, clamped per stat.
"""
import datetime as dt

import numpy as np
import pandas as pd
import pytest

from data import weather as wx
import data.weekly_projections as wp
from data.weekly_projections import weather_stat_multipliers, WEATHER_STAT_CLAMP


def _schedule(rows):
    return pd.DataFrame(rows)


def test_recorded_weather_keys_both_teams_and_reads_roof():
    sch = _schedule([
        {"season": 2024, "week": 12, "home_team": "CLE", "away_team": "PIT",
         "roof": "outdoors", "temp": 36, "wind": 13},
        {"season": 2024, "week": 12, "home_team": "DET", "away_team": "IND",
         "roof": "dome", "temp": None, "wind": None},
    ])
    out = wx.recorded_game_weather(sch, 12)
    assert out["CLE"].wind_mph == 13 and out["PIT"].wind_mph == 13   # game, not stadium
    assert out["CLE"].is_outdoor and out["CLE"].temp_f == 36
    assert not out["DET"].is_outdoor and not out["IND"].is_outdoor


def test_resolve_prefers_recorded_and_never_calls_forecast_when_complete(monkeypatch):
    sch = _schedule([
        {"season": 2024, "week": 5, "home_team": "GB", "away_team": "CHI",
         "roof": "outdoors", "temp": 55, "wind": 9},
    ])

    def _boom(*a, **k):
        raise AssertionError("forecast must not be called when the row is recorded")

    monkeypatch.setattr(wx, "forecast_game_weather", _boom)
    out = wx.resolve_game_weather(sch, 5, allow_forecast=True)
    assert out["GB"].source == "schedule-recorded" and out["GB"].wind_mph == 9


def test_forecast_provider_failure_is_silent():
    class DeadProvider(wx.WeatherProvider):
        name = "dead"

        def fetch(self, lat, lon, when):
            raise RuntimeError("network down")

    sch = _schedule([
        {"season": 2026, "week": 1, "home_team": "BUF", "away_team": "NYJ",
         "roof": "outdoors", "temp": None, "wind": None, "gameday": "2026-09-13",
         "gametime": "13:00"},
    ])
    out = wx.forecast_game_weather(sch, 1, provider=DeadProvider(), use_cache=False)
    assert out["BUF"].wind_mph is None and out["BUF"].temp_f is None  # no crash


def test_open_meteo_parses_a_stubbed_response(monkeypatch):
    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"hourly": {
                "time": ["2026-09-13T16:00", "2026-09-13T17:00", "2026-09-13T18:00"],
                "temperature_2m": [70.0, 68.0, 66.0],
                "wind_speed_10m": [6.0, 19.0, 8.0]}}

    monkeypatch.setattr("requests.get", lambda *a, **k: FakeResp())
    p = wx.OpenMeteoProvider()
    w, t = p.fetch(42.77, -78.79, dt.datetime(2026, 9, 13, 17, 0))
    assert w == 19.0 and t == 68.0   # nearest hour to 17:00


def test_visual_crossing_needs_a_key():
    p = wx.VisualCrossingProvider(api_key=None)
    assert p.fetch(40.0, -80.0, dt.datetime(2026, 1, 1, 13)) == (None, None)


def test_wind_pushes_pass_stats_down_and_leaves_rb_alone():
    m = weather_stat_multipliers("QB", 22, is_outdoor=True)
    assert m["passing_attempts"] < 1.0
    assert m["passing_yards"] < m["passing_completions"] < 1.0   # yards fall fastest
    assert m["passing_tds"] < 1.0
    te = weather_stat_multipliers("TE", 22, is_outdoor=True)
    assert te["receiving_yards"] < 1.0 and te["receptions"] < 1.0
    assert weather_stat_multipliers("RB", 30, is_outdoor=True) == {}   # RB: no measured wind effect


def test_wr_wind_penalty_is_neutral_at_the_shipped_slopes():
    """WR slopes ship at zero (2026-09-02), so wind must not move a WR stat.

    This test previously asserted the opposite - that WR receiving stats fall
    with wind - which was the shipped behaviour when v2_weather_adjustment
    first went in, and was flagged then as its known weak part. The queued
    follow-up sweep found START-WR measured WORSE at every strength tested
    and least bad at zero, so the WR half was switched off. QB and RB carry
    the confirmed win; see WEATHER_WIND_SLOPE's comment for the table.
    """
    wr = weather_stat_multipliers("WR", 22, is_outdoor=True)
    assert wr, "the WR entry should still be PRESENT, just neutral"
    assert all(v == 1.0 for v in wr.values()), wr


def test_wr_wind_mechanism_still_works_if_the_slopes_are_restored(monkeypatch):
    """Zeroed, not deleted - the wiring must still bite if re-enabled."""
    restored = dict(wp.WEATHER_WIND_SLOPE)
    restored["WR"] = {"targets": -0.0026, "receptions": -0.0050,
                      "receiving_yards": -0.0083, "receiving_tds": -0.0100}
    monkeypatch.setattr(wp, "WEATHER_WIND_SLOPE", restored)
    wr = weather_stat_multipliers("WR", 22, is_outdoor=True)
    assert wr["receiving_yards"] < wr["receptions"] < wr["targets"] < 1.0


def test_wind_ignores_temperature():
    warm = weather_stat_multipliers("QB", 20, temp_f=70, is_outdoor=True)
    freezing = weather_stat_multipliers("QB", 20, temp_f=5, is_outdoor=True)
    assert warm == freezing and warm                       # identical, and non-empty
    assert "passing_interceptions" not in warm             # INT is not modelled


def test_wind_neutral_at_or_below_knee_indoor_and_missing():
    assert weather_stat_multipliers("QB", 5, is_outdoor=True) == {}      # at the 5 mph QB knee
    assert weather_stat_multipliers("TE", 7, is_outdoor=True) == {}      # under the 8 mph TE knee
    assert weather_stat_multipliers("QB", 25, is_outdoor=False) == {}    # indoor
    assert weather_stat_multipliers("WR", np.nan, is_outdoor=True) == {}


def test_precip_bucket_thresholds():
    assert wx._precip_bucket(0.0, 0.0) == "dry"
    assert wx._precip_bucket(1.0, 0.0) == "light_rain"
    assert wx._precip_bucket(5.0, 0.0) == "heavy_rain"
    assert wx._precip_bucket(5.0, 2.0) == "snow"          # snowfall wins over rain amount
    assert wx._precip_bucket(None, None) is None


def test_resolve_game_precip_is_dome_none_and_keys_both_teams(monkeypatch):
    sch = _schedule([
        {"season": 2026, "week": 1, "home_team": "BUF", "away_team": "NYJ",
         "roof": "outdoors", "gameday": "2026-09-13", "gametime": "13:00"},
        {"season": 2026, "week": 1, "home_team": "DET", "away_team": "GB",
         "roof": "dome", "gameday": "2026-09-13", "gametime": "13:00"},
    ])
    monkeypatch.setattr(wx, "_open_meteo_precip", lambda lat, lon, when: "heavy_rain")
    out = wx.resolve_game_precip(sch, 1, use_cache=False)
    assert out["BUF"] == "heavy_rain" and out["NYJ"] == "heavy_rain"
    assert out["DET"] is None and out["GB"] is None


def test_wind_is_monotone_and_clamped():
    prev = 2.0
    for w in range(6, 70, 4):
        m = weather_stat_multipliers("QB", w, is_outdoor=True)["passing_yards"]
        assert m <= prev + 1e-9 and m >= WEATHER_STAT_CLAMP[0] - 1e-9
        prev = m
    assert weather_stat_multipliers("QB", 120, is_outdoor=True)["passing_yards"] == pytest.approx(
        WEATHER_STAT_CLAMP[0])

# --- a game played away from the nominal home team's stadium ------------------

def test_game_venue_uses_the_stadium_name_not_the_home_team():
    """PHI @ JAX in week 5 of 2026 is played in London. nflverse still says location="Home" and the JAX stadium_id,
    so only the stadium NAME identifies the venue (2026-10-07)."""
    london = {"home_team": "JAX", "away_team": "PHI", "location": "Home", "stadium_id": "JAX00",
              "stadium": "Tottenham Hotspur Stadium"}
    key, lat, lon = wx.game_venue(london)
    assert key.startswith("venue:") and 51 < lat < 52 and -1 < lon < 1        # Britain, not Florida
    assert wx.game_venue({"home_team": "JAX", "away_team": "PHI", "stadium": "EverBank Stadium"})[0] == "JAX"
    assert wx.game_venue({"home_team": "JAX", "away_team": "PHI"})[0] == "JAX"      # no stadium column at all
    assert wx.game_venue({"home_team": "ZZZ", "stadium": "Somewhere"}) is None       # nothing known: skipped
    mexico = wx.game_venue({"home_team": "MIN", "stadium": "Estadio Banorte"})
    assert mexico[0] != "MIN" and 19 < mexico[1] < 20


def test_forecast_and_precip_fetch_the_venue_the_game_is_played_at(monkeypatch):
    seen = []

    class Recorder(wx.WeatherProvider):
        name = "rec"

        def fetch(self, lat, lon, when):
            seen.append((round(lat), round(lon)))
            return 7.0, 55.0

    sch = _schedule([
        {"season": 2026, "week": 5, "home_team": "JAX", "away_team": "PHI", "roof": "outdoors",
         "stadium": "Tottenham Hotspur Stadium", "gameday": "2026-10-11", "gametime": "09:30"},
        {"season": 2026, "week": 5, "home_team": "GB", "away_team": "CHI", "roof": "outdoors",
         "stadium": "Lambeau Field", "gameday": "2026-10-11", "gametime": "13:00"},
    ])
    out = wx.forecast_game_weather(sch, 5, provider=Recorder(), use_cache=False)
    assert (52, 0) in seen and (44, -88) in seen and (30, -82) not in seen     # London and Green Bay, never Jacksonville
    assert out["PHI"].temp_f == 55.0 and out["JAX"].wind_mph == 7.0

    coords = []
    monkeypatch.setattr(wx, "_open_meteo_precip", lambda lat, lon, when: coords.append((round(lat), round(lon))) or "dry")
    precip = wx.resolve_game_precip(sch, 5, use_cache=False)
    assert (52, 0) in coords and (30, -82) not in coords
    assert precip["PHI"] == "dry" and precip["JAX"] == "dry"


def test_a_fixed_dome_stadium_name_still_resolves_through_the_roof_column():
    """Paris and Munich are open-to-the-sky stadiums the schedule marks as domes; the roof column still wins."""
    sch = _schedule([
        {"season": 2026, "week": 7, "home_team": "NO", "away_team": "PIT", "roof": "dome",
         "stadium": "Stade de France", "gameday": "2026-10-25", "gametime": "09:30"},
    ])
    out = wx.forecast_game_weather(sch, 7, provider=wx.WeatherProvider(), use_cache=False)
    assert not out["NO"].is_outdoor and not out["PIT"].is_outdoor


# --- retractable roofs with no posted roof (2026-10-19, backlog D7) ----------------------------------------------------

def test_a_blank_roof_at_a_retractable_stadium_counts_as_closed():
    for home in ("ARI", "ATL", "DAL", "HOU"):
        assert not wx.game_is_outdoor({"home_team": home, "away_team": "XXX", "roof": None})
        assert not wx.game_is_outdoor({"home_team": home, "away_team": "XXX", "roof": float("nan")})
    # a posted roof always wins, in both directions
    assert wx.game_is_outdoor({"home_team": "DAL", "away_team": "XXX", "roof": "open"})
    assert not wx.game_is_outdoor({"home_team": "GB", "away_team": "XXX", "roof": "dome"})


def test_a_blank_roof_elsewhere_stays_outdoor_and_so_does_an_international_site():
    assert wx.game_is_outdoor({"home_team": "GB", "away_team": "XXX", "roof": float("nan")})
    # Dallas as the nominal home team in London: played at Tottenham, not at AT&T Stadium
    assert wx.game_is_outdoor({"home_team": "DAL", "away_team": "XXX", "roof": float("nan"),
                               "stadium": "Tottenham Hotspur Stadium"})


def test_the_forecast_path_skips_an_unposted_retractable_game(monkeypatch):
    sch = _schedule([
        {"season": 2026, "week": 8, "home_team": "DAL", "away_team": "ARI", "roof": float("nan"),
         "gameday": "2026-10-25", "gametime": "13:00"},
        {"season": 2026, "week": 8, "home_team": "GB", "away_team": "CHI", "roof": float("nan"),
         "gameday": "2026-10-25", "gametime": "13:00"},
    ])
    calls = []

    class Fake(wx.WeatherProvider):
        name = "fake"

        def fetch(self, lat, lon, when_utc):
            calls.append(round(lat))
            return 10.0, 40.0
    out = wx.forecast_game_weather(sch, 8, provider=Fake(), use_cache=False)
    assert not out["DAL"].is_outdoor and not out["ARI"].is_outdoor
    assert out["GB"].is_outdoor and out["GB"].wind_mph == 10.0
    assert calls == [44]                                  # only Green Bay was fetched


# --- game-window precipitation and v2_rain_adjustment (docs/rain_adjustment_2026-12-05.md) -----------------------

class _Resp:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def _two_days(precip_by_index):
    times = [f"2026-12-06T{h:02d}:00" for h in range(24)] + [f"2026-12-07T{h:02d}:00" for h in range(24)]
    precip = [0.0] * 48
    for i, v in precip_by_index.items():
        precip[i] = v
    return {"hourly": {"time": times, "precipitation": precip, "snowfall": [0.0] * 48}}


def test_game_precip_sums_the_three_hours_after_kickoff_across_midnight(monkeypatch):
    """Open-Meteo's value at hour H is the hour ENDING at H: a 22:20 UTC kickoff reads the hours ending 23:00, 00:00, 01:00."""
    seen = {}

    def fake_get(url, params, timeout):
        seen.update(params)
        return _Resp(_two_days({22: 9.0, 23: 1.0, 24: 2.0, 25: 0.5, 26: 7.0}))   # 22:00 is before, 02:00 after
    monkeypatch.setattr("requests.get", fake_get)
    mm, snow = wx.open_meteo_game_precip(36.17, -86.77, dt.datetime(2026, 12, 6, 22, 20))
    assert mm == pytest.approx(3.5) and snow == 0.0
    assert (seen["start_date"], seen["end_date"]) == ("2026-12-06", "2026-12-07")


def test_game_precip_raises_when_an_hour_is_missing(monkeypatch):
    payload = _two_days({})
    payload["hourly"]["precipitation"][24] = None
    monkeypatch.setattr("requests.get", lambda url, params, timeout: _Resp(payload))
    with pytest.raises(ValueError, match="no precipitation"):
        wx.open_meteo_game_precip(36.17, -86.77, dt.datetime(2026, 12, 6, 22, 20))


def test_archived_precip_keys_both_teams_fills_a_finished_week_once_and_refuses_an_unplayed_one(monkeypatch, tmp_path):
    path = tmp_path / "game_precip_archive.parquet"
    pd.DataFrame([{"game_id": "g1", "season": 2025, "week": 13, "home_team": "TEN", "away_team": "WAS", "precip_mm": 4.2},
                  {"game_id": "g2", "season": 2025, "week": 13, "home_team": "CHI", "away_team": "JAX",
                   "precip_mm": 0.0}]).to_parquet(path)
    monkeypatch.setattr(wx, "GAME_PRECIP_ARCHIVE", str(path))
    assert wx.archived_game_precip(2025, 13) == {"TEN": 4.2, "WAS": 4.2, "CHI": 0.0, "JAX": 0.0}

    import data.loaders
    sched = _schedule([
        {"game_id": "g3", "season": 2025, "week": 14, "game_type": "REG", "home_team": "BUF", "away_team": "NYJ",
         "roof": "outdoors", "gameday": "2025-12-07", "gametime": "13:00", "result": 3.0},
        {"game_id": "g4", "season": 2025, "week": 15, "game_type": "REG", "home_team": "BUF", "away_team": "MIA",
         "roof": "outdoors", "gameday": "2025-12-14", "gametime": "13:00", "result": None},
    ])
    monkeypatch.setattr(data.loaders, "load_schedule", lambda season: sched)
    calls = []
    monkeypatch.setattr(wx, "open_meteo_game_precip", lambda lat, lon, when, endpoint=None: calls.append(endpoint) or (2.0, 0.0))
    assert wx.archived_game_precip(2025, 14) == {"BUF": 2.0, "NYJ": 2.0}          # fetched from the ARCHIVED forecasts
    assert calls == [wx.OPEN_METEO_ARCHIVED_FORECAST]
    assert wx.archived_game_precip(2025, 14) == {"BUF": 2.0, "NYJ": 2.0} and len(calls) == 1   # saved: read once
    assert set(pd.read_parquet(path)["week"]) == {13, 14}
    with pytest.raises(ValueError, match="no played games"):
        wx.archived_game_precip(2025, 15)


def test_forecast_precip_skips_domes_and_leaves_out_a_game_it_cannot_read(monkeypatch, caplog):
    sch = _schedule([
        {"season": 2026, "week": 1, "home_team": "BUF", "away_team": "NYJ", "roof": "outdoors",
         "gameday": "2026-09-13", "gametime": "13:00"},
        {"season": 2026, "week": 1, "home_team": "DET", "away_team": "MIN", "roof": "dome",
         "gameday": "2026-09-13", "gametime": "13:00"},
        {"season": 2026, "week": 1, "home_team": "GB", "away_team": "CHI", "roof": "outdoors",
         "gameday": "2026-09-13", "gametime": "16:25"},
    ])

    def fake(lat, lon, when, endpoint=None):
        if lat > 43:                       # Green Bay: the feed is down
            raise RuntimeError("feed down")
        return 4.0, 0.0
    monkeypatch.setattr(wx, "open_meteo_game_precip", fake)
    import logging
    monkeypatch.setattr(logging.root.manager, "disable", logging.NOTSET)   # another module's logging.disable() mutes caplog
    out = wx.forecast_game_precip(sch, 1, use_cache=False)
    assert out == {"BUF": 4.0, "NYJ": 4.0}
    assert "rain forecast unavailable" in caplog.text


def test_rain_cuts_only_the_wet_teams_listed_stats(monkeypatch):
    monkeypatch.setattr(wx, "archived_game_precip", lambda season, week: {"TEN": 3.0, "WAS": 3.0, "CHI": 0.4, "JAX": 0.4})
    wet = wp.wet_forecast_teams(None, 2026, 13, historical=True)
    assert wet == {"TEN", "WAS"}
    board = pd.DataFrame({"Player": ["Q1", "W1", "R1", "Q2"], "Pos": ["QB", "WR", "RB", "QB"],
                          "Team": ["TEN", "WAS", "TEN", "CHI"], "passing_yards": [220.0, np.nan, np.nan, 250.0],
                          "receiving_yards": [0.0, 60.0, 10.0, 0.0], "rushing_attempts": [3.0, 0.0, 15.0, 2.0]})
    factors = {"QB": {"passing_yards": 0.9}, "WR": {"receiving_yards": 0.85}, "RB": {"rushing_attempts": 1.08}}
    out, info = wp.apply_rain_adjustment(board, wet, factors)
    assert out["passing_yards"].tolist()[0] == pytest.approx(198.0) and out["passing_yards"].tolist()[3] == 250.0
    assert out["receiving_yards"].tolist() == pytest.approx([0.0, 51.0, 10.0, 0.0])     # the RB's receiving: not listed
    assert out["rushing_attempts"].tolist() == pytest.approx([3.0, 0.0, 16.2, 2.0])
    assert set(info) == {("Q1", "QB", "TEN"), ("W1", "WR", "WAS"), ("R1", "RB", "TEN")}
