"""A running app picks up new stats (2026-12-08). Every cache built on the season stats was keyed on the year alone, so an app left
running since Sunday built its week 14 board without Sunday's games. The caches now follow the load (data.transforms.stats_key)."""
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import data.historical_availability as ha  # noqa: E402
import data.loaders as ld  # noqa: E402
import data.transforms as tr  # noqa: E402

YEAR = 2099


def _raw(last_week):
    """Two receivers on opposite teams, one row a week."""
    return pd.DataFrame([{
        'player_id': pid, 'player_display_name': name, 'team': team, 'opponent_team': opp, 'position': 'WR', 'season': YEAR,
        'season_type': 'REG', 'week': week, 'targets': 8, 'receptions': 5, 'receiving_yards': 60.0, 'receiving_tds': 0,
    } for week in range(1, last_week + 1)
        for pid, name, team, opp in (('1', 'A Receiver', 'KC', 'LA'), ('2', 'B Receiver', 'LA', 'KC'))])


@pytest.fixture
def feed(tmp_path, monkeypatch):
    """The stats feed: feed(week) publishes stats through ``week`` and lets the loader's hour run out."""
    def down(*_a, **_k):
        raise RuntimeError('network down')
    monkeypatch.chdir(tmp_path)                                  # no local csv or data/cache copy is read or written
    monkeypatch.setattr(ld.nflreadpy, 'load_rosters', down)
    monkeypatch.setattr(ld.nflreadpy, 'load_snap_counts', down)

    def publish(week):
        monkeypatch.setattr(ld, '_load_raw_weekly_stats', lambda year: _raw(week))
        ld.load_year_data.clear()
    yield publish
    ld.load_year_data.clear()


def _receptions(table):
    return float(table.loc[table['player_display_name'] == 'A Receiver', 'receptions'].sum())


def test_a_new_week_reaches_the_scored_stats(feed):
    feed(12)
    assert tr.load_and_merge_data(YEAR)[0]['week'].max() == 12
    feed(13)
    assert tr.load_and_merge_data(YEAR)[0]['week'].max() == 13


def test_a_new_week_reaches_the_tables_built_on_the_stats(feed):
    games = []
    for week in (12, 13):
        feed(week)
        stats, _team_col, name_col, _ = tr.load_and_merge_data(YEAR)
        table = tr.precompute_league_percentiles(stats, name_col, YEAR)
        games.append(int(table.loc[table[name_col] == 'A Receiver', 'games_played'].iloc[0]))
    assert games == [12, 13]


def test_the_same_load_is_scored_once(feed, monkeypatch):
    feed(12)
    tr.load_and_merge_data(YEAR)
    monkeypatch.setattr(tr, 'calculate_percentile_qualified', lambda *a, **k: pytest.fail('scored twice'))
    tr.load_and_merge_data(YEAR)


def test_points_allowed_follows_the_scoring_format(feed):
    feed(12)
    allowed = {mode: tr.build_points_allowed_matrix(tr.load_and_merge_data(YEAR, mode)[0], YEAR).set_index('Team')['WR']['LA']
               for mode in ('Full PPR', 'Standard')}
    assert allowed['Full PPR'] == pytest.approx(11.0) and allowed['Standard'] == pytest.approx(6.0)


def test_a_frame_with_no_version_is_known_by_its_contents():
    a, b = _raw(2), _raw(2)
    assert tr.stats_key(a) == tr.stats_key(b)
    b.loc[0, 'receiving_yards'] = 61.0                           # a stat correction: same rows, one number moved
    assert tr.stats_key(a) != tr.stats_key(b)


def test_nflreadpy_files_expire_no_later_than_our_own_copies():
    """Else a 6-hourly refresh is handed nflreadpy's day-old file and saves it as new."""
    from nflreadpy.config import CacheMode, get_config
    assert get_config().cache_mode == CacheMode.FILESYSTEM
    assert get_config().cache_duration <= ha.CACHE_MAX_AGE_HOURS * 3600
