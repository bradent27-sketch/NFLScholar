"""The week a QB1 pick saved from the app applies from: each team's next game, not the league's latest week + 1.

2026 week 14: after Thursday's MIN@NE game loaded, a pick saved on Friday for a team playing Sunday was written from week
15 and never reached the week 14 board.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ui.tabs.depth_charts as dc  # noqa: E402


def _slate(rows):
    return pd.DataFrame(rows, columns=['Week', 'Away', 'Home', 'Played'])


SLATE = _slate([
    (13, 'MIN', 'NE', True), (13, 'NO', 'ATL', True), (13, 'KC', 'LV', True),
    (14, 'MIN', 'NE', True),                                   # Thursday night, final
    (14, 'NO', 'CAR', False), (14, 'ATL', 'TB', False),         # Sunday
    (15, 'KC', 'MIN', False), (15, 'NE', 'NO', False), (15, 'CAR', 'ATL', False), (15, 'TB', 'LV', False),
])


def test_each_team_saves_for_its_own_next_game():
    # NO/CAR/ATL/TB play Sunday: week 14. MIN and NE played Thursday, KC has a week-14 bye: week 15.
    assert dc.next_game_weeks(SLATE) == {'MIN': 15, 'NE': 15, 'NO': 14, 'CAR': 14, 'ATL': 14, 'TB': 14,
                                         'KC': 15, 'LV': 15}


def test_a_team_with_no_game_left_has_no_save_week():
    assert 'LV' not in dc.next_game_weeks(SLATE[SLATE['Week'] < 15])


def test_the_qb1_control_saves_friday_picks_for_this_weeks_game(monkeypatch):
    monkeypatch.setattr(dc, 'season_slate', lambda year: (SLATE, None))
    stats = pd.DataFrame({'name': ['Cousins', 'Cousins', 'Rattler', 'Mayfield'], 'team': ['MIN', 'MIN', 'NO', 'TB'],
                          'position': 'QB', 'week': [13, 14, 13, 13], 'weekly_snap_pct': 100.0, 'has_snap_match': True})
    _, save_weeks = dc.projection_qb1_resolution(2026, stats, 'team', 'name')
    assert save_weeks['NO'] == 14 and save_weeks['TB'] == 14
    assert save_weeks['MIN'] == 15


def test_no_schedule_means_no_save_week(monkeypatch):
    monkeypatch.setattr(dc, 'season_slate', lambda year: (pd.DataFrame(columns=['Week', 'Away', 'Home', 'Played']),
                                                          'The schedule file was empty.'))
    stats = pd.DataFrame({'name': ['Rattler'], 'team': ['NO'], 'position': 'QB', 'week': [13],
                          'weekly_snap_pct': 100.0, 'has_snap_match': True})
    assert dc.projection_qb1_resolution(2026, stats, 'team', 'name')[1] == {}
