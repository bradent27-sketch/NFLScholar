"""data/odds_weekly.py: a saved book file from an earlier slate is not read (whole-model audit finding 3, 2026-12-04).

The 2026-11-13 PrizePicks/Underdog files (week 10) fed the week-11 and week-12 market numbers because a saved file always
won over the live fetch, whatever its age."""
import datetime as dt

import pandas as pd

import data.loaders as loaders
import data.odds_weekly as ow
from data.odds_sources import PROP_COLUMNS


def _utc(text):
    return pd.Timestamp(text, tz='UTC')


def _schedule():
    # gameday + gametime are US Eastern; Monday 20:15 ET is Tuesday 01:15 UTC in winter
    games = [(11, '2026-11-23', '20:15'), (12, '2026-11-26', '13:00'), (12, '2026-11-30', '20:15'),
             (13, '2026-12-03', '20:15'), (13, '2026-12-07', '20:15')]
    return pd.DataFrame([{'week': w, 'gameday': d, 'gametime': t, 'home_team': f'H{i}', 'away_team': f'A{i}',
                          'game_type': 'REG'} for i, (w, d, t) in enumerate(games)])


def _props(n=3):
    rows = [{c: None for c in PROP_COLUMNS} for _ in range(n)]
    for i, r in enumerate(rows):
        r.update(provider='PrizePicks', player=f'Player {i}', player_key=f'player{i}', market='receiving_yards',
                 scorable=True, line=40.5 + i, period='game')
    return pd.DataFrame(rows)


def test_slate_start_is_the_last_finished_weeks_final_kickoff(monkeypatch):
    monkeypatch.setattr(loaders, 'load_schedule', lambda year, **kw: _schedule() if year == 2026 else pd.DataFrame())
    # Tuesday after week 12's Monday night game: the week-13 slate began at that kickoff
    assert ow.slate_start(_utc('2026-12-02 12:00')) == _utc('2026-12-01 01:15')
    # Monday evening before that game: still week 12's slate, which began at week 11's Monday night kickoff
    assert ow.slate_start(_utc('2026-11-30 22:00')) == _utc('2026-11-24 01:15')
    monkeypatch.setattr(loaders, 'load_schedule', lambda year, **kw: pd.DataFrame())
    assert ow.slate_start(_utc('2026-12-02 12:00')) is None


def _wire(monkeypatch, saved_at, boundary):
    monkeypatch.setattr(ow, 'WEEKLY_SAVED_SOURCES', {'PrizePicks': ('PrizePicks Weekly', lambda payload: (_props(), None))})
    monkeypatch.setattr(ow, 'load_saved_book_payload', lambda key: {'saved': True})
    monkeypatch.setattr(ow, 'saved_payload_time', lambda key: saved_at)
    monkeypatch.setattr(ow, 'slate_start', lambda now=None: boundary)
    monkeypatch.setattr(ow, 'fetch_prizepicks_lines', lambda season_first=False: (pd.DataFrame(columns=PROP_COLUMNS),
                                                                                  'blocked by Cloudflare'))


def test_a_saved_file_from_an_earlier_slate_is_skipped_and_says_why(monkeypatch):
    _wire(monkeypatch, '2026-11-13T23:06:00+00:00', _utc('2026-12-01 01:15'))
    props, status = ow.fetch_weekly_props(('PrizePicks',))
    s = status['PrizePicks']
    assert props.empty and s['rows'] == 0 and s['source'] == 'live'
    assert 'earlier slate' in s['error'] and 'blocked by Cloudflare' in s['error']
    assert s['stale_saved_at'].startswith('2026-11-13') and 'saved_at' not in s   # prop_record must not date live rows by it


def test_a_saved_file_from_this_slate_still_wins(monkeypatch):
    # saved Tuesday morning, after Monday night: the new slate (2026-11-10 14:20 UTC was one of these)
    _wire(monkeypatch, '2026-12-01T14:20:00+00:00', _utc('2026-12-01 01:15'))
    props, status = ow.fetch_weekly_props(('PrizePicks',))
    s = status['PrizePicks']
    assert len(props) == 3 and s['source'] == 'your saved payload' and s['error'] is None
    assert s['saved_at'].startswith('2026-12-01') and 'stale_saved_at' not in s


def test_a_saved_file_is_not_used_when_its_slate_cannot_be_checked(monkeypatch):
    _wire(monkeypatch, '2026-12-01T14:20:00+00:00', None)
    props, status = ow.fetch_weekly_props(('PrizePicks',))
    assert props.empty and "can't tell" in status['PrizePicks']['error']


def test_pull_log_names_a_skipped_file():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location('pull_props', Path(__file__).resolve().parents[1] / 'scripts' / 'pull_props.py')
    pull_props = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pull_props)
    line = pull_props.describe_status({'PrizePicks': {'rows': 0, 'source': 'live', 'error': 'x',
                                                      'stale_saved_at': '2026-11-13T23:06:00+00:00'}},
                                      now=dt.datetime(2026, 12, 2, tzinfo=dt.timezone.utc))
    assert 'saved file from 2026-11-13 skipped' in line
