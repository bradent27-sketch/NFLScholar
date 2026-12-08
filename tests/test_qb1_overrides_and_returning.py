import numpy as np
import pandas as pd
import pytest

import data.weekly_projections as wp


# --- dated QB1 overrides --------------------------------------------------------

def _write(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)


def test_legacy_three_column_file_still_reads_as_season_long(tmp_path):
    path = tmp_path / 'qb1.csv'
    _write(path, [{'year': 2026, 'team': 'CHI', 'player': 'Caleb Williams'}])
    table, problem = wp.load_qb1_overrides(2026, path=path)
    assert problem is None
    for week in (1, 9, 18):
        assert wp.qb1_overrides_for_week(table, week)['player'].tolist() == ['Caleb Williams']


def test_week_windows_pick_the_row_in_force(tmp_path):
    path = tmp_path / 'qb1.csv'
    _write(path, [{'year': 2026, 'team': 'WAS', 'player': 'Jayden Daniels', 'from_week': '', 'through_week': 2},
                  {'year': 2026, 'team': 'WAS', 'player': 'Marcus Mariota', 'from_week': 3, 'through_week': ''}])
    table, _ = wp.load_qb1_overrides(2026, path=path)
    assert wp.qb1_overrides_for_week(table, 1)['player'].tolist() == ['Jayden Daniels']
    assert wp.qb1_overrides_for_week(table, 2)['player'].tolist() == ['Jayden Daniels']
    assert wp.qb1_overrides_for_week(table, 3)['player'].tolist() == ['Marcus Mariota']
    assert wp.qb1_overrides_for_week(table, 12)['player'].tolist() == ['Marcus Mariota']


def test_save_with_week_closes_the_previous_choice_instead_of_overwriting_it(tmp_path, monkeypatch):
    monkeypatch.setattr(wp, '_invalidate_weekly_projection_cache', lambda: None)
    path = tmp_path / 'qb1.csv'
    _write(path, [{'year': 2026, 'team': 'CHI', 'player': 'Caleb Williams'}])
    wp.save_qb1_override(2026, 'CHI', 'Case Keenum', path=path, week=3)
    table, _ = wp.load_qb1_overrides(2026, path=path)
    assert wp.qb1_overrides_for_week(table, 2)['player'].tolist() == ['Caleb Williams']
    assert wp.qb1_overrides_for_week(table, 3)['player'].tolist() == ['Case Keenum']
    # A second save in a later week stacks another window; earlier weeks are untouched.
    wp.save_qb1_override(2026, 'CHI', 'Tyson Bagent', path=path, week=4)
    table, _ = wp.load_qb1_overrides(2026, path=path)
    assert [wp.qb1_overrides_for_week(table, w)['player'].tolist() for w in (2, 3, 4, 9)] == [
        ['Caleb Williams'], ['Case Keenum'], ['Tyson Bagent'], ['Tyson Bagent']]
    # Re-saving the same week replaces that week's choice rather than duplicating it.
    wp.save_qb1_override(2026, 'CHI', 'Caleb Williams', path=path, week=4)
    table, _ = wp.load_qb1_overrides(2026, path=path)
    assert wp.qb1_overrides_for_week(table, 4)['player'].tolist() == ['Caleb Williams']
    assert wp.qb1_overrides_for_week(table, 3)['player'].tolist() == ['Case Keenum']


def test_save_through_week_and_clear_from_a_week(tmp_path, monkeypatch):
    monkeypatch.setattr(wp, '_invalidate_weekly_projection_cache', lambda: None)
    path = tmp_path / 'qb1.csv'
    wp.save_qb1_override(2026, 'TB', 'Baker Mayfield', path=path, week=1)
    wp.save_qb1_override(2026, 'TB', 'Jalon Daniels', path=path, week=4, through_week=4)
    table, _ = wp.load_qb1_overrides(2026, path=path)
    assert wp.qb1_overrides_for_week(table, 4)['player'].tolist() == ['Jalon Daniels']
    assert wp.qb1_overrides_for_week(table, 5).empty     # the one-week choice expired, nothing reopened
    assert wp.qb1_overrides_for_week(table, 3)['player'].tolist() == ['Baker Mayfield']
    wp.clear_qb1_override(2026, 'TB', path=path, week=2)
    table, _ = wp.load_qb1_overrides(2026, path=path)
    assert wp.qb1_overrides_for_week(table, 1)['player'].tolist() == ['Baker Mayfield']
    assert wp.qb1_overrides_for_week(table, 2).empty and wp.qb1_overrides_for_week(table, 4).empty


def test_shipped_override_file_is_dated_and_unambiguous():
    table, problem = wp.load_qb1_overrides(2026)
    assert problem is None
    for week in range(1, 19):
        in_force = wp.qb1_overrides_for_week(table, week)
        assert not in_force['team'].duplicated().any(), f'two choices for one team in week {week}'


# --- returning starter -----------------------------------------------------------

def _history(rows):
    out = pd.DataFrame(rows, columns=['name', 'team', 'week', 'weekly_snap_pct'])
    out['position'] = 'QB'
    out['has_snap_match'] = True
    return out


def _resolve(history, as_of_week, out_by_week, prior_share=None, unavailable=(), overrides=None, roster=None):
    current = history.sort_values('week').drop_duplicates('name', keep='last')[['name', 'team']]
    returning = {'out_by_week': out_by_week, 'prior_share': prior_share or {},
                 'roster': roster if roster is not None else pd.DataFrame(columns=['_team', '_key', '_player'])}
    kw = dict(overrides=overrides if overrides is not None else pd.DataFrame(columns=wp.QB1_OVERRIDE_COLUMNS),
              unavailable_players=set(unavailable))
    base = wp.resolve_inseason_qb1s(current, 'name', 'team', history, 'name', 'team', as_of_week, 2026, **kw)
    flag = wp.resolve_inseason_qb1s(current, 'name', 'team', history, 'name', 'team', as_of_week, 2026,
                                    returning=returning, **kw)
    return base, flag


def key(name):
    return wp.clean_name_exact(pd.Series([name])).iloc[0]


def test_injured_week1_starter_reclaims_the_job_when_off_the_report():
    hist = _history([['Starter', 'SEA', 1, 100], ['Fill In', 'SEA', 2, 100], ['Fill In', 'SEA', 3, 100]])
    base, flag = _resolve(hist, 4, {1: set(), 2: {key('Starter')}, 3: {key('Starter')}})
    assert base['by_team']['SEA']['player'] == 'Fill In'
    assert flag['by_team']['SEA']['player'] == 'Starter'
    assert flag['by_team']['SEA']['status'] == 'returning_starter'


def test_starter_who_was_healthy_and_did_not_play_has_lost_the_job():
    hist = _history([['Starter', 'NO', 1, 100], ['Fill In', 'NO', 2, 100], ['Fill In', 'NO', 3, 100]])
    _, flag = _resolve(hist, 4, {2: {key('Starter')}, 3: set()})   # healthy in week 3, still sat
    assert flag['by_team']['NO']['player'] == 'Fill In'


def test_a_fill_in_who_got_hurt_is_not_restored_over_the_current_starter():
    hist = _history([['Starter', 'MIA', 1, 100], ['Fill In', 'MIA', 2, 100],
                     ['Third', 'MIA', 3, 100], ['Third', 'MIA', 4, 100]])
    both = {key('Fill In'), key('Starter')}
    _, flag = _resolve(hist, 5, {2: {key('Starter')}, 3: both, 4: both}, unavailable={'Starter'})
    assert flag['by_team']['MIA']['player'] == 'Third'


def test_still_unavailable_starter_is_not_picked():
    hist = _history([['Starter', 'CIN', 1, 100], ['Fill In', 'CIN', 2, 100]])
    _, flag = _resolve(hist, 3, {2: {key('Starter')}}, unavailable={'Starter'})
    assert flag['by_team']['CIN']['player'] == 'Fill In'


def test_last_years_starter_with_no_snaps_yet_comes_from_the_roster():
    hist = _history([['Fill In', 'ATL', 1, 100], ['Fill In', 'ATL', 2, 100]])
    roster = pd.DataFrame({'_team': ['ATL'], '_key': [key('Prior Starter')], '_player': ['Prior Starter']})
    _, flag = _resolve(hist, 3, {1: {key('Prior Starter')}, 2: {key('Prior Starter')}},
                       prior_share={('ATL', key('Prior Starter')): 0.9}, roster=roster)
    assert flag['by_team']['ATL']['player'] == 'Prior Starter'
    # Last year's starter for ANOTHER team does not count.
    _, flag = _resolve(hist, 3, {1: {key('Prior Starter')}, 2: {key('Prior Starter')}},
                       prior_share={('MIA', key('Prior Starter')): 0.9}, roster=roster)
    assert flag['by_team']['ATL']['player'] == 'Fill In'


def test_override_for_a_player_listed_out_is_skipped_for_that_week():
    hist = _history([['Starter', 'MIN', 1, 100], ['Backup', 'MIN', 2, 100]])
    overrides = pd.DataFrame([{'year': 2026, 'team': 'MIN', 'player': 'Starter', 'from_week': np.nan}])
    base, flag = _resolve(hist, 3, {2: {key('Starter')}}, unavailable={'Starter'}, overrides=overrides)
    assert base['by_team']['MIN']['status'] == 'manual_override'          # legacy: the out player kept QB1
    assert flag['by_team']['MIN']['player'] == 'Backup'
    assert any('listed out/doubtful this week' in w for w in flag['warnings'])


def test_fill_in_override_set_during_the_injury_gives_way_when_the_starter_returns():
    hist = _history([['Starter', 'CHI', 1, 100], ['Starter', 'CHI', 2, 100],
                     ['Fill In', 'CHI', 3, 100], ['Fill In', 'CHI', 4, 100]])
    overrides = pd.DataFrame([{'year': 2026, 'team': 'CHI', 'player': 'Fill In', 'from_week': 3.0}])
    _, flag = _resolve(hist, 5, {3: {key('Starter')}, 4: {key('Starter')}}, overrides=overrides)
    assert flag['by_team']['CHI']['player'] == 'Starter'
    assert any('was set in week 3 while Starter was injured' in w for w in flag['warnings'])
    # An override saved BEFORE the injury is a deliberate choice, not a stale fill-in, and wins.
    overrides = pd.DataFrame([{'year': 2026, 'team': 'CHI', 'player': 'Fill In', 'from_week': 1.0}])
    _, flag = _resolve(hist, 5, {3: {key('Starter')}, 4: {key('Starter')}}, overrides=overrides)
    assert flag['by_team']['CHI']['status'] == 'manual_override'


def test_a_fill_in_saved_for_the_week_being_projected_wins_over_the_returning_starter():
    # 2026 MIN week 14: Wentz listed out weeks 12-13 and off the week-14 report, Cousins saved for week 14
    hist = _history([['Starter', 'MIN', 11, 100], ['Fill In', 'MIN', 12, 100], ['Fill In', 'MIN', 13, 100]])
    out = {12: {key('Starter')}, 13: {key('Starter')}}
    roles = dict(prior_share={('MIN', key('Starter')): 0.9}, overrides=_override('MIN', 'Fill In', 14.0))
    _, flag = _resolve(hist, 14, out, **roles)
    assert flag['by_team']['MIN']['status'] == 'manual_override'
    assert flag['by_team']['MIN']['player'] == 'Fill In'
    assert not flag['warnings']
    # Listed out himself: the choice is still skipped for the week.
    _, flag = _resolve(hist, 14, out, unavailable={'Fill In'}, **roles)
    assert flag['by_team']['MIN']['player'] == 'Starter'


def test_the_re_save_the_warning_asks_for_keeps_the_fill_in():
    hist = _history([['Starter', 'NO', 11, 100], ['Starter', 'NO', 12, 100], ['Fill In', 'NO', 13, 100]])
    roles = dict(prior_share={('NO', key('Starter')): 0.9})
    _, flag = _resolve(hist, 14, {13: {key('Starter')}}, overrides=_override('NO', 'Fill In', 13.0), **roles)
    assert flag['by_team']['NO']['player'] == 'Starter'
    assert any('Re-save the override for week 14 to keep the fill-in' in w for w in flag['warnings'])
    _, flag = _resolve(hist, 14, {13: {key('Starter')}}, overrides=_override('NO', 'Fill In', 14.0), **roles)
    assert flag['by_team']['NO']['player'] == 'Fill In'


# --- the rule only runs once this week's availability report is loaded ------------

def test_returning_rule_is_gated_on_a_loaded_availability_report():
    flag = frozenset({'v2_qb1_returning_starter'})
    # Report loaded (a replay always has one): the rule runs, no warning.
    assert wp.qb1_returning_gate(flag, {'someone': {'plays_probability': 0.0}}, 5) == (True, None)
    # Flag off: nothing to say either way.
    assert wp.qb1_returning_gate(frozenset(), {}, 5) == (False, None)
    # Flag on but no report yet: skipped, and the reason is surfaced.
    use, warning = wp.qb1_returning_gate(flag, {}, 5)
    assert use is False
    assert 'week 5' in warning and 'not applied' in warning


# --- v2_qb1_latest_game_starter (2026-10-13) --------------------------------------------------------------------------

def _resolve_latest(history, as_of_week, out_by_week):
    current = history.sort_values('week').drop_duplicates('name', keep='last')[['name', 'team']]
    returning = {'out_by_week': out_by_week, 'prior_share': {},
                 'roster': pd.DataFrame(columns=['_team', '_key', '_player'])}
    kw = dict(overrides=pd.DataFrame(columns=wp.QB1_OVERRIDE_COLUMNS), unavailable_players=set(), returning=returning)
    shipped = wp.resolve_inseason_qb1s(current, 'name', 'team', history, 'name', 'team', as_of_week, 2026, **kw)
    latest = wp.resolve_inseason_qb1s(current, 'name', 'team', history, 'name', 'team', as_of_week, 2026,
                                      latest_game_signal=True, **kw)
    return shipped, latest


def test_flag_is_registered_and_shipped():
    assert 'v2_qb1_latest_game_starter' in wp.MODEL_FEATURES
    assert 'v2_qb1_latest_game_starter' in wp.DEFAULT_FEATURES


def test_starter_in_his_second_game_back_is_the_starter_not_a_tie():
    # 2025 CIN: Burrow starts, misses weeks 3-4 (listed out), returns week 5 (returning-starter rule), and in week 6
    # both he (week 5) and the fill-in (week 4) have a full-snap last game - a tie that left the team unresolved
    hist = _history([['Starter', 'CIN', 1, 100], ['Starter', 'CIN', 2, 100], ['Fill In', 'CIN', 3, 100],
                     ['Fill In', 'CIN', 4, 100], ['Starter', 'CIN', 5, 100]])
    out = {3: {key('Starter')}, 4: {key('Starter')}, 5: set()}
    shipped, latest = _resolve_latest(hist, 6, out)
    assert shipped['by_team']['CIN']['status'] == 'selection_required'
    assert latest['by_team']['CIN']['player'] == 'Starter'
    assert latest['by_team']['CIN']['status'] == 'observed_current_starter'


def test_a_partial_latest_game_does_not_unseat_the_starter():
    # the starter's own last eligible game is a full start; the backup's relief outing is not a full-snap game
    hist = _history([['Starter', 'KC', 5, 100], ['Starter', 'KC', 6, 98], ['Backup', 'KC', 7, 30]])
    shipped, latest = _resolve_latest(hist, 8, {})
    assert shipped['by_team']['KC']['player'] == latest['by_team']['KC']['player'] == 'Starter'


def test_two_full_starts_in_the_same_week_stay_unresolved():
    hist = _history([['One', 'NYJ', 3, 100], ['Two', 'NYJ', 3, 95]])
    _, latest = _resolve_latest(hist, 4, {})
    assert latest['by_team']['NYJ']['status'] == 'selection_required'


def test_a_single_full_starter_resolves_the_same_either_way():
    hist = _history([['Starter', 'BUF', 1, 100], ['Starter', 'BUF', 2, 100], ['Backup', 'BUF', 2, 5]])
    shipped, latest = _resolve_latest(hist, 3, {})
    assert shipped['by_team']['BUF'] == latest['by_team']['BUF']


# --- v2_qb1_override_yields_to_newer_start (candidate 2026-12-01) ------------------------------------------------------

def _resolve_expiry(history, as_of_week, overrides, out_by_week=None, returning=True):
    current = history.sort_values('week').drop_duplicates('name', keep='last')[['name', 'team']]
    kw = dict(overrides=overrides, unavailable_players=set(), latest_game_signal=True)   # shipped
    if returning:
        kw['returning'] = {'out_by_week': out_by_week or {}, 'prior_share': {},
                           'roster': pd.DataFrame(columns=['_team', '_key', '_player'])}
    off = wp.resolve_inseason_qb1s(current, 'name', 'team', history, 'name', 'team', as_of_week, 2026, **kw)
    on = wp.resolve_inseason_qb1s(current, 'name', 'team', history, 'name', 'team', as_of_week, 2026,
                                  override_expiry_out_by_week=out_by_week or {}, **kw)
    return off, on


def _override(team, player, from_week=np.nan):
    return pd.DataFrame([{'year': 2026, 'team': team, 'player': player, 'from_week': from_week}])


def test_expiry_flag_is_registered_and_shipped():
    assert 'v2_qb1_override_yields_to_newer_start' in wp.MODEL_FEATURES
    assert 'v2_qb1_override_yields_to_newer_start' in wp.DEFAULT_FEATURES


def test_override_gives_way_when_another_qb_started_since_it_took_effect():
    # 2026 BAL: Fagnano chosen from week 9; Brissett started weeks 10 and 11 and the board kept Fagnano
    hist = _history([['Fagnano', 'BAL', 9, 100], ['Brissett', 'BAL', 10, 100], ['Brissett', 'BAL', 11, 100]])
    off, on = _resolve_expiry(hist, 12, _override('BAL', 'Fagnano', 9.0))
    assert off['by_team']['BAL']['status'] == 'manual_override'
    assert on['by_team']['BAL']['player'] == 'Brissett'
    assert on['by_team']['BAL']['status'] == 'observed_current_starter'
    assert any("'Fagnano' was set aside: Brissett started week 11" in w for w in on['warnings'])


def test_whole_season_override_gives_way_too():
    # 2026 LV: Cousins chosen for the season, then moved to MIN; Mendoza's starts were projected 0
    hist = _history([['Cousins', 'LV', 8, 100], ['Mendoza', 'LV', 10, 100]])
    off, on = _resolve_expiry(hist, 11, _override('LV', 'Cousins'))
    assert off['by_team']['LV']['player'] == 'Cousins'
    assert on['by_team']['LV']['player'] == 'Mendoza'


def test_override_saved_for_the_upcoming_week_is_kept():
    # the user re-saves (or newly names) a starter after the latest game: that game was not under the choice
    hist = _history([['Old', 'NYG', 10, 100], ['Old', 'NYG', 11, 100]])
    _, on = _resolve_expiry(hist, 12, _override('NYG', 'New', 12.0))
    assert on['by_team']['NYG']['status'] == 'manual_override'
    assert on['by_team']['NYG']['player'] == 'New'
    assert not any('set aside' in w for w in on['warnings'])


def test_override_kept_when_its_qb_started_the_latest_game():
    hist = _history([['Chosen', 'SF', 10, 100], ['Backup', 'SF', 10, 4], ['Chosen', 'SF', 11, 100]])
    _, on = _resolve_expiry(hist, 12, _override('SF', 'Chosen'))
    assert on['by_team']['SF']['status'] == 'manual_override'


def test_a_relief_appearance_does_not_expire_the_override():
    hist = _history([['Chosen', 'KC', 10, 100], ['Chosen', 'KC', 11, 60], ['Backup', 'KC', 11, 40]])
    _, on = _resolve_expiry(hist, 12, _override('KC', 'Chosen'))
    assert on['by_team']['KC']['status'] == 'manual_override'


def test_expiry_runs_without_the_returning_inputs():
    # the depth-chart control calls the resolver without them
    hist = _history([['Fagnano', 'BAL', 9, 100], ['Brissett', 'BAL', 10, 100]])
    _, on = _resolve_expiry(hist, 11, _override('BAL', 'Fagnano', 9.0), returning=False)
    assert on['by_team']['BAL']['player'] == 'Brissett'


def test_an_injured_starters_override_is_kept():
    # 2026 SEA: Darnold listed out weeks 9-10 while Lock started; back in week 12 (bye in 11). The override holds his job.
    hist = _history([['Darnold', 'SEA', 8, 100], ['Lock', 'SEA', 9, 100], ['Lock', 'SEA', 10, 100]])
    out = {9: {key('Darnold')}, 10: {key('Darnold')}}
    _, on = _resolve_expiry(hist, 12, _override('SEA', 'Darnold'), out_by_week=out)
    assert on['by_team']['SEA']['status'] == 'manual_override'
    assert on['by_team']['SEA']['player'] == 'Darnold'
    # healthy (not listed out) when Lock started the latest game: benched, so the override goes
    _, on = _resolve_expiry(hist, 12, _override('SEA', 'Darnold'), out_by_week={9: {key('Darnold')}})
    assert on['by_team']['SEA']['player'] == 'Lock'


def test_a_newly_named_starter_with_no_snaps_keeps_the_override():
    # 2026 ATL week 3: Penix named over Cooper Rush, who started weeks 1-2; Penix has no snap yet
    hist = _history([['Rush', 'ATL', 1, 100], ['Rush', 'ATL', 2, 100]])
    _, on = _resolve_expiry(hist, 3, _override('ATL', 'Penix'))
    assert on['by_team']['ATL']['status'] == 'manual_override'
    assert on['by_team']['ATL']['player'] == 'Penix'
