"""2026-11-02 UI / display notes: the role-specific matchup multiplier, the Deep Dive game-log columns (result + score, the
opponent's difficulty percentile, team plays), the table centering and the small text helpers."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pd.options.mode.string_storage = "python"

import data.weekly_projections as wp  # noqa: E402
import ui.styling as styling  # noqa: E402
import ui.tabs.rankings as rk  # noqa: E402
from ui.tabs import rankings_games  # noqa: E402


def _stat(projection, multiplier):
    return {'projection': projection, 'matchup_multiplier': multiplier}


def _meta(*players):
    return {'explanations': {(name, pos, team): {'stats': stats} for name, pos, team, stats in players}}


def _board(*rows):
    return pd.DataFrame([{'Player': n, 'Pos': p, 'Team': t, 'Model Proj Pts': pts} for n, p, t, pts in rows])


# ---- 1. the multiplier is the player's own: his stats, weighted by the points they score -----------------------------------

def test_a_running_qb_reads_the_rushing_multiplier_a_pocket_qb_does_not():
    # the same defense: soft against QB rushing (1.30), average against QB passing (1.00)
    runner = {'passing_yards': _stat(250.0, 1.00), 'rushing_yards': _stat(60.0, 1.30)}
    pocket = {'passing_yards': _stat(250.0, 1.00), 'rushing_yards': _stat(5.0, 1.30)}
    meta = _meta(('Runner', 'QB', 'AAA', runner), ('Pocket', 'QB', 'BBB', pocket))
    out = rk._role_matchup_by_player(meta, _board(('Runner', 'QB', 'AAA', 24.0), ('Pocket', 'QB', 'BBB', 17.0)), 'Full PPR')
    assert out[('Runner', 'QB', 'AAA')][0] > out[('Pocket', 'QB', 'BBB')][0] > 1.0
    # worked: points 250 * .04 + 60 * .1 = 16.0 against 250 * .04 + 60 * .1 / 1.3 = 14.615
    assert abs(out[('Runner', 'QB', 'AAA')][0] - 16.0 / (10.0 + 6.0 / 1.3)) < 1e-9
    assert out[('Runner', 'QB', 'AAA')][1] > out[('Pocket', 'QB', 'BBB')][1]


def test_a_slot_receiver_and_a_wide_receiver_get_their_own_allowed_multiplier():
    slot = {'receptions': _stat(6.0, 1.12), 'receiving_yards': _stat(60.0, 1.12)}
    wide = {'receptions': _stat(6.0, 0.94), 'receiving_yards': _stat(60.0, 0.94)}
    meta = _meta(('Slot', 'WR', 'AAA', slot), ('Wide', 'WR', 'BBB', wide))
    out = rk._role_matchup_by_player(meta, _board(('Slot', 'WR', 'AAA', 12.0), ('Wide', 'WR', 'BBB', 12.0)), 'Full PPR')
    assert abs(out[('Slot', 'WR', 'AAA')][0] - 1.12) < 1e-9 and abs(out[('Wide', 'WR', 'BBB')][0] - 0.94) < 1e-9
    assert out[('Slot', 'WR', 'AAA')][1] > out[('Wide', 'WR', 'BBB')][1]


def test_a_back_who_catches_passes_weighs_the_receiving_multiplier_by_the_scoring():
    back = {'rushing_yards': _stat(50.0, 0.90), 'receptions': _stat(5.0, 1.20), 'receiving_yards': _stat(40.0, 1.20)}
    meta = _meta(('Back', 'RB', 'AAA', back))
    full = rk._role_matchup_by_player(meta, _board(('Back', 'RB', 'AAA', 14.0)), 'Full PPR')[('Back', 'RB', 'AAA')][0]
    standard = rk._role_matchup_by_player(meta, _board(('Back', 'RB', 'AAA', 14.0)), 'Standard')[('Back', 'RB', 'AAA')][0]
    assert full > standard                      # a reception is worth a point only in PPR, so the receiving side weighs more


def test_a_defense_that_forces_interceptions_lowers_a_qbs_number():
    base = {'passing_yards': _stat(250.0, 1.0), 'passing_interceptions': _stat(0.8, 1.0)}
    picky = {'passing_yards': _stat(250.0, 1.0), 'passing_interceptions': _stat(0.8, 1.4)}
    meta = _meta(('Base', 'QB', 'AAA', base), ('Picky', 'QB', 'BBB', picky))
    out = rk._role_matchup_by_player(meta, _board(('Base', 'QB', 'AAA', 18.0), ('Picky', 'QB', 'BBB', 18.0)), 'Full PPR')
    assert out[('Picky', 'QB', 'BBB')][0] < 1.0 == out[('Base', 'QB', 'AAA')][0]


def test_the_percentile_ranks_players_of_the_same_position_who_matter():
    meta = _meta(*[(f'WR{i}', 'WR', 'AAA', {'receiving_yards': _stat(60.0, 0.9 + 0.05 * i)}) for i in range(5)],
                 ('Deep', 'WR', 'AAA', {'receiving_yards': _stat(8.0, 1.4)}),     # 0.8 points: left out of the pool
                 ('Back', 'RB', 'AAA', {'rushing_yards': _stat(60.0, 1.4)}))
    board = _board(*[(f'WR{i}', 'WR', 'AAA', 8.0) for i in range(5)], ('Deep', 'WR', 'AAA', 1.0), ('Back', 'RB', 'AAA', 8.0))
    out = rk._role_matchup_by_player(meta, board, 'Full PPR')
    pcts = [out[(f'WR{i}', 'WR', 'AAA')][1] for i in range(5)]
    assert pcts == sorted(pcts) and pcts[0] < 15 and pcts[-1] > 85
    assert out[('Deep', 'WR', 'AAA')][1] == 100.0                  # above everyone who matters
    assert 40 < out[('Back', 'RB', 'AAA')][1] <= 100               # a one-man pool reads itself


def test_a_player_with_no_scored_projection_has_no_multiplier():
    out = rk._role_matchup_by_player(_meta(('Nobody', 'WR', 'AAA', {'targets': _stat(5.0, 1.2)})), _board(), 'Full PPR')
    assert out == {}


def test_the_games_view_tone_is_the_players_own_percentile():
    board = _board(('A', 'QB', 'AAA', 20.0), ('B', 'QB', 'BBB', 20.0), ('C', 'QB', 'CCC', 20.0))
    board['Opponent'] = 'XXX'                                  # one opponent for all of them: the old key gave one number
    board['Availability'] = 1.0
    for stat in ('passing_yards',):
        board[stat] = 250.0
    out = rankings_games.games_board(board, None, {('A', 'QB', 'AAA'): (1.1, 90.0), ('B', 'QB', 'BBB'): (0.9, 10.0)},
                                     lambda *a, **k: a[0])
    assert list(out['Matchup Pct'].iloc[:2]) == [90.0, 10.0] and np.isnan(out['Matchup Pct'].iloc[2])


# ---- 6. the Deep Dive game log ---------------------------------------------------------------------------------------------

def test_result_and_score_are_one_cell():
    assert rk._result_score('W', '59-37') == 'W 59-37'
    assert rk._result_score('', '10-24') == 'L 10-24'          # no result from the schedule: read off the score
    assert rk._result_score('', '17-17') == 'T 17-17'
    assert rk._result_score('W', rk.NO_SCORE) == rk.NO_SCORE


def test_allowed_tone_is_green_when_the_defense_allowed_more_than_the_offenses_own_average():
    tone = rk._allowed_tone([12.0, 8.0, 10.0, 3.0, 5.0], [10.0, 10.0, 10.0, 0.0, np.nan])
    assert tone[0] > 1.0 > tone[1] and abs(tone[2] - 1.0) < 1e-9
    assert tone[3] is None and tone[4] is None                  # no baseline to compare with: no colour
    assert 0.8 < min(t for t in rk._allowed_tone([0.0, 100.0], [10.0, 10.0])) and max(rk._allowed_tone([0.0, 100.0], [10.0, 10.0])) < 1.2


def test_matchup_blend_text_says_the_weights_and_nothing_else():
    assert rk._matchup_blend_text({'current_weight': 0.37}, 2026) == '2026 37% + 2025 63%'
    assert rk._matchup_blend_text({'current_weight': 1.0}, 2026) == '2026 only'
    assert rk._matchup_blend_text({'current_weight': 0.0}, 2026) == '2025 only (no 2026 games yet)'
    assert rk._matchup_blend_text({'source': 'old text'}, 2026) == 'old text'


def _games(**extra):
    rows = [{'name': 'P', 'team': 'AAA', 'week': 1, 'opponent_team': 'XXX', 'passing_yards': 200.0, 'passing_interceptions': 1.0,
             'weekly_snap_pct': 98.0, 'game_id': '2026_01_XXX_AAA'},
            {'name': 'P', 'team': 'AAA', 'week': 2, 'opponent_team': 'YYY', 'passing_yards': 300.0, 'passing_interceptions': 0.0,
             'weekly_snap_pct': 90.0, 'game_id': '2026_02_AAA_YYY'}]
    return pd.DataFrame(rows)


def test_game_log_carries_the_opponents_difficulty_percentile_and_the_teams_plays():
    matrix = pd.DataFrame({'passing_yards': [1.2, 0.8, 1.0], 'passing_interceptions': [1.3, 0.7, 1.0]},
                          index=['XXX', 'YYY', 'ZZZ'])
    plays = pd.DataFrame({'team': ['AAA', 'AAA'], 'week': [1, 2], 'plays': [71.0, 58.0]})
    log = wp._build_player_stat_game_log(_games(), 'name', ['passing_yards', 'passing_interceptions'], matrix,
                                         team_col='team', team_plays=plays)['P']
    assert list(log['_matchup_pct_passing_yards']) == [100.0, 0.0]          # XXX the softest, YYY the toughest
    assert list(log['_matchup_pct_passing_interceptions']) == [0.0, 100.0]  # more interceptions forced = the TOUGHER matchup
    assert list(log['_team_plays']) == [71.0, 58.0]
    assert list(log['weekly_snap_pct']) == [98.0, 90.0]


def test_game_log_without_plays_or_a_matrix_still_builds():
    log = wp._build_player_stat_game_log(_games(), 'name', ['passing_yards'], pd.DataFrame(), team_col='team')['P']
    assert log['_team_plays'].isna().all() and '_matchup_pct_passing_yards' not in log.columns


# ---- 2/3. every table is centered -------------------------------------------------------------------------------------------

def test_centered_column_config_adds_alignment_and_respects_what_is_there():
    import streamlit as st
    frame = pd.DataFrame({'a': [1], 'b': ['x'], 'c': [2], 'd': [3], 'e': [4], 'f': [5]})
    config = {'a': st.column_config.NumberColumn(format='%.1f'), 'b': 'Bee', 'c': st.column_config.Column(alignment='right'),
              'd': st.column_config.ProgressColumn(min_value=0, max_value=9), 'e': None}
    out = styling._centered_column_config(frame, config)
    assert out['a']['alignment'] == 'center' and out['a']['type_config']['format'] == '%.1f'
    assert out['b'] == {'label': 'Bee', 'alignment': 'center'}
    assert out['c']['alignment'] == 'right'                                    # a chosen alignment stays
    assert 'alignment' not in out['d']                                        # a type with no alignment option is left alone
    assert out['e'] is None                                                   # a hidden column stays hidden
    assert out['f'] == {'alignment': 'center'}                                # no entry: one is made


def test_centered_column_config_reads_a_styler_and_leaves_the_index_alone():
    frame = pd.DataFrame({'a': [1.0]}, index=pd.Index(['Player One'], name='Player'))
    out = styling._centered_column_config(frame.style, None)
    assert out == {'a': {'alignment': 'center'}}


def test_st_dataframe_is_wrapped_once_and_still_passes_everything_through(monkeypatch):
    import streamlit as st
    seen = {}
    monkeypatch.setattr(st, 'dataframe', lambda data=None, *a, **k: seen.update(data=data, a=a, k=k))
    monkeypatch.setattr(st, 'html', lambda *a, **k: None)
    styling.install_table_defaults()
    wrapped = st.dataframe
    styling.install_table_defaults()
    assert st.dataframe is wrapped                                            # not wrapped twice
    frame = pd.DataFrame({'a': [1]})
    st.dataframe(frame, width='stretch', height=120, hide_index=True)
    assert seen['k']['column_config'] == {'a': {'alignment': 'center'}} and seen['k']['hide_index'] is True
    assert seen['k']['height'] == 120 and seen['data'] is frame


# ---- the rendered Deep Dive player log ----------------------------------------------------------------------------------------

def test_deep_dive_player_log_columns_and_average_row(monkeypatch):
    captured = []
    monkeypatch.setattr(rk, 'refine_snap_pct', lambda player, year, weeks, stored: stored)
    monkeypatch.setattr(rk, 'render_game_table', lambda styled, entries, **kw: captured.append((styled, kw)))
    monkeypatch.setattr(rk, 'score_entries', lambda *a, **k: [None, None, None])
    monkeypatch.setattr(rk, 'score_texts', lambda entries: ['—'] * len(entries))
    monkeypatch.setattr(rk.st, 'markdown', lambda *a, **k: None)
    monkeypatch.setattr(rk.st, 'caption', lambda *a, **k: None)
    games = [
        {'week': 1, 'opponent_team': 'HOU', '_team_score': 36, '_opp_score': 31, '_result': 'W', 'passing_yards': 250.0,
         '_defadj_passing_yards': 240.0, '_matchup_pct_passing_yards': 65.0, 'weekly_snap_pct': 100.0, '_team_plays': 52.0},
        {'week': 2, 'opponent_team': 'DET', '_team_score': 26, '_opp_score': 29, '_result': 'L', 'passing_yards': 300.0,
         '_defadj_passing_yards': 310.0, '_matchup_pct_passing_yards': 25.0, 'weekly_snap_pct': 80.0, '_team_plays': 70.0},
        {'week': 3, 'opponent_team': 'LAC', '_team_score': 10, '_opp_score': 10, '_result': 'T', 'passing_yards': 200.0,
         '_defadj_passing_yards': 200.0, '_matchup_pct_passing_yards': 45.0, 'weekly_snap_pct': 0.0, '_team_plays': 60.0},
    ]
    detail = {'player': 'P', 'team': 'AAA', 'opponent': 'BBB', 'target_week': 4, 'as_of_week': 4, 'season_year': 2026,
              'stats': {'passing_yards': {}}}
    rk._render_stat_deep_dive(detail, 'passing_yards', {2026: games}, {}, 2026)
    styled, kwargs = captured[0]
    frame = styled.data
    assert list(frame.columns) == ['Week', 'Opponent', 'Score', 'Matchup %', 'Snap %', 'Team plays', 'Raw Passing Yards',
                                   'Defense-adj Passing Yards', 'Included']
    assert list(frame['Score'][:3]) == ['W 36-31', 'L 26-29', 'T 10-10']             # the result leads the score
    assert list(frame['Matchup %'][:3]) == ['65', '25', '45'] and frame['Matchup %'].iloc[-1] == '45'
    snap = [_snap_text(v) for v in frame['Snap %']]
    assert snap == ['100.0%', '80.0%', None, '90.0%']                    # a bar with one decimal; a recorded 0 is no data
    assert list(frame['Team plays'][:3]) == ['52', '70', '60'] and frame['Team plays'].iloc[-1] == '61'
    assert frame['Week'].iloc[-1] == 'AVG'
    assert set(kwargs['column_config']) == {'Matchup %', 'Snap %', 'Team plays'}
    assert kwargs['column_config']['Snap %']['type_config']['type'] == 'image'


def _svg(uri):
    import base64
    return base64.b64decode(uri.split(',', 1)[1]).decode()


def _snap_text(uri):
    if not isinstance(uri, str):                                                   # None / NaN: a blank cell
        return None
    s = _svg(uri)
    return s[s.index("text-anchor='end'>") + len("text-anchor='end'>"):].split('<', 1)[0]


def test_snap_share_tenths_come_from_the_raw_counts_only_when_they_agree(monkeypatch):
    from data import loaders
    raw = pd.DataFrame({
        'game_id': ['g1'] * 4 + ['g2'] * 2, 'game_type': 'REG', 'week': [1, 1, 1, 1, 2, 2],
        'player': ['Tackle', 'Wide Out', 'Wide Out', 'Tight End', 'Tackle', 'Wide Out'],
        'team': ['AAA', 'AAA', 'BBB', 'AAA', 'AAA', 'AAA'],          # a namesake on another team in week 1
        'offense_snaps': [55, 43, 20, 30, 60, 50], 'defense_snaps': 0,
    })
    monkeypatch.setattr(loaders, '_load_snap_counts_raw', lambda year: raw)
    loaders.exact_snap_pct.clear()
    table = loaders.exact_snap_pct(2099)
    loaders.exact_snap_pct.clear()
    monkeypatch.setattr(loaders, 'exact_snap_pct', lambda year: table)
    out = loaders.refine_snap_pct('Wide Out', 2099, [1, 2, 3], [78.0, 83.0, 50.0])
    assert round(out[0], 1) == 78.2                     # 43 of 55; the namesake's 20 of 20 (100) does not agree with 78
    assert round(out[1], 1) == 83.3 and out[2] == 50.0  # 50 of 60; no raw row for week 3 keeps the stored value
    assert loaders.refine_snap_pct('Wide Out', 2099, [1], [60.0]) == [60.0]       # disagrees -> stored


def test_snap_bar_is_out_of_100_with_one_decimal_at_a_fixed_place():
    from ui.charts import snap_bar_data_uri
    a, b = _svg(snap_bar_data_uri(48.26)), _svg(snap_bar_data_uri(100.0))
    assert '48.3%' in a and '100.0%' in b
    assert snap_bar_data_uri(None) is None and snap_bar_data_uri(float('nan')) is None
    anchor = lambda s: s[s.index("<text x='") + 9:].split("'", 1)[0]
    assert anchor(a) == anchor(b)                                                  # the numbers line up
    fill = lambda s: float(s.split('<rect')[2].split("width='")[1].split("'")[0])
    assert abs(fill(a) - 0.4826 * fill(b)) < 0.1 and fill(_svg(snap_bar_data_uri(130.0))) == fill(b)


def test_deep_dive_player_log_without_the_new_fields_keeps_the_old_layout(monkeypatch):
    captured = []
    monkeypatch.setattr(rk, 'render_game_table', lambda styled, entries, **kw: captured.append(styled))
    monkeypatch.setattr(rk, 'score_entries', lambda *a, **k: [None])
    monkeypatch.setattr(rk, 'score_texts', lambda entries: ['—'] * len(entries))
    monkeypatch.setattr(rk.st, 'markdown', lambda *a, **k: None)
    monkeypatch.setattr(rk.st, 'caption', lambda *a, **k: None)
    games = [{'week': 1, 'opponent_team': 'HOU', '_team_score': 36, '_opp_score': 31, '_result': 'W', 'passing_yards': 250.0,
              '_defadj_passing_yards': 240.0}]
    detail = {'player': 'P', 'team': 'AAA', 'opponent': 'BBB', 'target_week': 4, 'as_of_week': 4, 'season_year': 2026,
              'stats': {'passing_yards': {}}}
    rk._render_stat_deep_dive(detail, 'passing_yards', {2026: games}, {}, 2026)
    assert list(captured[0].data.columns) == ['Week', 'Opponent', 'Score', 'Raw Passing Yards', 'Defense-adj Passing Yards',
                                              'Included']


# ---- quiet_note: a dim dropdown, safe to repeat and to nest ----------------------------------------------------------------

class _NoteSt:
    def __init__(self, refuse_expanders=False):
        self.session_state = {}
        self.refuse = refuse_expanders
        self.keys, self.markdown_calls = [], []

    def expander(self, label, expanded=False, key=None, **kwargs):
        if self.refuse:
            raise RuntimeError('Expanders may not be nested inside other expanders.')
        self.keys.append(key)
        import contextlib
        return contextlib.nullcontext()

    def markdown(self, text, *a, **k):
        self.markdown_calls.append((text, k))

    def caption(self, text, *a, **k):
        self.markdown_calls.append((text, {}))


def test_quiet_note_keys_are_unique_when_the_same_note_repeats(monkeypatch):
    import ui.components as components
    fake = _NoteSt()
    monkeypatch.setattr(components, 'st', fake)
    for _ in range(3):
        components.quiet_note('The same long explanation.', 'Details')
    assert len(set(fake.keys)) == 3 and all(k.startswith('quiet_note_') for k in fake.keys)


def test_quiet_note_inside_an_expander_becomes_a_plain_details_block(monkeypatch):
    import ui.components as components
    fake = _NoteSt(refuse_expanders=True)
    monkeypatch.setattr(components, 'st', fake)
    components.quiet_note('Explain **this**.', 'What <b>it</b> means')
    text, kwargs = fake.markdown_calls[0]
    assert text.startswith('<details><summary>What &lt;b&gt;it&lt;/b&gt; means</summary>') and 'Explain **this**.' in text
    assert kwargs == {'unsafe_allow_html': True}


def test_a_sortable_share_bar_sorts_by_its_value_as_text():
    from urllib.parse import unquote
    from ui.charts import snap_bar_data_uri
    values = [98.4, 7.0, 100.0, 61.25, 0.0]
    uris = [snap_bar_data_uri(v, sortable=True) for v in values]
    assert [values[uris.index(u)] for u in sorted(uris)] == sorted(values)
    assert '98.4%' in unquote(uris[0]) and '#' not in uris[0]
    assert '93%' in _svg(snap_bar_data_uri(93.2, decimals=0))


class _MarkdownSt:
    def __init__(self):
        self.calls = []

    def markdown(self, text, *a, **k):
        self.calls.append(text)


_STAGE_COLS = ['Stat', 'Previous Avg', 'Previous Adj Avg', 'Player Projection', 'Defense multiplier', 'Vacancy Δ',
               'Projected value', 'Market avg']


def test_bridge_strip_shows_each_step_hides_a_flat_one_and_nets_the_ends():
    from ui.charts import bridge_strip
    strip = bridge_strip(_STAGE_COLS, {'Previous Avg': 21.7, 'Player Projection': 26.0, 'Defense multiplier': 24.9,
                                       'Vacancy Δ': 24.9, 'Projected value': 24.9})
    assert strip['Previous Avg'] == ('start', None)
    assert strip['Previous Adj Avg'] == ('track', None)        # not a level column: the track runs through it
    assert strip['Player Projection'][0] == 'step' and abs(strip['Player Projection'][1] - 4.3) < 1e-9
    assert strip['Defense multiplier'][0] == 'step' and abs(strip['Defense multiplier'][1] + 1.1) < 1e-9
    assert strip['Vacancy Δ'] == ('track', None)               # a flat step is not drawn
    assert strip['Projected value'][0] == 'end' and abs(strip['Projected value'][1] - 3.2) < 1e-9
    assert 'Stat' not in strip and 'Market avg' not in strip    # outside the chain: blank cells
    assert bridge_strip(_STAGE_COLS, {'Previous Avg': 10.0}) == {}


def test_stage_table_is_one_html_table_with_the_strip_as_its_last_row(monkeypatch):
    import ui.charts as charts
    fake = _MarkdownSt()
    monkeypatch.setattr(charts, 'st', fake)
    display = pd.DataFrame([['Targets', '7.0', '7.0', '7.5', '1.04×', '+0.0', '7.8', '7.2'],
                            ['Fantasy points at this stage', '21.7 pts', '20.0 pts', '26.0 pts', '24.9 pts',
                             '24.9 pts', '24.9 pts', '—']], columns=_STAGE_COLS)
    styles = pd.DataFrame('', index=display.index, columns=_STAGE_COLS)
    strip = charts.bridge_strip(_STAGE_COLS, {'Previous Avg': 21.7, 'Player Projection': 26.0,
                                              'Defense multiplier': 24.9, 'Projected value': 24.9})
    charts.render_stage_table(display, styles, strip)
    html_text = fake.calls[0]
    assert '\n' not in html_text                    # an indented line would turn into a markdown code block
    assert html_text.count('<tr>') == 4             # header, 2 rows, the strip
    strip_row = html_text.rsplit('<tr>', 1)[1]
    assert strip_row.count('<td') == len(_STAGE_COLS)                          # one cell under every column
    assert '>+4.3<' in strip_row and '>-1.1<' in strip_row and '>+3.2 net<' in strip_row
    fake.calls.clear()
    charts.render_stage_table(display, styles, {})
    assert fake.calls[0].count('<tr>') == 3         # no chain, no strip row


def _alignment_detail(candidate_available):
    return {
        'position': 'WR', 'player': 'Sample WR',
        'role': {'alignment_available': True, 'alignment_defense_candidate_available': candidate_available,
                 'alignment_defense_reason': 'thin evidence', 'alignment_defense_blend_mode': 'slot_wide_inline',
                 'slot_alignment_rate': 0.3, 'wide_alignment_rate': 0.6, 'inline_alignment_rate': 0.1,
                 'source_week_count': 4, 'source_weeks': '1-4', 'alignment_confidence': 0.5,
                 'alignment_defense_targets_candidate_multiplier': 1.1,
                 'alignment_defense_receptions_candidate_multiplier': 1.1,
                 'alignment_defense_yards_candidate_multiplier': 1.1},
        'stats': {'targets': {'blended_rate': 6.0}, 'receptions': {'blended_rate': 4.0},
                  'receiving_yards': {'blended_rate': 45.0}},
    }


def test_alignment_rows_carry_their_snap_share_as_a_bar(monkeypatch):
    captured = []
    monkeypatch.setattr(rk.st, 'markdown', lambda *a, **k: None)
    monkeypatch.setattr(rk.st, 'caption', lambda *a, **k: None)
    monkeypatch.setattr(rk.st, 'dataframe', lambda frame, *a, **k: captured.append((frame, k)))
    monkeypatch.setattr(rk, 'style_plain_dataframe', lambda frame, *a, **k: frame)
    for available, n_rows in ((True, 4), (False, 3)):
        captured.clear()
        rk._render_alignment_mix(_alignment_detail(available))
        frame, kwargs = captured[0]
        assert list(frame.columns[:2]) == ["Sample WR's Splits", 'Snap %'] and len(frame) == n_rows
        assert [_snap_text(v) for v in frame['Snap %'][:3]] == ['30.0%', '60.0%', '10.0%']
        assert kwargs['column_config']['Snap %']['type_config']['type'] == 'image'
    assert frame.columns.tolist() == ["Sample WR's Splits", 'Snap %']       # neutral case: just the mix
    rk._render_alignment_mix(_alignment_detail(True))
    assert captured[-1][0]['Snap %'].iloc[-1] == ''                        # the Blend row has no bar (not "None")


def test_deep_dive_raw_stat_is_shaded_against_his_own_average(monkeypatch):
    tones = []
    original = rk._style_log_table
    monkeypatch.setattr(rk, '_style_log_table',
                        lambda df, *a, **k: tones.append(k.get('tone_cols')) or original(df, *a, **k))
    monkeypatch.setattr(rk, 'render_game_table', lambda *a, **k: None)
    monkeypatch.setattr(rk, 'score_entries', lambda *a, **k: [None] * 4)
    monkeypatch.setattr(rk, 'score_texts', lambda entries: ['—'] * len(entries))
    monkeypatch.setattr(rk.st, 'markdown', lambda *a, **k: None)
    monkeypatch.setattr(rk.st, 'caption', lambda *a, **k: None)
    games = [{'week': w, 'opponent_team': 'HOU', '_team_score': 20, '_opp_score': 17, 'passing_yards': y,
              '_defadj_passing_yards': y,
              '_player_history_eligible': w != 4, '_player_history_reason': 'relief' if w == 4 else ''}
             for w, y in ((1, 250.0), (2, 300.0), (3, 200.0), (4, 50.0))]
    detail = {'player': 'P', 'team': 'AAA', 'opponent': 'BBB', 'target_week': 5, 'as_of_week': 5, 'season_year': 2026,
              'stats': {'passing_yards': {}}}
    rk._render_stat_deep_dive(detail, 'passing_yards', {2026: games}, {}, 2026)
    shade = tones[0]['Raw Passing Yards']
    # the average is 250 over the three included games; the excluded relief game does not pull it down
    assert shade[0] == 1.0 and abs(shade[1] - 1.05) < 1e-9 and abs(shade[2] - 0.95) < 1e-9
    assert abs(shade[3] - 0.85) < 1e-9 and shade[4] is None              # 50 yards: full red; the AVG row plain


def test_role_meters_keep_the_shares_decimal_and_skip_missing_values(monkeypatch):
    import ui.charts as charts
    fake = _MarkdownSt()
    monkeypatch.setattr(charts, 'st', fake)
    charts.render_meter_row([('Expected snaps', 0.912), ('Target share', 0.368, 1), ('Carry share', float('nan'), 1)],
                            ['ADOT: 8.0'])
    html_text = fake.calls[0]
    assert '>91%</b>' in html_text and '>36.8%</b>' in html_text and 'Carry share' not in html_text
    assert 'ADOT: 8.0' in html_text
