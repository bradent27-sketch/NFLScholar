"""data.ledger_scorecard (2026-10-13): the live track record - each player's last pre-kickoff board, paired pools."""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
pd.options.mode.string_storage = "python"

from data import ledger_scorecard as lsc  # noqa: E402
from data.prediction_ledger import STAT_COLS  # noqa: E402
from data.transforms import score_projected_stats  # noqa: E402

SCHEDULE = pd.DataFrame({
    'game_type': ['REG', 'REG'], 'week': [5, 5],
    'gameday': ['2026-10-08', '2026-10-11'], 'gametime': ['20:15', '13:00'],
    'home_team': ['AAA', 'CCC'], 'away_team': ['BBB', 'DDD'],
})


def _row(player, team, pts, build_ts, pos='WR', market=None, fp=None, **stats):
    rec = {'Player': player, 'Pos': pos, 'Team': team, 'week': 5, 'Model Proj Pts': pts,
           'Raw Model Proj Pts': pts, 'build_ts': pd.Timestamp(build_ts, tz='UTC'),
           'Mkt Market Pts': market, 'Mkt Coverage': 1.0 if market is not None else np.nan, 'FP Proj Pts PPR': fp}
    rec.update(stats)
    return rec


def test_kickoffs_are_eastern_converted_to_utc():
    ko = lsc.kickoffs_utc(SCHEDULE)
    assert ko[(5, 'AAA')] == ko[(5, 'BBB')] == pd.Timestamp('2026-10-09 00:15', tz='UTC')
    assert ko[(5, 'CCC')] == pd.Timestamp('2026-10-11 17:00', tz='UTC')


def test_each_player_gets_his_last_board_before_his_own_kickoff():
    ledger = pd.DataFrame([
        _row('Thursday Guy', 'AAA', 10.0, '2026-10-08 12:00'),
        _row('Thursday Guy', 'AAA', 99.0, '2026-10-10 12:00'),     # built after his Thursday game: never used
        _row('Sunday Guy', 'CCC', 12.0, '2026-10-08 12:00'),
        _row('Sunday Guy', 'CCC', 14.0, '2026-10-10 12:00'),       # Saturday board, before his Sunday game: used
        _row('Late Guy', 'CCC', 7.0, '2026-10-12 12:00'),          # only a post-kickoff board exists
    ])
    ledger['_key'] = ledger['Player']
    picked = lsc.select_pre_kickoff_rows(ledger, lsc.kickoffs_utc(SCHEDULE)).set_index('Player')
    assert picked.at['Thursday Guy', 'Model Proj Pts'] == 10.0 and picked.at['Thursday Guy', 'pre_kickoff']
    assert picked.at['Sunday Guy', 'Model Proj Pts'] == 14.0 and picked.at['Sunday Guy', 'pre_kickoff']
    assert picked.at['Late Guy', 'Model Proj Pts'] == 7.0 and not picked.at['Late Guy', 'pre_kickoff']


def test_infer_scoring_reads_the_mode_off_the_stat_line():
    line = {'targets': 8.0, 'receptions': 6.0, 'receiving_yards': 70.0, 'receiving_tds': 0.5}
    rows = []
    for mode in ('Full PPR', 'Half-PPR'):
        rec = {s: line.get(s, 0.0) for s in STAT_COLS}
        rec['Raw Model Proj Pts'] = score_projected_stats(line, mode)
        rows.append(pd.DataFrame([rec]))
    assert lsc.infer_scoring(rows[0]) == 'Full PPR'
    assert lsc.infer_scoring(rows[1]) == 'Half-PPR'


def test_infer_scoring_reads_the_pre_recal_line_when_the_board_has_one():
    # regression (2026-11-10, audit D0): v2_stat_recal_own_history re-predicts the stat columns after the raw points, so the
    # shipped line no longer reproduces 'Raw Model Proj Pts'; every board from 2026-11-01 on read as unknown and was dropped
    pre = {'targets': 8.0, 'receptions': 6.0, 'receiving_yards': 70.0, 'receiving_tds': 0.5}
    rec = {s: pre.get(s, 0.0) for s in STAT_COLS}
    rec.update({'targets': 7.0, 'receptions': 5.0, 'receiving_yards': 61.0})          # the recal'd columns
    rec.update({f'_pre_recal_{s}': v for s, v in pre.items() if s != 'receiving_tds'})  # no pre column -> the stat itself
    rec['Raw Model Proj Pts'] = score_projected_stats(pre, 'Full PPR')
    frame = pd.DataFrame([rec])
    assert lsc.infer_scoring(frame) == 'Full PPR'
    assert lsc.infer_scoring(frame.drop(columns=[c for c in frame.columns if c.startswith('_pre_recal_')])) is None


def test_infer_scoring_prefers_the_stored_scoring_column():
    frame = pd.DataFrame([{'Raw Model Proj Pts': 999.0, 'targets': 1.0, 'scoring': 'Half-PPR'}])
    assert lsc.infer_scoring(frame) == 'Half-PPR'
    frame['scoring'] = 'not a mode'                                  # unreadable stored value: fall back to inference
    assert lsc.infer_scoring(frame) is None


def test_a_board_with_unknown_scoring_is_kept_and_counted(tmp_path):
    line = {'targets': 8.0, 'receptions': 6.0, 'receiving_yards': 70.0}
    good = _row('Known Guy', 'CCC', 0.0, '2026-10-10 12:00', **line)
    good['Raw Model Proj Pts'] = score_projected_stats(line, 'Full PPR')
    odd = _row('Odd Guy', 'CCC', 9.0, '2026-10-10 12:00', **line)                      # raw points match no mode
    pd.DataFrame([good]).to_parquet(tmp_path / '2026_wk05_a.parquet', index=False)
    pd.DataFrame([odd]).to_parquet(tmp_path / '2026_wk05_b.parquet', index=False)
    stats = pd.DataFrame({'name': ['Known Guy', 'Odd Guy'], 'week': [5, 5], 'targets': [7, 9], 'receptions': [5, 6],
                          'receiving_yards': [60, 80], 'fantasy_points': [6.0, 8.0], 'fantasy_points_ppr': [11.0, 14.0],
                          'season_type': ['REG', 'REG']})
    frame, info = lsc.load_scored_ledger(2026, stats, 'name', SCHEDULE, ledger_dir=str(tmp_path))
    assert info['scoring'] == 'Full PPR' and info['unknown_scoring'] == 1 and info['files'] == 2
    assert set(frame['Player']) == {'Known Guy', 'Odd Guy'}


def test_a_board_built_on_stale_lines_keeps_its_model_but_not_its_market(tmp_path):
    # whole-model audit finding 3 (2026-12-04): weeks 11-12 boards ran on week-10 pick'em lines, so their market side is
    # not scored; the model side and every other file's market still are
    stale_name = sorted(lsc.STALE_MARKET_FILES)[0]
    stale = _row('Stale Guy', 'CCC', 12.0, '2026-10-10 12:00', market=11.0, **{'Mkt receptions': 5.0})
    clean = _row('Clean Guy', 'CCC', 10.0, '2026-10-10 12:00', market=9.0, **{'Mkt receptions': 4.0})
    pd.DataFrame([stale]).to_parquet(tmp_path / stale_name, index=False)
    pd.DataFrame([clean]).to_parquet(tmp_path / '2026_wk05_clean.parquet', index=False)
    stats = pd.DataFrame({'name': ['Stale Guy', 'Clean Guy'], 'week': [5, 5], 'receptions': [6, 3],
                          'fantasy_points': [6.0, 8.0], 'fantasy_points_ppr': [12.0, 11.0], 'season_type': ['REG', 'REG']})
    frame, _ = lsc.load_scored_ledger(2026, stats, 'name', SCHEDULE, ledger_dir=str(tmp_path))
    frame = frame.set_index('Player')
    assert frame.at['Stale Guy', 'model_pts'] == 12.0
    assert np.isnan(frame.at['Stale Guy', 'market_pts']) and np.isnan(frame.at['Stale Guy', 'Mkt receptions'])
    assert frame.at['Clean Guy', 'market_pts'] == 9.0 and frame.at['Clean Guy', 'Mkt receptions'] == 4.0
    assert pd.read_parquet(tmp_path / stale_name).at[0, 'Mkt Market Pts'] == 11.0   # the file itself is not touched


def _scored_frame():
    rng = np.random.default_rng(0)
    recs = []
    for i in range(30):
        actual = float(rng.uniform(2, 25))
        recs.append({'Player': f'P{i}', 'Pos': 'WR', 'week': 5, 'pre_kickoff': True,
                     'model_pts': actual + 3.0, 'market_pts': actual + 1.0 if i < 20 else np.nan,
                     'fp_pts': actual - 2.0, 'actual_pts': actual})
    return pd.DataFrame(recs)


def test_weekly_comparison_is_paired_on_rows_both_sources_have():
    f = _scored_frame()
    comp = lsc.weekly_comparison(f, 'Market', pos='WR', startable=False)
    wk = comp[comp['week'] == 5].iloc[0]
    assert wk['n'] == 20                                  # the 10 rows without a market number are left out
    assert np.isclose(wk['model_rmse'], 3.0) and np.isclose(wk['bench_rmse'], 1.0)
    assert np.isclose(wk['model_bias'], 3.0)
    fp = lsc.weekly_comparison(f, 'FantasyPros', pos='WR', startable=False)
    assert fp[fp['week'] == 5].iloc[0]['n'] == 30
    assert list(comp['week'])[-1] == 'All'


def test_rebuilt_weeks_stay_out_of_the_live_comparison():
    f = _scored_frame()
    f.loc[:, 'pre_kickoff'] = False
    assert lsc.weekly_comparison(f, 'Market', startable=False).empty


def test_disagreement_table_counts_who_was_closer():
    f = pd.DataFrame([
        {'Pos': 'WR', 'pre_kickoff': True, 'model_pts': 15.0, 'market_pts': 10.0, 'actual_pts': 14.0},  # model
        {'Pos': 'WR', 'pre_kickoff': True, 'model_pts': 15.0, 'market_pts': 10.0, 'actual_pts': 9.0},   # market
        {'Pos': 'WR', 'pre_kickoff': True, 'model_pts': 5.0, 'market_pts': 10.0, 'actual_pts': 4.0},    # model
        {'Pos': 'WR', 'pre_kickoff': True, 'model_pts': 10.5, 'market_pts': 10.0, 'actual_pts': 4.0},   # no gap
    ])
    t = lsc.disagreement_table(f, gaps=(2.0,), positions=(None,)).set_index('Side')
    assert t.at['Model higher', 'n'] == 2 and t.at['Model higher', 'Model closer'] == 0.5
    assert t.at['Model lower', 'n'] == 1 and t.at['Model lower', 'Model closer'] == 1.0


def test_line_calls_score_the_side_of_the_market_number():
    f = pd.DataFrame({
        'pre_kickoff': True,
        'receiving_yards': [80.0, 80.0, 50.0, 60.0],
        'Mkt receiving_yards': [70.0, 70.0, 60.0, 60.0],      # last row: no lean
        'actual_receiving_yards': [90.0, 40.0, 30.0, 99.0],
    })
    calls = lsc.line_calls(f, stats=('receiving_yards',)).iloc[0]
    assert calls['n'] == 3 and calls['overs'] == 2 and calls['unders'] == 1
    assert calls['over_hit'] == 0.5 and calls['under_hit'] == 1.0
    assert np.isclose(calls['hit'], 2 / 3)


def test_score_ledger_reads_fantasypros_in_the_scoring_being_scored():
    # regression: it used to take the first 'FP Proj Pts*' column (standard scoring) and score it against PPR
    from scripts.score_ledger import _fp_points_col
    ledger = pd.DataFrame(columns=['FP Proj Pts', 'FP Proj Pts PPR', 'FP Proj Pts Half'])
    assert _fp_points_col(ledger, 'Full PPR') == 'FP Proj Pts PPR'
    assert _fp_points_col(ledger, 'Half-PPR') == 'FP Proj Pts Half'
    assert _fp_points_col(ledger, 'Standard') == 'FP Proj Pts'


def test_a_board_with_the_bet_columns_round_trips(tmp_path):
    # 2026-11-11, audit D1: a file written by build_ledger_frame with medians, lines, prices and P(over) still scores
    from data import prediction_ledger as pl
    model = pd.DataFrame({'Player': ['B Wideout'], 'Pos': ['WR'], 'Team': ['CCC'], 'Opponent': ['DDD'],
                          'targets': [8.0], 'receptions': [6.0], 'receiving_yards': [70.0]})
    model['Raw Model Proj Pts'] = score_projected_stats({'targets': 8.0, 'receptions': 6.0, 'receiving_yards': 70.0}, 'Full PPR')
    model['Model Proj Pts'] = model['Raw Model Proj Pts']
    market = pd.DataFrame({'Player': ['B Wideout'], 'Market Pts': [12.0], 'Coverage': [1.0], 'receiving_yards': [72.0]})
    market.attrs['book_lines'] = pd.DataFrame([{'player': 'B Wideout', 'market': 'receiving_yards', 'provider': 'Pinnacle',
                                               'line': 69.5, 'over_payout': 1.91, 'under_payout': 1.95, 'p_over': 0.505}])
    board = pl.build_ledger_frame(2026, 5, model, market_df=market, scoring='Full PPR')
    board['build_ts'] = pd.Timestamp('2026-10-10 12:00', tz='UTC')
    assert {'Median receiving_yards', 'Line receiving_yards', 'Model P Over receiving_yards'} <= set(board.columns)
    board.to_parquet(tmp_path / '2026_wk05_a.parquet', index=False)
    stats = pd.DataFrame({'name': ['B Wideout'], 'week': [5], 'targets': [7], 'receptions': [5], 'receiving_yards': [60],
                          'fantasy_points': [6.0], 'fantasy_points_ppr': [11.0], 'season_type': ['REG']})
    frame, info = lsc.load_scored_ledger(2026, stats, 'name', SCHEDULE, ledger_dir=str(tmp_path))
    assert info['scoring'] == 'Full PPR' and info['unknown_scoring'] == 0
    assert list(frame['Player']) == ['B Wideout'] and frame['Line receiving_yards'].iloc[0] == 69.5
