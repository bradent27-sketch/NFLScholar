@echo off
rem TD matchup strengths (2026-10-24). Bar: methodology 2026-10-24 (TD matchup).
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --add v2_no_td_matchup,v2_td_matchup_audit,v2_td_matchup_pass_rec_off,v2_td_matchup_half --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\td_matchup_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\td_matchup_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_td_matchup_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_td_matchup.done
