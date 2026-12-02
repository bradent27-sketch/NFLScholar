@echo off
rem Silent games (2026-10-25). Bar: methodology 2026-10-25 (silent games).
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "silent=+v2_silent_games;silent_snapcurve=+v2_silent_games,+v2_silent_participation;silent_snapcurve_lite=+v2_silent_games,+v2_silent_participation,-v2_rb_participation,-v2_backup_te_discount" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\silent_games_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\silent_games_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_silent_games_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_silent_games.done
