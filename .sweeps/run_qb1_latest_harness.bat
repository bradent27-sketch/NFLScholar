@echo off
rem v2_qb1_latest_game_starter harness (2026-10-13): one heavy backtest at a time. Pre-set bar: methodology 2026-10-13 (night).
cd /d E:\NFLScholar
python scripts\backtest_component.py --add v2_qb1_latest_game_starter --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_qb1_latest_game_starter_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_qb1_latest.done
