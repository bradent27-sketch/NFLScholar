@echo off
rem v2_expected_points_luck harness (2026-10-20): one heavy backtest at a time. Pre-set bar: methodology 2026-10-20.
cd /d E:\NFLScholar
python scripts\backtest_component.py --add v2_expected_points_luck --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_expected_points_luck_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_expected_points_luck.done
