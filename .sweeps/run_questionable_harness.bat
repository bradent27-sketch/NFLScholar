@echo off
rem v2_questionable_workload harness (2026-10-08): one heavy backtest at a time.
cd /d E:\NFLScholar
python scripts\backtest_component.py --add v2_questionable_workload --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_questionable_workload_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_questionable.done
