@echo off
rem Waits for the QB harness (one heavy backtest at a time), then runs the keep_tds harness.
cd /d E:\NFLScholar
:wait
if exist .sweeps\harness_qb1.done goto go
timeout /t 60 /nobreak >nul
goto wait
:go
python scripts\backtest_component.py --add v2_pass_capacity_keep_tds --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_pass_capacity_keep_tds_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_keeptds.done
