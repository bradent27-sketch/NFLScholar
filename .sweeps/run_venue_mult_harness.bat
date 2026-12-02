@echo off
rem v2_venue_mult harness (2026-10-19): one heavy backtest at a time - waits for the M6 fallback arm.
cd /d E:\NFLScholar
:wait
if exist .sweeps\harness_qb1_fallback.done goto go
timeout /t 60 /nobreak >nul
goto wait
:go
python scripts\backtest_component.py --add v2_venue_mult --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_venue_mult_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_venue_mult.done
