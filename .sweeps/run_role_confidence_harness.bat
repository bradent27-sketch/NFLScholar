@echo off
rem v2_role_confidence_reversed_wrte harness (2026-10-20, audit C10). Pre-set bar: methodology 2026-10-20. Waits for the C1 capture.
cd /d E:\NFLScholar
:wait
if exist .sweeps\alignment_capture.done goto go
timeout /t 60 /nobreak >nul
goto wait
:go
python scripts\backtest_component.py --add v2_role_confidence_reversed_wrte --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_role_confidence_reversed_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_role_confidence_reversed.done
