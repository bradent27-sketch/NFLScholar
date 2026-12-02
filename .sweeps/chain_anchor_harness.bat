@echo off
rem Waits for the pace-cap ablation harness (one heavy backtest at a time), then runs the season-anchor harness.
cd /d E:\NFLScholar
:wait
if exist .sweeps\harness_pacecap_full.done goto go
timeout /t 60 /nobreak >nul
goto wait
:go
python scripts\backtest_component.py --add v2_season_anchor --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_season_anchor_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_anchor.done
