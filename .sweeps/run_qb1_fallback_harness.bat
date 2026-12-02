@echo off
rem v2_qb1_probable_starter_fallback harness (2026-10-19): one heavy backtest at a time - waits for the stat-blend capture
rem AND for .sweeps\m6_go (created once the fallback weights are re-checked on the current-model capture).
cd /d E:\NFLScholar
:wait
if exist .sweeps\stat_blend_capture.done if exist .sweeps\m6_go goto go
timeout /t 60 /nobreak >nul
goto wait
:go
python scripts\backtest_component.py --add v2_qb1_probable_starter_fallback --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_qb1_fallback_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_qb1_fallback.done
