@echo off
rem Calibration audit C13 (2026-10-20): QB1 prior-rate blend K variants (+ expected-TD inputs), 2021-2025, DEFAULT_FEATURES 60.
rem Waits for the matchup capture (one heavy job at a time).
cd /d E:\NFLScholar
:wait
if exist .sweeps\matchup_capture.done goto go
timeout /t 60 /nobreak >nul
goto wait
:go
python scripts\capture_stat_blend_traces.py --years 2021,2022,2023,2024,2025 --weeks 3-17 --out .sweeps\qb_blend_capture.parquet --qb-blend-variants --xtd-variants > .sweeps\qb_blend_capture.log 2>&1
echo done > .sweeps\qb_blend_capture.done
