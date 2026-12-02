@echo off
rem Calibration audit C14 (2026-10-20): expected-TD blend inputs, 2021-2025. Waits for the C10 harness (one heavy job at a time).
cd /d E:\NFLScholar
:wait
if exist .sweeps\harness_role_confidence_reversed.done goto go
timeout /t 60 /nobreak >nul
goto wait
:go
python scripts\capture_stat_blend_traces.py --years 2021,2022,2023,2024,2025 --weeks 3-17 --out .sweeps\td_capture.parquet --xtd-variants > .sweeps\td_capture.log 2>&1
echo done > .sweeps\td_capture.done
