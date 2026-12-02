@echo off
rem Calibration audit C6 + C7 (2026-10-20): role-overlay K and defense blowout / RB offense-prior variants, 2021-2025, DEFAULT_FEATURES 60.
rem Waits for the recency capture (one heavy job at a time).
cd /d E:\NFLScholar
:wait
if exist .sweeps\recency_capture.done goto go
timeout /t 60 /nobreak >nul
goto wait
:go
python scripts\capture_stat_blend_traces.py --years 2021,2022,2023,2024,2025 --weeks 3-17 --out .sweeps\matchup_capture.parquet --matchup-variants > .sweeps\matchup_capture.log 2>&1
echo done > .sweeps\matchup_capture.done
