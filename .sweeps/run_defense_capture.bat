@echo off
rem Calibration audit C2-C5 (2026-10-20): traces + board + defense-profile variants, current defaults (59). One heavy job at a time.
cd /d E:\NFLScholar
python scripts\capture_stat_blend_traces.py --years 2021,2022,2023,2024,2025 --weeks 3-17 --out .sweeps\defense_capture.parquet --defense-variants > .sweeps\defense_capture.log 2>&1
echo done > .sweeps\defense_capture.done
