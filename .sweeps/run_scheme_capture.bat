@echo off
rem Calibration audit C1b (2026-10-21): PFF man/zone scheme TE matchup variants, 2024-2025 (the PFF weekly seasons), DEFAULT_FEATURES 60.
cd /d E:\NFLScholar
python scripts\capture_stat_blend_traces.py --years 2024,2025 --weeks 3-17 --out .sweeps\scheme_capture.parquet --scheme-variants > .sweeps\scheme_capture.log 2>&1
echo done > .sweeps\scheme_capture.done
