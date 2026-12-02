@echo off
rem Calibration audit C9 (2026-10-20): within-season recency decay variants (+ expected-TD inputs for TD rows), 2021-2025, DEFAULT_FEATURES 60.
cd /d E:\NFLScholar
python scripts\capture_stat_blend_traces.py --years 2021,2022,2023,2024,2025 --weeks 3-17 --out .sweeps\recency_capture.parquet --recency-variants --xtd-variants > .sweeps\recency_capture.log 2>&1
echo done > .sweeps\recency_capture.done
