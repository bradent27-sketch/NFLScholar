@echo off
rem C13 follow-up (2026-10-21): QB_STYLE_BLEND_K 40-240 (best at the first grid's edge, 40: -0.0012 START-QB, 5/5 seasons).
rem Waits for the C15 harness (one heavy job at a time).
cd /d E:\NFLScholar
:wait
if exist .sweeps\harness_no_history_exclusions.done goto go
timeout /t 60 /nobreak >nul
goto wait
:go
python scripts\capture_stat_blend_traces.py --years 2021,2022,2023,2024,2025 --weeks 3-17 --out .sweeps\qb_style_capture.parquet --qb-blend-variants --qb-style-grid --xtd-variants > .sweeps\qb_style_capture.log 2>&1
echo done > .sweeps\qb_style_capture.done
