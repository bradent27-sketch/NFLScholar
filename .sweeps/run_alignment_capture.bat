@echo off
rem Calibration audit C1 (2026-10-20): PFF alignment WR/TE matchup variants, 2024-2025. Waits for the defense capture.
cd /d E:\NFLScholar
:wait
if exist .sweeps\defense_capture.done goto go
timeout /t 60 /nobreak >nul
goto wait
:go
python scripts\capture_stat_blend_traces.py --years 2024,2025 --weeks 3-17 --out .sweeps\alignment_capture.parquet --alignment-variants > .sweeps\alignment_capture.log 2>&1
echo done > .sweeps\alignment_capture.done
