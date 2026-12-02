@echo off
cd /d E:\NFLScholar
python scripts\capture_stat_blend_traces.py --years 2021,2022,2023,2024,2025 --weeks 3-17 > .sweeps\stat_blend_capture.log 2>&1
echo done > .sweeps\stat_blend_capture.done
