@echo off
rem Calibration audit re-run (2026-10-21) with the snap-count guard: C6 + C7 matchup variants, then C13 QB1 blend variants.
rem The first matchup / QB runs lost 2022's snap counts to a failed download and were set aside in .sweeps\stale.
cd /d E:\NFLScholar
python scripts\capture_stat_blend_traces.py --years 2021,2022,2023,2024,2025 --weeks 3-17 --out .sweeps\matchup_capture.parquet --matchup-variants > .sweeps\matchup_capture.log 2>&1
echo done > .sweeps\matchup_capture.done
python scripts\capture_stat_blend_traces.py --years 2021,2022,2023,2024,2025 --weeks 3-17 --out .sweeps\qb_blend_capture.parquet --qb-blend-variants --xtd-variants > .sweeps\qb_blend_capture.log 2>&1
echo done > .sweeps\qb_blend_capture.done
