@echo off
rem v2_qb_style_blend_k80 harness (2026-10-21, C13 follow-up). Pre-set bar: methodology 2026-10-21. Snap-guarded.
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --add v2_qb_style_blend_k80 --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_qb_style_k80_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_qb_style_k80.done
