@echo off
rem v2_backup_te_discount (2026-10-22): backup-TE discount only, after capacity. Pre-set bar: methodology 2026-10-22. Snap-guarded.
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --add v2_backup_te_discount --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_backup_te_discount_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_backup_te_discount.done
