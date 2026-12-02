@echo off
rem Backup-TE candidates re-tested with the every-game scopes (2026-10-22). Pre-set bar: methodology 2026-10-22. Snap-guarded.
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --add v2_backup_te_activity,v2_te_fill_in_role --add-group v2_backup_te_activity,v2_te_fill_in_role --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_te_room_every_game_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_te_room_every_game.done
