@echo off
rem RB layer and backup-TE discount on the silent-games model (2026-10-25). Bar: methodology 2026-10-25 (RB layer and backup-TE discount).
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "te_off=-v2_backup_te_discount;te_pieces=+v2_backup_te_bands_pieces;te_silent=+v2_backup_te_bands_silent;rb_060=+v2_rb_participation_060;te_pieces_rb_060=+v2_backup_te_bands_pieces,+v2_rb_participation_060" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\silent_layers_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\silent_layers_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_silent_layers_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_silent_layers.done
