@echo off
rem v2_receiving_yards_coherence (accuracy idea 4), 2026-11-24. Bar: .sweeps\receiving_coherence_bar.md
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "ryc=+v2_receiving_yards_coherence" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\receiving_coherence_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\receiving_coherence_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_receiving_coherence_2022-2025_wk3-17.log 2>&1
python scripts\run_guarded_harness.py --variant "ryc=+v2_receiving_yards_coherence" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2026 --weeks 3-10 --weekly-csv .sweeps\harness_weekly\receiving_coherence_2026_wk3-10.csv --boards-out .sweeps\harness_boards\receiving_coherence_2026_wk3-10.parquet --variant-boards > .sweeps\harness_receiving_coherence_2026_wk3-10.log 2>&1
echo done > .sweeps\harness_receiving_coherence.done
