@echo off
rem v2_alignment_recency (0.85) and _fast (0.70), 2026-11-16. Bar: .sweeps\alignment_recency_bar.md
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "ar85=+v2_alignment_recency;ar70=+v2_alignment_recency_fast" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\alignment_recency_2024-2025_wk3-17.csv --boards-out .sweeps\harness_boards\alignment_recency_2024-2025_wk3-17.parquet --variant-boards > .sweeps\harness_alignment_recency_2024-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_alignment_recency.done
