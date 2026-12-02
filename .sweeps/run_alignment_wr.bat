@echo off
rem v2_alignment_recency WR-only (0.80), 2026-11-16. Bar: .sweeps\role_drift_v2_bar.md (WR-only addendum)
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "alw=+v2_alignment_recency" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2026 --weeks 3-10 --weekly-csv .sweeps\harness_weekly\alignment_wr_2026_wk3-10.csv --boards-out .sweeps\harness_boards\alignment_wr_2026_wk3-10.parquet --variant-boards > .sweeps\harness_alignment_wr_2026_wk3-10.log 2>&1
python scripts\run_guarded_harness.py --variant "alw=+v2_alignment_recency" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\alignment_wr_2024-2025_wk3-17.csv --boards-out .sweeps\harness_boards\alignment_wr_2024-2025_wk3-17.parquet --variant-boards > .sweeps\harness_alignment_wr_2024-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_alignment_wr.done
