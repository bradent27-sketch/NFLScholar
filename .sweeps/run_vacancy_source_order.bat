@echo off
rem Vacancy source order (determinism fix) + points from the stat line (audit), 2026-11-02. Bars: .sweeps\vacancy_source_order_bar.md, .sweeps\points_from_stat_line_bar.md
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --variant "vso=+v2_vacancy_source_order" --variant "pfs=+v2_points_from_stat_line" --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 --weekly-csv .sweeps\harness_weekly\vacancy_source_order_2022-2025_wk3-17.csv --boards-out .sweeps\harness_boards\vacancy_source_order_2022-2025_wk3-17.parquet --variant-boards > .sweeps\harness_vacancy_source_order_2022-2025_wk3-17.log 2>&1
python scripts\eval_changed_rows.py --boards .sweeps\harness_boards\vacancy_source_order_2022-2025_wk3-17.parquet --variant vso --out .sweeps\eval_changed_rows_vacancy_source_order.txt >> .sweeps\harness_vacancy_source_order_2022-2025_wk3-17.log 2>&1
python scripts\eval_changed_rows.py --boards .sweeps\harness_boards\vacancy_source_order_2022-2025_wk3-17.parquet --variant pfs --out .sweeps\eval_changed_rows_points_from_stat_line.txt >> .sweeps\harness_vacancy_source_order_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_vacancy_source_order.done
rem Stage-attribution capture on today's model (DEFAULT_FEATURES + replay), 2026-11-01 audit
python scripts\capture_stat_blend_traces.py --years 2021,2022,2023,2024,2025 --weeks 3-17 --out .sweeps\stage_capture.parquet > .sweeps\stage_capture.log 2>&1
python scripts\capture_stat_blend_traces.py --years 2026 --weeks 3-7 --out .sweeps\stage_capture_2026.parquet >> .sweeps\stage_capture.log 2>&1
echo done > .sweeps\stage_capture.done
