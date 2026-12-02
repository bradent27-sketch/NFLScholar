@echo off
rem Confirming run for the 2026-10-22 ship: L1 + L3 + L2-WR removed together vs the 63-flag default. Pre-set bar: methodology
rem 2026-10-22. Snap-guarded.
cd /d E:\NFLScholar
python scripts\run_guarded_harness.py --ablate-group v2_qb_implied_td_boost,v2_fallback_prior_fast_trust,v2_vacancy_lead_share_050 --add-features v2_historical_injury_replay,v2_historical_reserve_replay --years 2022,2023,2024,2025 --weeks 3-17 > .sweeps\harness_confirm_l1_l2_l3_2022-2025_wk3-17.log 2>&1
echo done > .sweeps\harness_confirm_l1_l2_l3.done
