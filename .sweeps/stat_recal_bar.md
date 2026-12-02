# v2_stat_recal_own_history - bar set 2026-11-01, before any replay

Change: final board stat column p (if-active: p / (Availability x Workload If Active)) becomes
b + k (p - b), times the availability product again. b = the player's box-score season to date after 3+ games,
else last season's per-game after 4+ games; no b -> unchanged. Points untouched. TDs and QB completions untouched.

Fit rows: deep-audit panel, played, p_points >= 3, QB = projected starter. k per (position, stat), no intercept.

Include a (position, stat) in weeks 3-17 only if, held out by season (k fit on the other 2021-2025 seasons):
  1. pooled 2021-2025 stat MSE better (p_points >= 3 rows), and better in >= 4 of 5 seasons;
  2. 2026 weeks 3-7 (k fit on 2021-2025) not worse by more than 1.0% MSE;
  3. all played rows with a baseline (no p_points cut) pooled 2021-2025 not worse.
Weeks 1-2 and 18: each window gets its own k and goes in only if it passes 1 (>= 4 of 5 seasons) in that
window; otherwise the flag does not act there.

Asymmetric variant (k_up for p > b, k_down for p < b): used for a (position, stat) only if it beats the
symmetric k held out in >= 4 of 5 seasons AND pooled; else symmetric.

Reported, not gated: the 2026 posted-line side record (board stat vs posted line) raw vs recalibrated, and the
prop engine's P(over) Brier on 2026 when its input is the recalibrated stat.

Points: identical by construction; a verification build must show 'Model Proj Pts' unchanged to the cent.
