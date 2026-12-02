# Medians under v2_stat_recal_own_history - bar set 2026-11-01, before the run

Rows: deep-audit panel, played, Availability >= 0.99, the rows the shipped recal moves (weeks 3-17 linear form; weeks 1-2
scored separately), m = the recal'd stat, MIN_PROJECTION of scripts/eval_stat_medians.py, counts jittered U(-0.5, 0.5).
Methods compared per (position, stat), leave-one-season-out over 2021-2025 (2026 scored with a fit on 2021-2025):
  A  today's MEDIAN_CURVES on the recal'd mean (what ships if nothing is done)
  B  a re-fit curve (scripts/eval_stat_medians.py fit_curve: 15 equal-count bins, WLS on log mean) on the recal'd means
  A0 (reference) today's curves on the board's pre-recal mean, rows the recal moves - how calibrated the old pair was here

B ships as MEDIAN_CURVES_RECAL (used for rows with a '_pre_recal_<stat>') if, pooled over 2021-2025:
  (1) the mean |over-rate - 0.5| over the 13 stats is lower for B than for A, and
  (2) B's MAE is not above A's by more than 0.5% on any stat, and
  (3) 2026's mean |over-rate - 0.5| is not worse for B than A by more than 0.01.
If A already has every stat's over-rate within 0.49-0.51 pooled, nothing ships (no new constants).

## Result: B passes (pooled dev 0.0024 vs A 0.0397, MAE better on all 13, 2026 -0.0086, weeks 1-2 0.020 vs 0.058).
By tercile of the mean, B's worst over-rate 0.456 (RB carries, high) / 0.541 (TE targets, mid); A's 0.351-0.618.

## Addendum (set before running): Q = a + b log m + c (log m)^2, same bins and weights. Q replaces B only if its pooled
held-out max tercile |over - 0.5| is below 0.03, and its MAE is not above B's by more than 0.2% on any stat, and its pooled
mean |over - 0.5| is not above B's.

## Result (Q): passes the numeric rule (worst tercile 0.026, mean 0.0019 vs 0.0024, worst MAE +0.1995% on QB carries) but
bends outside the fit range: WR receiving yards' ratio rises again below 15 yards (0.80 at 6 vs 0.72 at 15); RB/TE targets and
catches turn down above the top bin (an RB at 8.9 targets would get a 7.1 median). Live boards use the curve on moved rows
below MIN_PROJECTION, which no fit sees, and the gain is small and mixed on MAE, so B ships (monotone, the module's one
form). Recorded as an override: the rule should have carried a shape check.

## Final (after week 2 dropped RB receptions and the catch guard): re-run with weeks 3-17 and weeks 1-2 jittered by separate
generators (so week 1-2 changes cannot move the fit's draws). B: share above the median 0.496-0.508 on all 13 (mean dev 0.0024
vs A 0.0397), by third 0.467-0.538 (A 0.355-0.615), MAE lower on all 13, 2026 0.018 vs 0.029, weeks 1-2 0.018 vs 0.056. The
shipped MEDIAN_CURVES_RECAL are this run's (.sweeps/stat_recal/medians_run.txt).
