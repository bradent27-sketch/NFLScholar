# QB medians under v2_stat_recal_game_script (backlog next step 6, "median polish") - bar set 2026-11-01, before the run

User: "Next go with the qb passing yards median polish". Since the game-script ship, QB passing yards on weeks 3-17 carry a
'_pre_recal_passing_yards', so data/weekly_median.py looks in MEDIAN_CURVES_RECAL, finds no QB passing-yards pair, and falls
back to MEDIAN_CURVES - a curve fit on the board's old means, which carried the overshoot on high calls. At the ship the share
of results above the median ran ~0.46 on low projections and ~0.54 on high ones. QB rushing attempts / yards use
MEDIAN_CURVES_RECAL pairs fit on the own-history form, which the game-script table replaced (form H) for QBs.

Rows: deep-audit panel, played, Availability >= 0.99, weeks 3-17, the QB rows the shipped table (own history + game script, m
and t from the panel's implied points) moves; m = the recal'd stat; MIN_PROJECTION of scripts/eval_stat_medians.py; counts
jittered U(-0.5, 0.5) (seed 7). Per stat (QB passing yards, carries, rushing yards), leave-one-season-out over 2021-2025,
2026 on a 2021-2025 fit:
  A  what ships today on these rows (MEDIAN_CURVES_RECAL if it has the pair, else MEDIAN_CURVES)
  B  a re-fit curve (fit_curve: 15 equal-count bins, WLS, ratio = a + b log m) on the game-script means

B replaces A for a stat (MEDIAN_CURVES_RECAL entry) only if, pooled 2021-2025:
  (1) the worst third (by the mean) |over-rate - 0.5| is lower for B than for A, and
  (2) the pooled |over-rate - 0.5| is not above A's by more than 0.005, and
  (3) B's MAE is not above A's by more than 0.5%, and
  (4) 2026's |over-rate - 0.5| is not worse for B than A by more than 0.02 (QB 2026 is ~150 rows a stat), and
  (5) shape: B's median / mean ratio at the 1st and 99th percentile of the live 2026 means stays within RATIO_CLIP and
      moves in the same direction as the fit range's (no turn outside the bins).
If A already has the pooled over-rate within 0.49-0.51 and every third within 0.47-0.53, nothing ships for that stat.

## Result (2026-11-01; .sweeps/stat_recal/qb_median_polish_run.txt)
- passing yards (1,999 rows): A 0.450 / 0.518 / 0.539 by third (worst 0.050), pooled 0.502; B 0.484 / 0.523 / 0.492 (worst
  0.023), pooled 0.500; MAE -0.31%; 2026 0.543 -> 0.536 (138 rows). Shape: B ratio 1.020 at 166 yards, 0.983 at 304 (2026
  p1 / p99), inside RATIO_CLIP, falling like the fit range. PASSES -> ('QB', 'passing_yards'): (1.3380, -0.0621).
- carries: A already tight (0.503 / 0.510 / 0.495) -> keep. rushing yards: A already tight (0.490 / 0.515 / 0.486) -> keep.
