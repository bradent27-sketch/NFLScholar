# `lean` arm - bar set 2026-11-02, before the run

`v2_points_from_stat_line` passed its bar outright (harness 2026-11-02, 2022-2025 weeks 3-17): START-ALL -0.019
CI[-0.036,-0.001], every START position better (QB -0.072 CI below 0), EVERY-START-ALL -0.027, EVERY-ALL -0.021, pairwise
+0.003, START-ALL bias +0.001 -> -0.173 (WR +0.080 -> -0.367); harness rule SHIP-ELIGIBLE.

With pfs on, weeks 3-17 points come from the stat line. The season anchor (+ s refit) and expected-points luck (+ QB / TE
refits) run only from week 3, so they are overwritten. What they still touch: the stat recal's gate (Model Proj Pts >= 3
is read after them) and any row order in between. If those leftovers do not matter, the five flags can come out with pfs.

Arm: `lean = +v2_points_from_stat_line, -v2_season_anchor, -v2_anchor_s_refit, -v2_expected_points_luck, -v2_luck_te_refit,
-v2_luck_qb`. The points line (+ low end, start rows, WR/TE recency, zero-row rule) and the opening-week calibration stay:
they still set weeks 1-2.

**Bar:**
- lean vs base passes the pfs bar (the 2026-10-23 simplification rule);
- lean vs pfs (board-to-board, against the 2026-11-02 run's pfs boards, after checking the two runs' base boards match):
  START-ALL and EVERY-ALL RMSE within +-0.002, no START position worse by more than +0.005.

If it passes, the proposal is pfs + the five removals as one ship (user's call). If lean is worse than pfs, the gate is doing
work through those flags, and the gate gets traced before anything is removed.

Harness v2, 2022-2025 weeks 3-17, sharing the base build with the vso arm.
