# `v2_te_capacity_relief` - bar set 2026-11-02, before the run

From the mechanism audit's stage sizing (`.sweeps/stage_capture.parquet`, today's 81-flag model, 2021-2025 weeks 3-17, played
games). The pass-capacity pass cuts tight ends' targets / receptions / receiving yards, but only beta 0.63 / 0.61 / 0.58 of the
cut shows up in the result (0.51-0.67 by season; WR 0.83 / 0.88 / 0.94). The team total is right after the pass, so the uniform
factor takes too much from the TEs. The error map agrees: START TEs with a 2+ target cut run +0.58 under (5 of 5 seasons, pfs
points).

The flag (weeks 3+): a TE takes 1 + 0.5 x (factor - 1) of the room's uniform factor; the difference is not reassigned.

Simulated through the stat recal (the recal keeps 0.56 / 0.67 of the board's TE receptions / yards), pfs scoring, START-TE:

| elasticity | 1.0 (today) | 0.6 | 0.5 | 0.4 |
|---|---|---|---|---|
| RMSE | 6.797 | 6.782 | ~6.781 | 6.781 |
| bias (actual - proj) | +0.40 | +0.18 | ~+0.12 | +0.07 |

4 of 5 seasons better (2022 worse by ~0.03).

**Bar** (harness v2, 2022-2025 weeks 3-17, arm `te = +v2_te_capacity_relief`, against today's DEFAULT_FEATURES):
- START-TE delta <= 0 and EVERY-START-TE delta <= 0;
- START-ALL within +0.002, and no START position worse by more than +0.005;
- reported, not gating: the pfs-world effect (expected larger, since pfs scores the stat line directly) and team target totals
  (expected up ~0.1-0.2 per team-week).

Small expected gain (TE about -0.015, START-ALL about -0.002): it goes to the user as a tuning fix, not a headline.
