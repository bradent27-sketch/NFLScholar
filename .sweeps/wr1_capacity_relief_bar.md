# `v2_wr1_capacity_relief` - bar set 2026-11-02, before the run

From the mechanism audit's WR1 lead (error map: WR1 +0.71 under at START, 5 of 5 seasons). On the stage capture (today's
81-flag model, played games, WRs split by the team's projected-target rank) the WR1 is not over-concentrated: its projected
share of the team's WR targets is above actual in every season (0.438 vs 0.410 in 2021 ... 0.459 vs 0.432 in 2026). The miss
is in levels: of the pass-capacity pass's cut to the WR1's targets / receiving yards only beta 0.72 / 0.80 comes true (2026:
0.31 / 0.64), against WR2 0.95 / 1.16 and WR3 1.09 / 1.04. The vacancy pass also gives WR1s a little too little (beta 1.29),
not addressed here.

The flag (weeks 3+): each room's lead WR (most targets before the fit, name breaks ties) takes 1 + 0.6 x (factor - 1) of the
room's uniform factor; nothing is reassigned. This is not the 2026-08-29 waterfall the user reverted (full WR1/WR2/TE1
protection with the tail absorbing everything).

Simulated through the recal, pfs scoring, START pool:

| elasticity | 1.0 | 0.8 | 0.7 | 0.6 | 0.5 |
|---|---|---|---|---|---|
| START-WR 2021-2025 | 7.6430 | 7.6359 | 7.6342 | 7.6326 | 7.6315 |
| START-WR bias | +0.33 | +0.25 | +0.22 | +0.18 | +0.14 |
| 2026 weeks 3-7 START-WR | 7.4794 | 7.4710 | 7.4664 | 7.4618 | 7.4576 |

4 of 5 seasons better at 0.6 (2021 +0.003).

**Bar** (harness v2, 2022-2025 weeks 3-17, arm `wr1 = +v2_wr1_capacity_relief` vs today's DEFAULT_FEATURES):
- START-WR delta <= 0 and EVERY-START-WR delta <= 0;
- START-ALL within +0.002, no START position worse by more than +0.005.
- Reported, not gating: arm `wr1_te_pfs = +v2_wr1_capacity_relief, +v2_te_capacity_relief, +v2_points_from_stat_line`,
  board to board against the TE run's `te_pfs` arm (the WR1 increment in the pfs world, after checking the base boards match).

Expected small (START-WR about -0.007 to -0.010, START-ALL about -0.003). A tuning fix for the user's call.

Run: combined with the xTD arms in `.sweeps/run_wr1_capacity.bat` (one base build; arms wr1, wr1_te_pfs, xtdp, xtdp_pfs).
