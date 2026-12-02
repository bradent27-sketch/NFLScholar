# `v2_rb_capacity_relief` - bar set 2026-11-02, before the run

User: "get targets and yards a little higher closer to accuracy". Audit pass 2 found the START pools on level in 2021-2025
(WR targets +1.2%, WR yards -0.2%, RB +0.6-1.4%, TE yards +2.6%); 2026 weeks 3-7 runs WR 4-6% under, which is the passing surge
(W1), not a standing bias (an in-season level drift correction was tested and does not help: it gets the next week's miss
wrong in most seasons). The one structural source of low receiving numbers is the pass-capacity cut. Stage beta of that cut,
START pools, played, fit without each season (scratchpad cap_relief_screen.py):

| room | targets | receptions | yards | MSE change at that beta | seasons better (of 6) |
|---|---|---|---|---|---|
| RB | 0.71 | 0.69 | 0.65 | -0.5 to -0.7% | 5-6 |
| TE | 0.80 | 0.77 | 0.69 | -0.2 to -0.4% | 4 |
| WR1 (shipped, 0.6) | 0.73 | 0.75 | 0.81 | | |
| WR2+ | 1.06 | 1.15 | 1.18 | not over-cut: left alone | |

Offline (final + (beta - 1) c), START backs: receiving yards bias +0.55 -> -0.02 (lift +0.57), targets +0.05 -> -0.03,
receiving points MSE -0.45% (6 of 6). The flag (weeks 3+): each back in the group the factor moves takes
1 + 0.6 x (factor - 1); nothing is reassigned (the TE and WR1 flags' form).

**Bar** (harness v2, 2022-2025 weeks 3-17, arm `rb6 = +v2_rb_capacity_relief` vs today's DEFAULT_FEATURES, 82 flags):
- START-RB delta <= 0 and EVERY-START-RB delta <= 0;
- START-ALL within +0.002, no START position worse by more than +0.005;
- the START-RB bias in receiving yards moves toward 0 (read off the arm's board against the base board; not gating).
- Reported, not gating: arm `rb6_te = +v2_rb_capacity_relief, +v2_te_capacity_relief` (TE read: START-TE and EVERY-START-TE).

Expected small (START-RB about -0.004, START-ALL about -0.001). A level / tuning fix for the user's call.
