# Pass-capacity relief screen (backs 0.4-0.8, tight ends 0.6-0.9) - bar set 2026-11-02, before the run

User: "the back relief looks good ... test similar values surrounding 0.6 before pushing ... same for TE ... screen around 0.75
before deciding". Existing runs (rb_capacity, base boards identical): backs at 0.6 put targets / receptions / receiving yards on
level (bias +0.063 / +0.041 / +0.445 -> +0.001 / -0.008 / +0.076, stat MSE -0.9 / -0.8 / -0.5%) with points neutral
(START-ALL +0.000, EVERY-START-RB +0.004 inside noise); tight ends at 0.5 overshoot (targets +0.080 -> -0.104, yards +1.13 ->
-0.42). Arms (each alone, harness v2, 2022-2025 weeks 3-17, vs today's 82-flag DEFAULT_FEATURES):
`rb40 rb50 rb70 rb80` = +v2_rb_capacity_relief_e40/50/70/80; `te60 te75 te90` = +v2_te_capacity_relief_e60/75/90.
Elasticity e: the position takes 1 + e (factor - 1) of the capacity factor's move (1.0 = today's full cut, 0 = no cut).

**Scoring is on the stat level first** (the user's goal is levels closer to accuracy; the harness's points cannot see it): on the
START pool defined by the BASE board's per-position rank (RB 40, TE 20; same rows in every arm), played rows, bias (actual -
projected) and MSE of targets / receptions / receiving yards, pooled and by season.

**Pick rule, set now.** Among the values of a position (adding the existing 0.6 backs / 0.5 TEs from the earlier run), a value is
ELIGIBLE if all hold:
1. points: START-ALL delta <= +0.002, no START position worse than +0.005 and EVERY-START-<position> <= +0.005 (the earlier
   run's levels: an EVERY-START-RB of +0.004 at 0.6);
2. stat MSE of targets, receptions and receiving yards each <= the base arm's;
3. no stat's pooled bias changes sign past -0.05 targets / -0.05 receptions / -0.5 yards (an overshoot).
Among eligible values the choice is the one with the smallest sum of squared pooled biases of the three stats (each scaled by its
base bias); a tie within 10% goes to the value nearer the stat-level optimum on MSE. If none is eligible the position stays off.
Report all arms either way; nothing ships without the user's call.
