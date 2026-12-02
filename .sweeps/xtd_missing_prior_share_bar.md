# `v2_xtd_missing_prior_share` - bar set 2026-11-02, before the run

From the audit's rookie RB lead (M18). On the START error-map rows (pfs points, 2021-2025 weeks 3-17), rookie-like RBs are
projected half the veterans' rushing-TD rate per carry at every workload (0.014-0.024 vs 0.033-0.036). With zero TD events
(pure xTD) it is 0.009 vs 0.027 at the same carries, while the actual rookie rate is 0.035.

**The bug** (`xtd_blended_rate`): a player missing from last season's zone usage reads `prior_player_row.get(col, 0.0)` as a
0.0 prior share (finite), so the "current share only" branch never runs. His real share is blended with that fake 0 at weight
K / (games + K), K = 4. That is 0.2x his xTD in week 2, ~0.43x after 3 games and ~0.75x after 12. Jeanty 2025 week 4: 0.657
expected TDs a game computed as 0.282 (= 0.657 x 3/7). Week-2 boards: Jeanty 13.5 carries -> 0.17 rush TDs, Hampton 14.5 ->
0.08, McMillan 8.0 targets -> 0.03 receiving TDs, Nabers 7.1 -> 0.02 (Henry 17.2 carries -> 0.77). The same path sets
receiving TDs, so rookie WR/TEs are hit too.

The flag: absent from last season's usage = no prior share (NaN); present with no zone touches = a real 0, as before. Week 1
is unchanged (no current share yet, so the zone contributes 0 either way).

Approximation on the START rows (TD scaled by c + (1 - c) / w for rookie-like rows): START-RB -0.014 (5 of 5 seasons),
rookie RB bias +1.00 -> +0.25; WR -0.001 and TE -0.002 (mixed); START-ALL -0.006.

**Bar** (harness v2, 2022-2025 weeks 3-17, arm `xtdp = +v2_xtd_missing_prior_share` vs today's DEFAULT_FEATURES):
- START-RB delta <= 0 and START-ALL delta <= 0;
- no START position worse by more than +0.005;
- START-ALL bias growth within the harness cap.
- Reported, not gating: arm `xtdp_pfs = +v2_xtd_missing_prior_share, +v2_points_from_stat_line` against the earlier pfs arm
  (pfs scores the stat line directly, so the fix should show more there); changed rows by position; rookie TD rates.

Weeks 1-2 get their own run (arm `xtdp`, 2022-2025 weeks 1-2): week 2 should move the most. Bar there: START-ALL <= 0 and no
START position worse by more than +0.05.

A correctness fix: if it is neutral on accuracy it still goes to the user as a fix.

Run: weeks 3-17 arms ride in `.sweeps/run_wr1_capacity.bat` (with the WR1 arms); the weeks 1-2 run follows in the same bat.

**Added before the run (2026-11-02 04:45): arm `xtdp2 = +v2_xtd_missing_prior_overall`.** The one-board smoke (2025 week 4)
showed the plain fix taking an absent player's raw 3-game zone share with nothing to shrink it: Hampton 4 of 5 inside-the-5
carries -> 1.08 rush TDs on 16.8 carries (Henry 0.73 on 15.6). The variant shrinks it toward his current share of the team's
opportunities over all zones (Hampton 0.86, Skattebo 0.62 -> 0.45, Jeanty 0.63; receiving TDs fill zones the team has not
reached yet: Egbuka 0.29 -> 0.39). Same bar for xtdp2. If both pass, the better START-ALL wins; a tie within 0.002 goes to
xtdp2, the steadier read. Weeks 1-2 run gets the same two arms.
