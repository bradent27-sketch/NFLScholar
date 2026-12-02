# Receiving yards toward the QB (accuracy idea 4) - bar set 2026-11-24, before the run

User 2026-11-24: "not convinced I want this to be implemented, but if it is a significant improvement, it might be worth it",
then "yeah try" on the bar below. Work order: `docs/accuracy_ideas_2026-11-23.md`, idea 4.

## Re-measure (`.sweeps/accuracy_ideas_2026-11-23/qb_coherence_v2.py`, log alongside)
Debut-starter run's base arm (DEFAULT 88 + replay), 2022-2025 weeks 3-17 and 2026 weeks 3-10, held out by season.
- QB toward his receivers (the doc's main form): gone. Held-out weight 0 / 0.1 / 0 / 0.1 / 0; where 0.1 fit it is worse
  (+0.4% passing-yard MSE). The game-script recal (2026-11-01) took it.
- Receivers toward the board's QB1 (no look at who played): weight 0.25-0.30, receiving-yard MSE -0.05 / -0.25 / -0.51 /
  -0.54 / -0.48% (2022-2026, 5 of 5); receiver points RMSE -0.003 / -0.002 / -0.008 / -0.009 / -0.005; top-60 by projection
  +0.000 / -0.002 / -0.013 / -0.016 / -0.010.
- Both directions help (pooled fit 2022-2025 w 0.25, K 0.956): down-moved rows -0.36% yards MSE (2026 -0.80%), up-moved -0.41%
  (2026 -0.33%). Team totals move -7.4 / +7.0 yards at the 10th / 90th percentile.

## The flag: `v2_receiving_yards_coherence`
Weeks 3-17 (the linear recal weeks, with v2_points_from_stat_line), the last stat-line step before the points are scored:
each team's RB/WR/TE receiving yards x ((1 - 0.25) x total + 0.25 x QB1 / 0.956) / total, total = availability-weighted
receiving yards, QB1 = most projected passing attempts. Same factor for every receiver on a team (shares unchanged); the QB
line never moves; yards only (targets, catches, TDs untouched).
Smoke (`smoke_coherence.py`): 2024 week 10 and 2026 week 5, team factors 0.95-1.07, about 105 rows a week move > 0.05 pts,
largest +-0.6 pts (Jefferson 2024 week 10 down, Lamb 2026 week 5 up), QB lines unmoved. Tests: 4 new.
w and K were fit on 2022-2025, the same seasons as run A (in-sample there); 2026 is held out.

## Harness bar (set before the run) - "significant", stricter than a normal ship
Arm `ryc = +v2_receiving_yards_coherence` against DEFAULT_FEATURES (88), harness v2 with the injury + reserve replay.
- Run A, 2022-2025 weeks 3-17:
  - START-ALL dRMSE <= -0.003 AND its CI upper bound < 0. (The last ship, the pass-snap trend, was -0.006.)
    Moved from -0.005 on the user's word ("-0.003 might be good enough"), 2026-11-24 ~07:50, after the run launched at 07:44
    and before any result existed (no summary, no weekly CSV). The CI condition stays, so a pass is still a real gain.
  - START-WR <= 0.000 and START-TE <= 0.000; START-RB <= +0.003; QB rows unmoved.
  - START-ALL better in at least 3 of 4 seasons (n-weighted from the weekly CSV).
- Run B, 2026 weeks 3-10: START-ALL <= 0.000.
Pass -> a ship decision for the user. Fail -> not shipped; recorded here and in the ledger, and the flag retired.

## Result (2026-11-24, run 07:44-09:02): PASSED every line - ship decision for the user
Run A (2022-2025 weeks 3-17):
- START-ALL 7.435 -> 7.428, -0.006, CI [-0.011, -0.003] (bar <= -0.003, CI below 0: pass; it also clears the first -0.005).
- START-WR -0.010 [-0.019, -0.002], START-TE -0.013 [-0.021, -0.004] (both <= 0: pass); START-RB -0.003 [-0.007, +0.002]
  (<= +0.003: pass); START-QB unmoved. EVERY-ALL -0.004 [-0.006, -0.003]. Weeks better 39-21.
- By season (n-weighted, weekly CSV): 2022 -0.0006, 2023 -0.0022, 2024 -0.0116, 2025 -0.0115 = 4 of 4 (bar 3 of 4: pass).
  2022 is nearly flat, as the offline read said.
- START-ALL bias -0.007 -> -0.023 (WR -0.154 -> -0.187). On the moved played rows the mean moved toward the actual
  (9.350 -> 9.317 vs 9.267); the START drift is likely which rows make the pool (not decomposed).
Run B (2026 weeks 3-10): START-ALL -0.003 [-0.014, +0.005] (bar <= 0: pass); WR -0.003, TE -0.020, RB +0.001.
Moved rows (`eval_changed_rows.py`, `coherence_changed_A.txt` / `_B.txt`): 2022-2025 6,104 played, -0.013 [-0.020, -0.007],
every position and both directions better (WR down -0.012 / up -0.015, TE -0.023 / -0.015, RB -0.011 / -0.003); 2026 845
played, -0.010 [-0.026, +0.003].
