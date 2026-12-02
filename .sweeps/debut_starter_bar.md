# Starter debut full role (accuracy idea 6) - bar set 2026-11-23, before the run

User 2026-11-23: "Start 6 first". Work order: `docs/accuracy_ideas_2026-11-23.md`, idea 6. Scripts: `.sweeps/ir_return/`.

## Re-measure on current boards (`cohort.py`, pass-snap trend harness 'pst' arm = DEFAULT 88 + replay)
RB/WR/TE played rows, 2022-2025 weeks 3-17 and 2026 weeks 3-10. Reason = the latest weekly-roster code during the
absence (R01/R48 injured reserve, R04 PUP, R05/R27 NFI, R40 suspended, none = on the 53).
- Mid-season returns after 3+ missed games: no steady bias (injured reserve every row +0.32, START -0.90; none +0.17 /
  +0.02). Not this flag's business.
- Season debuts of players established last season (5+ games, 50%+ snaps), first game back: n 60.
  - New team (28): projected ~0.02 snaps, played 0.31. The restoration never fires for a new-team player (by design); a
    different problem (idea 7 territory), left alone here.
  - Same team (32), by last season's share and reason:

| last season | reason | n | projected snaps | played | points (actual - projected) |
|---|---|---|---|---|---|
| 0.50-0.60 | IR / none | 8 | 0.34 | 0.27 | +0.45 |
| 0.60-0.70 | IR / none | 6 | 0.24 | 0.45 | +0.48 |
| 0.70+ | IR / none | 9 | 0.53 | 0.82 | +3.4 |
| 0.70+ | PUP | 4 | 0.41 | 0.29 | -2.3 |
| 0.70+ | suspended | 2 | 0.89 | 0.94 | (already full: v2_suspension_return_full_role) |

Starters (0.70+) back from injured reserve or an inactive stretch return at full role (Kupp 2023 0.95, McCaffrey 2024
0.88, Higgins 2024 0.90, Godwin 2025 0.81, Bowers 2026 0.79) while the board gives them the partial pull (~0.53). PUP
debuts ramp up, as backlog M5 found. The 0.70 cut is the idea's "a starter's role in his last healthy games", checked on
these same rows (in-sample): the harness is the test.

## The flag: `v2_debut_starter_full_role`
The suspension path's full role (`restore_cold_start_returning_role_share`'s `full_recovery`) also for a RB/WR/TE with no
game this season (partial games included: Hockenson 2024 weeks 10-11 read 0 'Games' while ramping at 45%), last healthy
role >= `DEBUT_STARTER_MIN_ROLE` (0.70), not back from PUP / NFI (`pup_nfi_before`), available. Eligibility unchanged (same
team, prior games). Teammates give up the share as before (room conservation).
Smoke (`smoke.py`): Kupp 2023 wk5 11.1 -> 17.8 (scored 19.8), McCaffrey 2024 wk10 13.7 -> 19.9 (16.7), Bowers 2026 wk3
9.3 -> 14.2 (27.6); Hockenson 2024 wk9 (PUP) and wk10-11 (partial games) unmoved. Tests: 1103 passed.

## Harness bar (set before the run)
Arm `ds = +v2_debut_starter_full_role` against DEFAULT_FEATURES (88), harness v2 with the injury + reserve replay. Run A:
2022-2025 weeks 3-17. Run B: 2026 weeks 3-10. The rule fires a few times a season, so the moved rows are the main test
(`scripts/eval_changed_rows.py`, > 0.05 pts), as the ideas doc set it.
- Run A moved played rows: RMSE better pooled AND in 4 of 4 seasons (the ideas doc's bar).
- Run A START-ALL dRMSE <= 0.000; START-RB, START-WR, START-TE each <= +0.003; QB rows unmoved.
- Run B: START-ALL <= +0.003; moved rows reported (expected only a handful: Bowers week 3 and teammates).
Pass -> a ship decision for the user. Fail -> not shipped; the result goes here and in the ideas ledger.

## Result (2026-11-24, run 23:11-00:24): FAILED - not shipped
Run A (2022-2025 weeks 3-17), `eval_changed_rows.py` (`.sweeps/ir_return/changed_rows_A.txt`, per season via
`moved_A.parquet`): 146 moved player-weeks, 125 played.
- Moved played rows: RMSE 5.468 -> 5.557 (+0.089, CI -0.126/+0.320). By season: 2022 +0.166, 2023 -0.235, 2024 +0.293,
  2025 +0.251 = better in 1 of 4. **Fails** (bar: better pooled and 4 of 4).
- START-ALL +0.001 (bar <= 0.000): **fails**. START-RB -0.001, WR +0.003, TE +0.001 (each within +0.003); QB unmoved.
- Raised rows (the marked players): WR 15 played +0.126, TE 1 (Kittle 2022) +4.2, RB 1 (McCaffrey 2024) +0.2.
  Teammates lowered: WR 65 +0.156, TE 26 -0.094, RB 17 -0.156.
Run B (2026 weeks 3-10): START-ALL -0.010 (bar <= +0.003, passes) - one team-week only, Bowers week 3 (9.3 -> 14.2,
scored 27.6); moved played rows 7.343 -> 5.989 (n 8, all LV week 3).

Why it failed: the mask marked a wider set than the cohort that was measured. The re-measure split on last season's
AVERAGE snap share (0.70+); the mask's role is max(active, pre-absence) share, which reads higher for depth WRs whose
last healthy games were a late-season fill-in stretch. Of 20 marked rows in run A, 8 were players whose last-season
average was 0.51-0.69 (Wan'Dale Robinson 2023, Watson 2023, Thornton 2023, Downs 2024, Austin 2025, Tipton 2025, Coker
2025, McMillan 2025). Even on the true 0.70+ starters (Kittle, Tre'Quan Smith, Gallup, Van Jefferson, Kupp, Higgins,
McCaffrey, Godwin) the player rows' squared error went 292 -> 317 in 2022-2025 (3 better, 5 worse): the snap bias is
real, but at n ~8 the points don't follow, and only Bowers 2026 carries a narrowed version. Not worth a re-run.
