# Remove the Questionable WR cut - bar set 2026-12-01, before the run

User 2026-12-01: "for WR cut remove and test it...maybe just add a flag that notes ___% higher chance of reinjury in this
game...but generally we want to assume health". Evidence: `.sweeps/market_gap/findings.md`, follow-up 1
(`.sweeps/market_gap/q_wr_cut.py`).

## Why
- `v2_questionable_workload` cuts a Questionable WR's projection to 0.83. The stat line is cut by `v2_questionable_stat_cut`,
  which only moves that same cut onto the stats and is inert without it.
- Its held-out gain (-3.5% points MSE on Questionable START WRs who played, 2022-2026) comes from the re-injury games: those who
  left early produced 0.24 of projection, and those who missed the next game 0.66.
- In clean games the 0.83 cut is no better than no cut: 48.94 against 48.81 MSE.
- In 2026, Questionable WRs produced 0.99 of the uncut projection.
- The user wants health assumed. The risk is shown on the board as a note instead of being priced into the projection.

## The run
- Arm: `noqwr = -v2_questionable_workload` against DEFAULT_FEATURES (90, with `v2_qb1_override_yields_to_newer_start`).
- Harness v2 with the injury and reserve replay.
- Run A: 2022-2025 weeks 3-17. Run B: 2026 weeks 3-10.
- Launcher `.sweeps/run_questionable_wr_removal.bat`, queued by `.sweeps/wait_then_run.ps1` (name
  `questionable_wr_removal`). Done file: `.sweeps/harness_questionable_wr_removal.done`.
- Expected cost, estimated beforehand: about +0.004 START-ALL in Run A (271 START rows x 1.7 MSE). Run B about 0 or better.

## Bar (a cost cap: the decision to assume health is the user's; the run checks the price)
- Run A, 2022-2025 weeks 3-17:
  - START-ALL dRMSE <= +0.005.
  - START-WR dRMSE <= +0.015.
  - START-QB, RB and TE unmoved: |d| <= 0.001. Only WR rows should change.
- Run B, 2026 weeks 3-10: START-ALL dRMSE <= +0.003.

Pass: remove `v2_questionable_workload` and the inert `v2_questionable_stat_cut` from DEFAULT_FEATURES and
POST_CALIBRATION_FEATURES. The user already said "remove". Fail: no change, and the numbers go back to the user.

## Result (2026-12-01, harness finished 22:23)
**FAILED the cost cap. No change: `v2_questionable_workload` and `v2_questionable_stat_cut` stay in DEFAULT_FEATURES (90).**

START scopes count only players who played; EVERY scopes count expected players (availability > 0.5), with a DNP scored as 0.

Run A, 2022-2025 weeks 3-17 (fails 2 of 3 lines):
- START-ALL 7.427 -> 7.435, d +0.009, CI [-0.001, +0.018]. Bar <= +0.005: FAIL.
- START-WR 7.620 -> 7.642, d +0.022, CI [-0.001, +0.043]. Bar <= +0.015: FAIL. Bias -0.177 -> -0.007. Removal better in
  22 weeks, worse in 37.
- START-QB +0.000, RB -0.000, TE +0.001: pass (only WR rows moved).
- Every-game view: EVERY-ALL +0.016, CI [+0.011, +0.021]; EVERY-START-WR +0.077, CI [+0.052, +0.102].

Run B, 2026 weeks 3-10 (passes):
- START-ALL 7.477 -> 7.477, d +0.000, CI [-0.007, +0.007]. Bar <= +0.003: pass.
- START-WR d +0.002, CI [-0.016, +0.020]; bias -0.340 -> -0.167; weeks 4-4.
- EVERY-START-WR +0.063, CI [+0.031, +0.095] (the cut also absorbs the Questionable WRs who sat).

Reading: the price is about twice the estimate (+0.009 against +0.004). It is paid in played games, so it is not the DNP
rows: it is the re-injury games, as the study found. 2026 alone shows no cost, matching the 0.99 production ratio, but
that is 8 weeks against 60. Removal closes most of the WR low bias without lowering RMSE, so the cut is buying real
error reduction on the rows that get hurt, not hiding a bias.

## Decision (2026-12-02)
User, after seeing these numbers: "i think we should remove the cut and add a reinjury note". Both flags are off
(DEFAULT_FEATURES = 88). The re-injury note was already on the board (5ffd789).
