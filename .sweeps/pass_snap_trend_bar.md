# Pass-snap trend in the stat recal (accuracy ideas 1 and 2) - bar set 2026-11-23, before the run

User 2026-11-23: "I like 1 and 2 to start". Work order: `docs/accuracy_ideas_2026-11-23.md`.

## What changed from the ideas doc
- Idea 1's first read (`passsnap.py`) was not about routes: (his pass snaps / team dropbacks) x (his targets / his pass
  snaps) cancels to his targets per team dropback. And it was read against the pre-recal board, whose season-to-date term
  the shipped recal already uses. Routes add something only through a change: recent pass-snap share against his earlier
  share (idea 2). So the two ideas are one input: a pass-snap trend term in the recal's WR / TE / RB receiving fits.
- Source: pass-play snaps (on the field for a dropback), not routes. nflverse participation has them for 2016-2025 (no
  per-player route flag); the PFF weekly exports carry the same count (`pass_plays`) for 2024-2026. 2024-2025 agreement
  (`agree.py`): per player-game share correlation 0.98 at every position, team dropbacks equal on average (37.2 / 37.2);
  PFF's share runs about 7% higher, so the inputs are ratios (latest game / earlier games), which cancel a level offset.
  `data/pass_snaps.py`: participation when the season has it, else PFF (2026).

## Offline read (`route_recal.py`, `route_recal_diag.py`, `fit_trend_table.py`)
Rows: the recal's own (deep-audit panel, weeks 3-17, played, 3+ points, WR / TE / RB). Base = the recal refit on the other
seasons plus the shipped route rise (2024+); arm = the recal + trend terms, no route rise. Points = the stat line scored.
2021-2025 held out by season; 2026 (weeks 3-7, PFF source) fit on 2021-2025. Variant picked on 2021-2025 only.

| variant | every row 2021-25 | START 2021-25 | every 2026 | START 2026 |
|---|---|---|---|---|
| r x board stat | -0.26% (5/5) | -0.13% (4/5) | +0.30% | +0.24% |
| r x season-to-date stat | -0.31% (5/5) | -0.16% (4/5) | +0.31% | +0.19% |
| + last-3 term | -0.22% (5/5) | -0.09% (3/5) | +0.28% | +0.17% |
| rises and falls apart | -0.28% (5/5) | -0.15% (4/5) | +0.35% | +0.37% |
| weeks 8-17 only | -0.31% (5/5) | -0.13% (3/5) | +0.09% | -0.11% |
| **weeks 8-17 and 3-7 weights (chosen)** | **-0.34% (5/5)** | **-0.15% (3/5)** | **+0.16%** | **+0.03%** |

(Scaling receiving TDs with the yards change adds 0.02%; left out.) By position, chosen form: TE -0.26% every / -0.43% START,
RB -0.34% / -0.14%, WR -0.36% / -0.08%.
Why 2026 reads worse: weeks 3-7 are a wash in every season (2021-2025 every row -0.04 / +0.01 / -0.01 / -0.08 / -0.27%), all
the gain is weeks 8-17 (-0.07% to -1.07%), and the 2026 panel has weeks 3-7 only. Source switch: participation vs PFF ratios
on the same 2024-2025 player-weeks correlate 0.92-0.94, PFF about 0.04 lower; at a weight of ~0.2 that is ~1% of a stat.
Live table: the shipped recal kept as is, two weights per stat fit on what it leaves (2021-2025; 2026 stays out of the fit).
Against the recal alone (no route rise), held out: WR targets / receptions / yards 5 of 5 seasons; RB 4 of 5; TE targets
4 of 5, TE receptions and yards 2-3 of 5. 2026: WR flat, TE better, RB slightly worse.
Smoke (2025 week 10, 2026 week 9): only WR / TE / RB rows move (150 / 134), -1.1 to +1.2 points, mean about 0; 99% / 97% of
the 3+ point WR/TE/RB rows join (2026 misses are PFF name suffixes, the same as route rise's, and midseason trades).

## Harness bar (set before the run)
Arm `pst = -v2_wr_route_rise, -v2_te_route_rise, +v2_recal_pass_snap_trend` against DEFAULT_FEATURES (89), harness v2 with
the injury + reserve replay. Run A: 2022-2025 weeks 3-17 (participation; the two weights per stat were fit on 2021-2025, so
these seasons are in-sample for them; the held-out read above is the out-of-sample check). Run B: 2026 weeks 3-10 (PFF
exports through week 9).
- Run A: START-ALL <= -0.002; START-WR, START-TE, START-RB each <= 0; EVERY-WR, EVERY-TE, EVERY-RB each <= 0; QB rows unmoved.
- Run A moved played rows (`scripts/eval_changed_rows.py`): RMSE better pooled and in at least 3 of 4 seasons.
- Run B: START-ALL <= +0.003; each START-pos and EVERY-pos <= +0.010 (weeks 3-7 are a wash historically; 3-10 has few late
  weeks).
Pass -> a ship decision for the user (route rise out, the trend in: one change). Fail -> route rise stays; the result is
recorded here and in the ideas ledger.

## Result (2026-11-23, runs finished 15:09) - PASSED every line of the bar
Logs: `.sweeps/harness_pass_snap_trend_2022-2025_wk3-17.log`, `.sweeps/harness_pass_snap_trend_2026_wk3-10.log`; weekly CSVs
and boards under `.sweeps/harness_weekly/` and `.sweeps/harness_boards/` (`pass_snap_trend_*`). Deltas are the harness's own
n-weighted weekly RMSE, recomputed to 4 places from the weekly CSVs (variant - base; negative = the trend arm is better). The
log's "HURTING ... candidate to REMOVE" line is ablate-mode wording: here the variant arm is the new setup, so a lower variant
RMSE means the swap helps.

| scope | 2022-2025 (bar) | 2022 | 2023 | 2024 | 2025 | 2026 wk3-10 (bar) |
|---|---|---|---|---|---|---|
| START-ALL | **-0.0063** (<= -0.002) | -0.0024 | -0.0116 | -0.0073 | -0.0041 | **+0.0026** (<= +0.003) |
| START-WR | -0.0069 (<= 0) | -0.0030 | -0.0150 | -0.0042 | -0.0054 | +0.0086 (<= +0.010) |
| START-TE | -0.0078 (<= 0) | +0.0156 | -0.0171 | -0.0175 | -0.0119 | +0.0036 (<= +0.010) |
| START-RB | -0.0085 (<= 0) | -0.0080 | -0.0124 | -0.0116 | -0.0020 | -0.0035 (<= +0.010) |
| EVERY-WR | -0.0112 (<= 0) | -0.0020 | -0.0207 | -0.0111 | -0.0107 | +0.0075 (<= +0.010) |
| EVERY-TE | -0.0063 (<= 0) | -0.0027 | -0.0139 | -0.0046 | -0.0044 | +0.0002 (<= +0.010) |
| EVERY-RB | -0.0082 (<= 0) | -0.0097 | -0.0097 | -0.0096 | -0.0037 | -0.0035 (<= +0.010) |

- 2022-2025 START-ALL CI [-0.012, -0.001], weeks better 32-24; EVERY-ALL -0.008 CI [-0.012, -0.004], 39-17. Bias moves
  toward zero (START-ALL -0.035 -> +0.003). Harness verdict SHIP-ELIGIBLE.
- QB rows unmoved in both runs (every QB scope 0.000, 0-0 weeks).
- Moved played rows (`scripts/eval_changed_rows.py`, > 0.05 pts; `.sweeps/accuracy_ideas_2026-11-23/changed_rows_*.txt`):
  2022-2025 pooled RMSE 6.382 -> 6.364 (-0.018, CI [-0.025, -0.010]); by season -0.009 / -0.031 / -0.019 / -0.013 (4 of 4).
  Every position and direction better; the falls carry most of it (WR lowered -0.031, RB -0.024, TE -0.015).
- 2026 weeks 3-10: harness verdict INCONCLUSIVE. Moved played rows +0.011 (CI [-0.012, +0.034], n 720). Weeks 3-7 START-ALL
  +0.0040 and weeks 8-10 -0.0007, the same early-weeks-are-a-wash pattern as 2021-2025. The soft spot is lowered WRs
  (+0.040, n 181; those players beat their base projection).
- Live: like route rise, the trend needs the PFF weekly export for the team's latest game (exports stop at week 9), so a
  ship changes nothing on the live board until weeks 10+ are dropped into `pff_imports/2026/weekly/`.
SHIPPED 2026-11-23 (user: "Yes, ship it"): route rises out, `v2_recal_pass_snap_trend` in, DEFAULT_FEATURES 89 -> 88. Live
2026 week 12 and 13 boards built back to back with the old and new sets: identical (0 rows moved; no weekly export past week 9).
Tests: 1098 passed.
