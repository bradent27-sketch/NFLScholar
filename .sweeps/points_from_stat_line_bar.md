# `v2_points_from_stat_line` - bar set 2026-11-02, before the harness run

From the 2026-11-01 mechanism audit. Weeks 3-17: the points total is the displayed (recal'd) stat line scored, times the
Questionable cut. This replaces the points line (+ low-end line, start-row refit, WR/TE recency, zero-row rule), the season
anchor (+ s refit) and expected-points luck (+ QB / TE refits). It is a simplification candidate: about 11 flags whose job the
stat recal already does. It would also make the displayed points equal the displayed stats.

Evidence before the run (deep-audit panel, played rows, weeks 3-17):

| START pool RMSE | shipped chain | stat line scored |
|---|---|---|
| 2021-2025, recal refit leaving each season out | 7.518 | 7.511 (QB -0.041 4/5, RB -0.012 4/5, WR +0.012 1/5, TE -0.007 1/5) |
| 2026 weeks 3-7, out of sample for both | 7.349 | 7.341 (WR -0.066, TE +0.126 on 100 rows) |

**Bar (the 2026-10-23 simplification rule).** A simplification win needs all of:
- START-ALL within +0.002;
- EVERY-START-ALL within +0.002;
- EVERY-ALL within +0.003;
- no START position worse by more than +0.010 with its CI above 0.

It is better outright when START-ALL improves with the CI below 0. Either way it goes to the user; nothing ships without
sign-off.

**Caveat.** The harness window (2022-2025) is in-sample for both paths: the recal coefficients and the points lines were both
fit on these seasons. The held-out panel numbers above are the cleaner evidence. The harness checks the whole system: the
recal's 3-point gate, the low rows, every-game scoring.

Harness v2, 2022-2025 weeks 3-17: variant `pfs=+v2_points_from_stat_line`, sharing the base build with the vacancy-order arm.
