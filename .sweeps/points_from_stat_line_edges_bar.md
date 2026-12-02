# `v2_points_from_stat_line_edges` - bar set 2026-11-02, before the run

Extends `v2_points_from_stat_line` to weeks 1-2 for RB/WR/TE (the positions the edges recal re-predicts). QBs keep the points
line in weeks 1-2 (no QB edges recal; on the panel the line helps them, 3 of 5 seasons).

Evidence before the run (deep-audit panel, played rows, weeks 1-2, shipped edges coefficients and chain lines, both in-sample
on 2021-2025):

| START RMSE | chain | stat line scored |
|---|---|---|
| 2021-2025 ALL | 7.652 | 7.521 (4/5 seasons) |
| RB / WR / TE | 7.378 / 8.148 / 5.552 | 7.155 / 7.966 / 5.366 (4/5, 4/5, 3/5) |
| QB (unchanged by the recal) | 8.402 | 8.538 |
| week 1 / week 2 ALL | 7.577 / 7.727 | 7.389 / 7.651 |
| 2026 ALL (out of sample for both) | 8.241 | 8.138 (week 1 8.635 -> 8.734, week 2 7.827 -> 7.494) |

The chain's points line barely moves RB/WR/TE in weeks 1-2 (raw stat line 7.375 / 8.151 / 5.537), while the edges recal
moves receptions and receiving yards on 40% of rows and rushing yards on 14%; the total never picks that up.

**Bar** (harness v2, 2022-2025 weeks 1-2, arm `e12 = +v2_points_from_stat_line, +v2_points_from_stat_line_edges`; pfs alone
does nothing in weeks 1-2, so the arm isolates the extension):
- the harness rule is not REJECT;
- START-ALL delta <= -0.02;
- no START position worse by more than +0.05;
- EVERY-START-ALL not worse (delta <= 0).

Only 8 weeks: the CI will be wide. The panel's per-season record above carries the consistency evidence.
