# Idea 10, first run (2026-12-01): where the market disagrees with us in 2026, and who the results sided with

User 2026-12-01: "Go with number 10...look at our data this year and identify where the market disagrees with us and
explain the results, if we are off, or if the market is off". The market is a benchmark only; nothing here feeds a projection.

## Data and method
- **Rows.** `load.py` → `features.py` → `analyze.py` (report `report.txt`), plus `spread.py` and `zeroed_share.py`. Scored
  with `data.ledger_scorecard.load_scored_ledger`, using the last pre-kickoff ledger board per game, weeks 3-12 of 2026 (no
  week-13 ledger yet). Only rows where both we and the market had a full line and the player played.
- **START pool.** Each source's top N per position per week (QB 24, RB 40, WR 55, TE 20): 1,369 rows.
- **"Confirmed."** Defined as sum(g × r) / sum(g²), where g = market − ours and r = actual − ours. It is the share of the
  disagreement the result moved toward the market: 1 means the market was right, 0 means we were right. The 95% interval
  comes from a team-week bootstrap.
- **"Edge share."** A segment's part of the market's total squared-error advantage.
- **The board's model changes.** The ledger is the model as it was each week (several ships since), so this grades what we
  actually published.

## Headline
START pool: market RMSE 7.03 against ours 7.34. Confirmed 0.93 [0.75, 1.08]: where we disagreed, the result landed
almost all the way at the market's number.

## 1. 14 rows (1% of START) are 45% of the market's edge: our board had a playing player at 0
- **QB starts (10 rows, 28% of the edge).** Our board gave the team's passing volume to a QB who didn't start:
  - BAL weeks 10-12: board QB1 Joe Fagnano; Jacoby Brissett started all three.
  - LV weeks 11-12: no LV QB had volume; Fernando Mendoza started.
  - MIN week 10: board QB1 Carson Wentz; Kirk Cousins started. MIN week 12: Kyler Murray; Cousins started.
  - IND week 12: Daniel Jones; Anthony Richardson started.
  - CLE week 12: Shedeur Sanders; Deshaun Watson started.
  - CHI week 5: Tyson Bagent at 0. He started but scored 1.2, so this one went our way.
- **Why.** `data/qb1_overrides.csv` today reads:
  - BAL Fagnano from week 9; LV Kirk Cousins, no end week (he plays for MIN now); MIN Kyler Murray, no end week; CLE Sanders from week 10.
  - `resolve_inseason_qb1s` lets a manual override win over the "who started the latest game" rule. It sets one aside only
    when the named QB is listed Out or Doubtful, or when a returning regular starter replaces a fill-in.
  - An override never expires on its own. That holds after another QB has started since it was set (BAL weeks 11-12), and
    after the named QB has left the team (LV), which leaves that team with no QB volume.
  - IND and CLE week 12 were benchings with no injury tag. Nothing in our inputs showed them.
- **Skill players (4 rows, 17% of the edge).**
  - Ja'Marr Chase and Terry McLaurin (week 5) and Matthew Golden (week 8) were Out on the pre-kickoff board and played.
    FantasyPros had all three Questionable; Golden's Out is a row in `data/availability_overrides.csv`.
  - Dylan Sampson (week 7, Questionable 69%) was projected 0.
  - The Out tags are the case idea 5 covered, which the user ruled out on 2026-12-01.

## 2. The real disagreements (both projected him; 1,355 rows)
Market RMSE 7.04 against ours 7.21. The market's edge per row falls from +4.37 to +2.43 points². Confirmed 0.87
[0.65, 1.10]: the market is still mostly right.
Ours is closer on 45% of rows in weeks 3-7 and 46% in weeks 8-12, so the gap has not visibly closed. The RMSE gap went
from 0.19 to 0.15 points.

### Where we are off (the results sided with the market)
| segment | rows | ours vs actual | market vs actual | confirmed | edge share |
|---|---|---|---|---|---|
| Large gaps: market 2+ pts higher | 145 | -3.18 | +0.12 | 0.91 [0.57, 1.25] | 46% |
| Large gaps: market 2+ pts lower | 163 | +2.45 | -0.46 | 0.88 [0.51, 1.21] | 34% |
| WRs | 565 | -0.35 | -0.31 | 0.83 [0.52, 1.14] | 44% |
| 0-1 games played this season | 87 | -1.44 | -1.08 | 1.28 [0.76, 2.15] | 28% |
| Questionable tag | 59 | -1.04 | +0.32 | 1.00 [0.47, 1.79] | 15% |
| Questionable WRs only | 31 | -1.79 | +0.57 | | |

- **By stat, the market was right where we differed on volume.**

  | stat | confirmed |
  |---|---|
  | targets and receptions | 0.90 |
  | receiving yards | 0.87 |
  | rushing attempts | 0.85 |
  | passing attempts | 0.94 |
  | passing yards | 1.09 |
  | interceptions | 1.01 |

- **The receiving split.** We lose on how a team's receiving yards are split among its receivers, and not on the team's
  total:
  - Split: confirmed 0.87 [0.59, 1.18].
  - Team total: confirmed 0.43 [0.10, 0.73]. The truth landed nearer us than the market.
  - This matches the 2026-11-23 gap read ("who on a team gets the points") and idea 3.
- **Calibration.** The actual result's slope on our number is 0.89, against 0.95 on the market's, so ours run a little too
  far from the middle. Fitted together, the market's number carries the weight (0.85 against our 0.10); for QBs ours adds
  nothing (-0.12). This is a measurement, not a blend proposal.

### Where the market is off, or no better than us
| segment | rows | ours vs actual | market vs actual | confirmed |
|---|---|---|---|---|
| Receiving TDs | 784 | +0.005 | +0.044 | 0.37 [0.12, 0.65] |
| Rushing TDs | 557 | -0.02 | +0.05 | 0.54 [0.25, 0.86] |
| Passing TDs | 236 | +0.05 | +0.09 | 0.76 [0.20, 1.48] |
| Rushing yards | 568 | -0.00 | -2.63 | 0.61 [0.29, 0.92] |
| Receiving yards, the level | 1,119 | -1.08 | -3.38 | (the split is above) |
| Snap share down 10+ pts last game | 137 | +0.65 | +0.19 | 0.39 [-0.23, 0.97], edge -3% |
| Rookies (QB zeros removed) | 96 | -0.94 | -0.48 | 0.50 [-0.46, 1.30], edge 0% |
| Returning after a missed game | 44 | -1.02 | -0.13 | 0.52 [0.05, 1.05], edge 1% |

- **TDs.** When we disagree on touchdowns the market is no better, and on receiving TDs it is mostly wrong.
- **Yardage level.** The market's yards run low: rushing -2.6 and receiving -3.4 per player, which fits lines set near
  the median of a right-skewed stat. Our level is closer.
- **Snap drops.** The market cuts a player whose snaps fell last game harder than we do, and most of that cut did not
  happen.
- **Rookies and returning players.** These show no market edge once the QB starts are out.

## Nominated for the residual read (idea 10's bar: same sign in 4 of 5 seasons, 0.5%+ of a stat's MSE)
1. **QB1 override staleness.** This is an input-handling rule, not a feature. It is the largest single item, and it is
   live-only, so the harness cannot test it.
2. **Players with 0-1 games this season.** We run 1.4 points low.
3. **The Questionable WR production cut.** It runs 1.8 points low on 31 live rows. The A1 study verified 0.83 on
   history, so check this on 2026 at season end before touching it.
4. **The within-team receiving split.** This is idea 3.

## Follow-up 1 (2026-12-01): the Questionable WR cut - worth having?
User: "i wonder if the cases in which it helps are if the receiver doesn't play or if they do play and get reinjurewd...
generally we should be assuming health". `q_wr_cut.py` -> `q_wr_cut.txt`. The panel is
`scripts/study_questionable_wr_rb.panel()`: harness base boards for 2022-2025, weeks 3-17, plus the 2026 live ledger, with the
shipped cut undone. Factor = actual / pre-cut projection, relative to untagged WRs who played (1.00 = healthy).

- **Receivers who did not play.** They are not in it. The cut was fit, and is scored, on Questionable WRs who played (one
  snap or more); a WR who sits scores 0 on every board anyway.
- **Re-injury is real but a minority of rows.** Questionable WRs left early (under half their expected snaps) 10.4% of the
  time, against 7.5% for untagged WRs, and missed the next game 13.6% against 8.4%.
  - Those who left early produced 0.24 of projection (34 rows).
  - Those who missed the next game produced 0.66 (51 rows).
- **Clean games still run short.** These are full games where he also played the next week: 260 of 376 rows. The factor is
  0.86 (START 0.88):
  - Snaps are about normal (0.975 of expected, relative to untagged).
  - Production per snap is 0.92: targets 0.94, receptions 0.90, yards 0.89, TDs 0.82. That is playing hurt, not leaving hurt.
- **The accuracy gain comes from the re-injury rows.** Held out by season, points MSE on Questionable START WRs who played:

  | rows | no cut | shipped 0.83 | refit |
  |---|---|---|---|
  | all played | 49.67 | 47.95 (-3.5%; better in 2022, 2023 and 2025, worse in 2024 and 2026) | 47.91 |
  | clean games only | 48.81 | 48.94 (no gain) | 48.25 (factor about 0.92-0.94) |

- **2026 live.** Questionable WRs (the FantasyPros tag) produced 0.99 of the pre-cut projection; those who played the next
  game produced 1.09.
- **Size.** Removing the cut is estimated to cost about +0.004 START-ALL RMSE on history (271 START rows x 1.7 MSE). It is one
  flag, `v2_questionable_workload`: the stat cut only moves that cut onto the stat line and is inert without it.

## Follow-up 2 (2026-12-01): the QB1 override fix
User: "Yes, fix it", then "add the QB1 rule". `v2_qb1_override_yields_to_newer_start` SHIPPED 2026-12-01
(5c30808, DEFAULT_FEATURES = 90).

- **The rule.** A manual QB1 override is set aside, with a warning, when all three hold:
  - a different QB made a full-snap start in the team's latest game;
  - that game was played while the override was in force;
  - the override's QB was not listed out for it, meaning he was benched, demoted or gone, not hurt.

  The automatic rules then pick the starter. Re-saving the override for the upcoming week keeps it.
- **Why "not listed out".** The first version (b02cc58) lacked that condition. On the live rebuild it took SEA week 12 from
  Sam Darnold (back from injury, and he started) to Drew Lock. The override was also holding an injured starter's job.
- **Live rebuild.** `live_check_qb1_expiry.py`: weeks 10-13 built with DEFAULT and with the flag, back to back, from today's
  data.
  - Changes: BAL weeks 11-12 Fagnano -> Brissett, LV weeks 11-12 none -> Mendoza, CLE week 12 Sanders -> Watson. All 5 match
    the QB who actually started.
  - Week 10: no change.
  - Week 13: CLE -> Watson, MIN -> Cousins (Murray was healthy in week 12 and Cousins started).
  - SF Purdy and MIA Willis overrides stay (listed out when the other QB started).
  - The 5 fixed rows are 20% of the market's START edge in idea 10.
- **Not fixed, because no game had shown it yet:**
  - BAL week 10 (Brissett's first start).
  - MIN weeks 10 and 12.
  - IND week 12 (a benching).
- **App control.** The depth-chart QB1 control does not apply the rule: it has no injury history. The board's QB1 warnings
  say when an override was set aside.

## Follow-up 3 (2026-12-01): removing the Questionable WR cut - FAILED the cost cap; REMOVED anyway 2026-12-02
User: "for WR cut remove and test it ... generally we want to assume health". Bar and full numbers:
`.sweeps/questionable_wr_removal_bar.md`.
- 2022-2025 weeks 3-17: START-ALL +0.009 (cap +0.005), START-WR +0.022 (cap +0.015); removal worse in 37 of 59 weeks.
- 2026 weeks 3-10: START-ALL +0.000 (cap +0.003).
- The cost sits in played games (START scopes), so it is the re-injury rows, not the DNPs.
- 2026-12-02, user: "i think we should remove the cut and add a reinjury note". Both flags are off (DEFAULT_FEATURES =
  88); the board shows the display-only re-injury note on Questionable WRs and RBs (5ffd789). Each Questionable WR rises
  about x1.21 and his teammates fall 0.1 point (receiving-yards coherence). Check: `live_check_q_wr_removal.py`.
