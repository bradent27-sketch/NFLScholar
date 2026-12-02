# Backtest leaks D6 / N4: the roster as of the target week (`v2_point_in_time_roster`) - bar set 2026-11-01, before any build

User: "Next go with ... backtest leaks". Two leaks, backtest only (live boards have no later weeks):
- D6a: the returning-player placeholder (`_add_missing_returning_player_rows_core`) reads the whole season's frame, so a
  player who first plays in week 9 (Hockenson 2024, on PUP) or joins later (Kareem Hunt 2024) gets a row at week 3, on his
  end-of-season team. 2024 week 3: 15 of 30 WR placeholders and 10 of 17 TE ones would drop or move.
- D6b / N4: the merged team column holds a player's LATEST team, and the board's Team comes from it, so a traded player sits
  on his end-of-season club all year. Harness base boards 2022-2025 weeks 3-17: 553 projected player-weeks on the wrong team
  (2,371 points; McCaffrey 2022 weeks 3-6 on SF, Cooper 2024 weeks 3-6 on BUF, Adams 2024 on NYJ), moving both teams'
  target and carry budgets.

The flag, historical targets only (a no-op on a live board):
- the week-W nflverse weekly roster (data/cache/rosters_weekly_*, the reserve replay's source) gives each rostered player's
  team and status as of week W; INA (gameday inactive, announced after the board) reads as ACT;
- the season frame's team column becomes the team of that game for weeks before W, and the week-W roster team for later and
  undated rows; status becomes the week-W status;
- the board's Team is the week-W roster team (else his last game's team);
- a placeholder row needs the player on the week-W roster with an eligible status, on that team.

Judged on correctness, not on whether RMSE falls: a leak fix ships even if it makes the backtest look worse (that is the leak
coming out). Checks before the harness:
  (1) a live-style build (2026, as of the next week) is identical with the flag on and off;
  (2) smoke 2024 week 5: Cooper on CLE, Adams on LV, Hopkins on TEN; 2022 week 5: McCaffrey on CAR; Hockenson / Higbee
      2024 week 3 have no placeholder row;
  (3) unit tests for the helpers.
Harness v2 (2022-2025 weeks 3-17, one arm, queued): reported, not gating, with one guard - a START position worse by more
than +0.02, or a team-week whose projected team points move by more than 15, must be traced to a removed leak before the
user's call (anything else is a bug in the fix). Ships only on the user's call; it changes every harness base arm from then
on, so the methodology entry must say base arms before and after are not comparable.

## Run 1 result (2026-11-01 21:48) and the guard trace
- START-ALL -0.023 CI[-0.040,-0.006]; START QB -0.052, RB -0.008, WR -0.020, TE -0.027: no position worse.
- 14 team-weeks moved by more than 15 points.
  - 12 are the leak coming out, raised:
    - NYG 2024, 8 weeks: Daniel Jones, on MIN in the merge;
    - CAR 2022 weeks 3-5: Baker Mayfield, on LA;
    - CLE 2025 week 5: Joe Flacco, on CIN;
    - ARI 2022 week 6: Eno Benjamin, on NO.
  - 2 were a BUG in the fix, lowered:
    - LA 2023 week 11 (-18.2): Matthew Stafford went to 0.
      - The QB1 room took each QB's team from his last history row, which under the flag is the game team.
      - Brett Rypien's week-9 LA start, made while Stafford was out, put him in LA's room as the most recent full-snap
        starter. His board row was on SEA, his week-11 practice squad, so LA had no QB.
    - NYG 2024 week 15 (-21.8): Tommy DeVito went to 10.6 attempts from 29.3.
- Fix (still under the flag):
  - the QB1 room (`current_qbs`) and the returning-starter roster (`qb1_returning_inputs`) take the target-week roster team,
    the same team as the board;
  - rebuilt both weeks: Stafford 15.62 and DeVito 13.32 / 29.3 attempts, identical to the flag-off board;
  - unit test added.

## Run 2 (with the QB room fix): same bar and guard
- Same reporting.
- Any team-week moving by more than 15 points must again be traced to a removed leak.
- Any START position worse by more than +0.02 must be traced.

## Run 2 result (2026-11-01 22:56): guard clean
- START-ALL -0.024 CI[-0.041,-0.007], 39-21 weeks. START QB -0.056, RB -0.007, WR -0.022, TE -0.026: no position worse.
  - EVERY-START-ALL -0.033 CI[-0.054,-0.014].
  - Verdict SHIP-ELIGIBLE; bias growth +0.014.
  - The harness's "HURTING / REMOVE" line is its generic ablate wording. Here the variant arm is the flag ON, and it is the
    better arm.
- By season, START-ALL: 2022 -0.038, 2023 -0.017, 2024 -0.045, 2025 +0.007. START-QB 2024 -0.199 (Daniel Jones on NYG), the
  other seasons 0.000.
- Team-weeks moved by more than 15 points: 12, all the traced raised leak cases from run 1. The LA 2023 week 11 and NYG 2024
  week 15 bugs are gone.
- Largest falls: DET 2023 week 5 -12.0 and KC 2022 weeks 3-4 -9.2 / -8.3. Both are the leak removed:
  - Donovan Peoples-Jones was on CLE until the week-8 deadline (CLE had its week-5 bye);
  - Kadarius Toney was on NYG until late October.
- Correctness bar met: (1) live no-op, (2) smoke cases, (3) unit tests (6), guard traced. Awaiting the user's call.
