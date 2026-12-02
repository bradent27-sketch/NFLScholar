# RB game script by spread (backlog L5) - bar set 2026-11-01, before any measurement

User: big favorites are "running more with running backs to chew clock". Error-first audit 2026-10-21: RBs on favored teams
beat the board, held out START-RB -0.008 (5 of 5). Today's QB run: the spread adds nothing to RB carries or rushing yards stat
MSE after the recal, and the team carry budget (v2_rb_carry_budget) already reads the spread. So first find the channel.

Stage 1, measure (deep-audit panel = today's points; 2021-2025 weeks 3-17; m = own implied points - opponent's):
- RB residual (actual - Model Proj Pts) by spread bucket (dog 3+, pick'em, fav 3-7.5, fav 7.5+), START-RB pool (top 40 by
  projection per week, played) and every played RB, per season.
- The same for each stat: carries, rushing yards, rushing TDs, targets, receptions, receiving yards, receiving TDs; and yards per
  carry.
Go on to stage 2 only if favored RBs (fav 3+ pooled) beat the board in >= 4 of 5 seasons on points.

Stage 2, candidate 'v2_rb_game_script' (off): a multiplier on the channel stat(s) found in stage 1 (stats whose favored
residual has the same sign in >= 4 of 5 seasons), (1 + b clip(m, -14, 14) / 7) per stat, b fit leave-one-season-out on the
panel's START-RB rows. Points re-scored from the stat change (PPR) times the RB points-line slope. Proceeds only if the held-out
START-RB points MSE improves pooled and in >= 4 of 5 seasons.

Stage 3, gate (harness v2, played-only, 2022-2025 weeks 3-17, one run, queued with .sweeps/wait_then_run.ps1):
- START-RB RMSE change < 0, better in >= 3 of 4 seasons;
- START-ALL change <= 0;
- no other START position and not EVERY-RB worse by more than +0.002.
Ships only on the user's call.

## Stage 1 result (2026-11-01; scratchpad l5_stage1.py)
START-RB points residual: underdog 3+ -0.41, pick'em +0.03, favored 3-7.5 +0.69 (positive 5 of 5), favored 7.5+ +0.62 (4 of
5). Favored 3+ minus the rest: +1.07 / +1.28 / +0.99 / +0.75 / +0.34; 2026 +0.06. PASSES -> stage 2.
Channel (favored 3+ minus the rest, same sign in >= 4 of 5): rushing TDs + (5 of 5), rushing yards + (4 of 5; yards per carry,
not carries: carries 3 of 5), receiving yards - (4 of 5). Targets / receptions / receiving TDs mixed.

## Stage 2 result
b per stat fit leave-one-season-out on START-RB; held-out START-RB points MSE vs the board:
- the bar's candidate, all three stats: -0.076 pooled, better 4 of 5 (2022 +0.007), 2026 -0.010. PASSES.
- rushing TDs + rushing yards only: -0.088 pooled, 5 of 5, 2026 -0.007 (receiving yards' b flips sign across folds:
  +0.016, -0.024, +0.001, -0.008, -0.011).
Fit on 2021-2026: rushing TDs 0.0275, rushing yards 0.0215, receiving yards -0.0077 per 7 points of margin.

## Addendum (set before the harness): two arms, one run
- 'all3' = +v2_rb_game_script (the bar's candidate); 'rush' = +v2_rb_game_script_rush (chosen after seeing stage 2).
- Each judged by the stage 3 gate. If both pass, 'rush' is preferred only if its START-RB change is at or below all3's
  (fewer moving parts); otherwise all3.

## Stage 3 result (harness, 2026-11-01 16:39; .sweeps/harness_rb_game_script_2022-2025_wk3-17.log)
- all3: START-RB -0.0052 (2022 +0.0006, 2023 -0.0025, 2024 -0.0075, 2025 -0.0112), START-ALL -0.0015, START-WR -0.0002,
  START-TE +0.0004, START-QB 0, EVERY-RB -0.0028. PASSES.
- rush: START-RB -0.0052 (+0.0006 / -0.0023 / -0.0077 / -0.0113), START-ALL -0.0014, START-WR +0.0001, START-TE +0.0003,
  START-QB 0, EVERY-RB -0.0029. PASSES.
- Addendum: rush -0.005211 <= all3 -0.005210 -> 'rush' (v2_rb_game_script_rush). Ships only on the user's call.
- Side finding: ~120 WR/TE rows (48 team-weeks, 45 with 2+ receivers out) move in both arms, from the receiver vacancy
  split's source order (unstable sort; out players tie at 0.00 points). Pre-existing, net neutral; separate task.

## Addendum 2 (set 2026-11-01 before measuring; user: "yes ship the running back favorites thing...if the receiving part
## helps with receiving stats specifically it can be included but if not the rushing only is worth the ship by itself")
The receiving-yards term (all3 arm) ships alongside only if RB receiving yards themselves get better, on both reads:
  (1) panel, b fit leave-one-season-out on START-RB (stage 2 setup), the board's receiving-yards column before the recal:
      RB receiving-yards MSE vs the board lower pooled 2021-2025 and in >= 4 of 5 seasons, on START-RB and on every played RB;
  (2) harness boards (final column, after the shipped recal), all3 vs rush, RB receiving yards vs the box score: MSE lower
      pooled 2022-2025 and in >= 3 of 4 seasons, START-RB (top 40 by the base board's points, played) and every played RB.
Otherwise the rushing-only flag ships alone.
