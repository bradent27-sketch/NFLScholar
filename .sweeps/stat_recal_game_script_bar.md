# Game script in the stat recal (backlog M15) - bar set 2026-11-01, before any form run

User: "generally we are above the market for QB props on teams that are larger favorites ... less close games where they are
forced to scramble or pass as they are running more with running backs to chew clock".

Measured first (panel, starters, weeks 3-17): favored by 7.5+, QB rushing yards +6.1 high (every season), passing yards +11.7.
Holding the other fixed, the QB rushing-yards miss follows the implied TEAM TOTAL (coef -0.5 to -0.8 per point, 2023-2026),
passing yards and attempts follow the MARGIN (negative in 5 of 6 / 6 of 6 seasons). Points show no steady bias by spread.

Inputs (game_environment's definition, the panel's imp_team / imp_opp): m = own implied points - opponent's; t = own implied
points - that week's league mean.

Rows: deep-audit panel, played, weeks 3-17, rows the recal's rules allow (3+ projected points, QB = projected starter, 1+ game
this season and a baseline), with a posted line (identical rows for every form). QB stats: passing attempts, completions,
yards, TDs, INTs, rushing attempts, rushing yards. Secondary: the 11 RB/WR/TE stats already in the recal.

Forms, each fit held out by season (2021-2025; 2026 on a 2021-2025 fit):
  F4B  the shipped linear form (const, projection, season to date, last 3, last season, missing flag, blended baseline)
  G1   F4B + m + t
  G2   G1 + max(m - 7, 0) (its own slope for big favorites)
Score: stat MSE gain vs the board per (position, stat, season).

Per stat:
  1. A QB passing stat (not in the recal today) enters with its best form only if that form gains > 0 pooled, in >= 4 of 5
     seasons, and 2026 >= -1.0%.
  2. G1 replaces F4B for a stat if its pooled gain beats F4B's AND it beats F4B in >= 4 of 5 seasons AND its 2026 gain is not
     below F4B's by more than 0.5. G2 replaces G1 on the same rule.
  3. Target check (gating for QB passing yards and rushing yards): the held-out bias of the 7.5+ favorite bucket shrinks by at
     least half, and no spread bucket's |bias| grows by more than 1.0 passing yard / 0.5 rushing yard.
  4. Consistency: completions <= attempts on every row after the step (a guard like the catch-rate one if not).
Reported, not gating: the 2026 posted-line side record for QB passing yards / attempts / rushing yards / carries, board vs
the chosen forms, all rows and 7.5+ favorites.
Points untouched. Ships only as a named flag ('v2_stat_recal_game_script'), off until the user's call.

## Result, run 1 (2026-11-01)
- QB passing yards -> G1 (pooled 3.49 vs F4B 2.08, 5 of 5 vs the board, beats F4B 5 of 5, 2026 6.70 vs 2.86); target check:
  7.5+ favorite bias +11.71 -> +3.52 pooled held out (2026 +10.96 -> +0.26; corrected 2026-11-01, first written as
  "+11.71 -> +0.26", which mixed the pooled board with G1's 2026), no bucket's |bias| up by more than 0.94. PASSES.
- QB passing TDs -> G1 (2.95 vs 1.53, 4 of 5); QB INTs -> F4B (5.20, 5 of 5; the between-QB spread). PASS.
- QB passing attempts: G1 beats F4B (4 of 5) but G1 gains in only 3 of 5 seasons -> left alone. Completions: 3 of 5 -> left alone.
- QB rushing attempts / yards: G1 / G2 do not beat F4B in 4 of 5 -> stay F4B. The 7.5+ favorite bias stays: rushing yards
  +5.85 (board) -> +3.33 (F4B) held out, 2026 +14.2 -> +11.6.
- RB/WR/TE: nothing (WR receiving yards G1 +0.01 pooled, 4 of 5: passes the letter, left alone as negligible).
- Completions <= attempts on every row. 2026 posted lines (reported): big-favorite QB rushing yards board 4.2 above the market,
  actual 5.3 below, board side 1 of 10 (F4B 3 of 10); passing yards non-favorites 0.476 -> 0.427 (124; 2026 QBs out-threw the
  market by 7.4).

## Addendum (set before running): one form aimed at the bucket, for QB rushing attempts / yards
The MSE rule is a whole-population test; a bias in 10% of rows barely moves it. H = F4B + max(m - 7, 0) (no m or t terms;
below a 7-point favorite only the refit changes anything). H replaces F4B for a QB rushing stat only if, held out by season:
  (a) the 7.5+ favorite bucket's bias shrinks by at least half from F4B's, pooled 2021-2025, and is closer to zero than F4B's
      in >= 4 of 5 seasons;
  (b) the bucket's MSE is below F4B's pooled 2021-2025;
  (c) the all-rows pooled MSE gain is not below F4B's by more than 0.1, and 2026's not by more than 0.5.

## Result, addendum (2026-11-01; scripts/eval_stat_recal_game_script.py --qb-only, .sweeps/stat_recal/game_script_run2.txt)
Bucket = rule 3's 'fav 7.5+' (m above 7.5, 197 rows 2021-2025); m >= 7.5 (255 rows) reported and passes the same way.
- QB rushing attempts: bias board +0.69, F4B +0.38, H +0.04 (closer than F4B 4 of 5); bucket MSE 6.04 -> 5.91; all-rows gain
  7.70 -> 7.92, 2026 12.30 -> 12.92. (a) (b) (c) pass -> H.
- QB rushing yards: bias board +5.85, F4B +3.33, H +1.56 (5 of 5); bucket MSE 261.4 -> 258.4; all-rows gain 4.86 -> 5.02, 2026
  10.15 -> 10.48. (a) (b) (c) pass -> H. 2026's big favorites stay high (+11.6 -> +10.3, 12 rows): those QBs ran far less than
  any form expected.
- 2026 posted lines (reported): big-favorite rushing yards board 4.2 above the market, H 0.8 above, actual 5.3 below; board
  side 1 of 10, H 3 of 10. Carries: H side 0.589 on 56 non-favorites (board 0.536), 3 of 8 on favorites (board 3 of 8).
Candidate 'v2_stat_recal_game_script' = passing yards G1, passing TDs G1, INTs F4B, rushing attempts / yards H. Coefficients
fit on 2021-2026 (--emit) in data/weekly_projections.py STAT_RECAL_GAME_SCRIPT.
