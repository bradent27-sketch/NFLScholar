# High-call audit, information-focused (backlog next step 1) - plan and bar set 2026-11-01, before any analysis

User: "start with 1 and 2". Progress summary 2026-10-27 weakness 1: when the model is 2+ points above the market it ends up
closer to the result only 34% of the time (122 rows). Deep audit 2026-10-28: on those rows the model sits near the player's own
level and the market well below it, so the market knows something history does not. Question: what, known before kickoff?

Data
- Live: data/ledger, the last board saved before each player's own kickoff (data/ledger_scorecard rules), 2026 weeks 3-7 (week 8
  added when final). Rows with model points, market points ('Mkt Market Pts') and a result (played, box score or silent game).
- Replay: today's model on 2026 weeks 3-7 (deep-audit panel p_points) against the same market rows, to see which high calls
  today's code still makes.
- History: deep-audit panel 2021-2025, weeks 3-17 (no market): the board's own residual (actual - Model Proj Pts) per tag.
High call: model - market >= 2. Model right: |model - actual| < |market - actual|.

Tags, each known before kickoff:
- Injury Status (Questionable / Doubtful / other listed / none) and Availability < 1;
- returning player: missed 1+ of his team's last 2 games, or Games This Season <= 2 from week 4 on;
- returning teammate: a same-position teammate out last week who is active this week;
- vacancy beneficiary: a same-position teammate out this week (tm_out_pts_<pos> > 0);
- role trend: last game's snap share minus the 3-game average (<= -10 points / >= +10 points);
- rookie;
- the model above the player's own season-to-date points by 3+;
- TD-heavy: projected TD points >= 40% of the projection;
- FantasyPros side: FP nearer the model or the market.

A tag is a MODEL lead only if all hold:
  (a) 2026 live high calls with the tag: >= 15 rows and model-right <= 25% (overall 34%);
  (b) 2021-2025 history, START pool (harness sizes): the board over-projects the tag group (residual <= -0.5 points) pooled and
      in >= 4 of 5 seasons;
  (c) the 2026 replay agrees in sign.
A model lead becomes a named flag with its own pre-set bar and a harness run. A tag that passes (a) but not (b) is information
the market prices first (news timing, role calls): reported as a process item (re-pull after inactives, the user's overrides),
not a flag. Also reported: the share of the high calls' total miss (model - actual) each tag accounts for.
No model + market blend: the market is the benchmark only, never an input.

## Result, run 1 (2026-11-01; scripts/audit_high_calls.py --max-week 7, .sweeps/high_call_audit.txt)
105 high calls (START pool, weeks 3-7), model right 33%; model 13.94, market 10.90, actual 10.92; today's model (replay) 13.16.
FantasyPros nearer the market on 69 of 103. Only 'returning player' passes (a) (17 rows, 24%, 22% of the miss); it fails (b)
(history over-projects by 0.5+ in 2 of 5 seasons) and (c) (2026 replay +0.68): information, a process item. No other tag
passes (a). 'Snaps down 10+' passes (b) (-0.92 pooled, 4 of 5) but not (a) (high calls right 53%) or (c).
Most of the largest high calls carry no tag: stars at their own level with the market below (JSN, Lamb, Henry, Taylor,
Walker, Gibbs).

## Addendum (set before running): the top of the board, early in the season
Tags: 'top fifth' = the row's projection is in the top fifth of its position's START pool that week; 'top fifth, weeks 3-7'.
Same rule: (a) 2026 high calls with the tag >= 15 rows and model right <= 25%... and because the tag is about the level, not
news, also reported: (a') the share of the high calls carrying it. (b) history 2021-2025: the board over-projects the tag
group by 0.5+ points pooled and in >= 4 of 5 seasons; (c) the 2026 replay agrees in sign. The same rows at weeks 8-17 are
reported for contrast (if early and late over-project alike it is the scale, already re-fit without a win on 2026-10-25).

## Result, addendum
- History, START pool: top fifth weeks 3-7 -0.07 pooled (over by 0.5+ in 2 of 5 seasons); weeks 8-17 -0.29 (2 of 5); the rest
  of START -0.02 / -0.13 (1 of 5). By position, top fifth weeks 3-7: QB -0.75 (4 of 5 at -1.1 to -1.8, 2023 +1.6), RB +0.35,
  WR -0.39, TE +0.68. Fails (b) overall.
- 2026: 35 of the 105 high calls are top-fifth rows, model right 43% (30% of the miss); the other 70 are right 29%.
- Verdict: no model lead. The high calls are not a bias the board shows on history; on them the market is close to fully right
  (model - actual +3.0 at a gap of +3.0), so it is information the model does not have. Process items only.
