# Prop engine refit on the new stat columns (backlog next step 3) - bar set 2026-11-01, before the run

User: "...and then prop engine refit afterwards". data/prop_engines.json was fit on the board's stat columns before
v2_stat_recal_own_history / _game_script re-predicted them; data/prop_probability.py reads '_pre_recal_<stat>' so the engine's
own linear recalibration does not run twice. Question: does an engine built on the shipped columns do better - most of all QB
passing yards, where the game script adds the margin and team total the engine never saw?

Rows: deep-audit panel, scripts/deep_audit.prop_rows (weeks 3-17, played, the stat's min projection on the board's pre-recal
column, projected QB starters). The shipped column is rebuilt on the panel: v2_rb_game_script_rush's multiplier on RB rushing
yards / TDs (m from the panel's implied points), then the shipped recal table (own history + game script).
Variants per stat (M1 empirical spread in all three):
  E0  today: the pre-recal column, the engine's linear recalibration (none for attempts / completions / INTs)
  E1  the shipped column, the engine's linear recalibration on top
  E2  the shipped column as the mean, no recalibration
Forward-chained (train on seasons before t, score t = 2023-2026): CRPS. 2026 posted lines (last priced line before kickoff,
Pinnacle then DraftKings): Brier against the outcome, and the side record at a 5%+ gap to the book (reported, not gating).
A stat's installed engine switches from E0 to E1 or E2 only if, against E0:
  (1) CRPS lower pooled 2023-2026 and in >= 3 of 4 test seasons, and
  (2) the 2026 posted-line Brier is not worse by more than 0.002.
If both pass, the lower pooled CRPS wins; E2 (one recalibration, not two) is taken when within 0.1% of E1.
Stats the recal does not move (attempts, completions) are E0 by construction and not re-scored.

## Result (2026-11-01; .sweeps/prop_refit_run.txt)
CRPS vs E0 pooled 2023-2026 (seasons better), 2026 posted Brier change:
- passing yards: E1 -0.77% (3/4) -0.0013; E2 -1.23% (4/4) -0.0007 -> E2
- passing TDs: E1 -0.56% (2/4), E2 -0.91% (2/4), Brier +0.006 -> E0
- interceptions: E1 +0.78% (1/4), E2 -0.09% (1/4) -> E0
- carries: E1 -0.02% (2/4), E2 +0.05% (2/4) -> E0
- rushing yards: E2 -0.31% (4/4), Brier -0.0039 -> E2
- targets: E2 -0.43% (4/4), no posted lines -> E2
- receptions: E2 -0.40% (4/4), -0.0019 -> E2 (E1 -0.17%)
- receiving yards: E2 -0.45% (4/4), -0.0010 -> E2 (E1 -0.23%)
Installed: the five E2 engines ("mean": "board"); passing TDs, INTs, carries, attempts, completions unchanged.
Side records at a 5%+ gap, 2026 (E0 -> E2): passing yards 0.381 (63) -> 0.415 (82), still losing; receiving yards 0.516 ->
0.523; receptions 0.542 -> 0.539; rushing yards 0.508 -> 0.506.
