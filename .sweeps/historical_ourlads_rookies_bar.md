# Diagnostic: week-1 rookie volume with the archived depth chart (`v2_historical_ourlads`) - set 2026-11-02, before the run

Backlog M20. Backtests give a week-1 rookie the position's 15th-percentile snap share because the Ourlads preseason role
floor is live-only (`not historical_target`). `v2_historical_ourlads` (off) lets a past season's weeks 1-3 read the frozen
pre-week-1 archive (external_data/ourlads_depth_charts_history.csv, 2022-2025), which is what a live pre-kickoff board does.

Harness v2, 2022-2025 weeks 1-2, arm `ho = +v2_historical_ourlads`. Not a ship test (live boards already read the chart).
What it answers: with the chart on, are week-1 rookies with real roles still projected far under?
- Reported: rookies with 5+ actual targets (WR/TE) or 10+ carries (RB) in week 1 and 2, projected vs actual volume, base vs
  ho (base: 2.0 vs 7.0 targets, 3.7 vs 12.9 carries in week 1); START-ALL and per-position deltas.
- If ho closes most of the gap, M20 is a backtest artifact plus the rookie-RB 0.0-carry check. If not, the live floor needs
  work before 2027 week 1.
