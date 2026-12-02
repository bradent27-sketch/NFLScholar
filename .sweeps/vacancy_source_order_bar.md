# `v2_vacancy_source_order` - bar set 2026-11-01, before the harness run

User: "Do the receiver vacancy bug". The vacancy pass hands out each out player's volume one source at a time, and each
pass reads volumes the earlier ones grew. The source order was the board's row order: sorted by points, where every out
player has 0.00, so arbitrary (quicksort). The RB game-script harness moved ~120 WR/TE rows in 48 team-weeks (45 with 2+
WR/TE out; Tyler Johnson NYJ 2025 week 8 11.29 -> 10.04) with no WR/TE change. Repro: the same board in two row orders gave
Deep 8.22 / 8.47 targets and Tight 5.73 / 5.59.

The flag: sources by team, pre-injury carries + targets descending, then name; pecking-rank ties by name. Tests: any row
order gives the same split; targets are conserved.

This is a correctness fix. The split was a coin flip among orders, so no accuracy gain is expected.
- **Ships if:** no START position is worse by more than +0.01, and START-ALL is within +-0.005.
- **Reported, not gating:** rows moved and team-weeks touched. Every moved row should be on a team with 2+ out receivers or
  2+ out backs; anything else is traced.

Harness v2, 2022-2025 weeks 3-17, one arm: `vso=+v2_vacancy_source_order`.

**Run 1 (2026-11-02 00:56): the arm never ran.** `--variant` is not repeatable in scripts/backtest_component.py, so the second
`--variant "pfs=..."` replaced `--variant "vso=..."`; the boards hold only base and pfs. Re-queued as
`--variant "vso=...;lean=..."` (semicolon form). Same bar, unchanged.
