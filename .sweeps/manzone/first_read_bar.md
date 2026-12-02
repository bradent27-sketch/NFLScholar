# Man/zone matchup (accuracy idea 9) - first-read gate, set 2026-11-24 before the read

User 2026-11-24: "I like idea 9. Go ahead with that." Work order: `docs/accuracy_ideas_2026-11-23.md`, idea 9 (retries
audit C1b, closed 2026-10-21 for lack of seasons: best START-TE -0.0137, CI spans 0, cross-season -0.0074 / +0.0259).

## Data (`coverage_check.py`, log alongside)
nflverse participation carries `defense_man_zone_type` (MAN_COVERAGE / ZONE_COVERAGE) for 2018-2025 (8 seasons; 2016-2017
empty; 2026 not covered, so live stays on PFF). Joined to play-by-play targets by game and play.

## The read (`first_read.py`)
Offline, no model change. WR and TE targets, regular season. For each player-game in weeks 3-17, 2019-2025 (2018 is prior
only): his yards on that game's targets, predicted as targets x a yards-per-target from his own history before the game.
- Base: his overall yards per target (this season to date + prior season x p, shrunk to the position mean).
- Matchup: his man and zone yards per target (each shrunk toward his overall with k targets), weighted by the opponent's man
  rate to date (shrunk to the league with k_d plays), over the same at the league man rate; strength s as an exponent.
- An oracle arm uses the man rate the defense actually played in that game: the ceiling of any pre-game matchup.
Held out by season: k, p, k_d, s chosen on the other six seasons, scored on the seventh.

## Gate (set before the read)
Build the participation-based scheme inputs and refit (the doc's Add step) only if, for TE or for WR:
- the held-out matchup arm cuts receiving-yard MSE (given targets) in at least 6 of 7 seasons, AND
- pooled by at least 0.5% (the ideas doc's feature bar).
Otherwise idea 9 closes with the 7-season evidence (the doc: "the value is closing a question left open for lack of data").
If the oracle arm itself is under 0.5%, no pre-game version can pass, and the read says so.

## Result (2026-11-24): FAILS the gate - idea 9 closed, nothing built
Held out by season, 2019-2025 weeks 3-17 (`first_read.log`, `first_read_share.log`):

| channel | TE pooled | TE seasons better | WR pooled | WR seasons better | oracle (TE / WR) |
|---|---|---|---|---|---|
| yards on his targets | +0.033% | 3 of 7 | +0.009% | 3 of 7 | +0.02% / +0.04% |
| his targets, given the team's | +0.018% | 4 of 7 | +0.030% | 2 of 7 | +0.15% / -0.30% |

Gate: -0.5% pooled and 6 of 7 seasons. Every fold chose the heaviest shrinkage on the grid (k 200 / 500 targets), which
pulls the man and zone splits back to the player's overall rate, i.e. no matchup. Even the oracle (the coverage mix the
defense actually played that game) is under 0.5%, so no pre-game version can pass.
Why (`stability.py`, `stability20.py`): a receiver's man-minus-zone yards per target does not carry from one season to the
next (year-to-year r +0.07 WR, 355 pairs; -0.05 TE, 78 pairs; 20+ targets against each coverage). Defenses do differ
(man rate 0.14-0.70, sd 0.11, year-to-year r 0.37), but there is no stable receiver trait for them to meet.
Scope: the free participation labels (their vocabulary changes in 2023: BLOWN / COMBO appear), not PFF's. The shipped PFF TE scheme matchup is not touched by this; C1b
found weakening it made 2024-2025 worse (strength 0.5 +0.0097, prior weight 0 +0.0091), so it stays as shipped.
