# Weekly Projections — methodology

`data/weekly_projections.py`. Full derivation reasoning lives in that
module's own docstrings (and each helper function's docstring) — this doc
is the orientation plus the validation results, same split
`docs/draft_hq_methodology.md` uses for the draft engine (that file for
"how is this number actually made", this one for the same on the weekly
side, plus the backtest).

## What this is, and how it's different from what already existed

Player Search already has a next-game projection
(`data.transforms.build_player_projection`) for one player at a time —
recent-form/season blend × opponent-allowed × pace × alignment. This module
projects the **whole** skill-position pool for one week at once, for the
Weekly Rankings tab, and adds inputs that single-player model doesn't have:
prior-season blending (weighted down as the current season's own sample
grows), snap-share/route-share "role confidence" that changes how fast a
player's own small sample gets trusted, and a game-script read against the
Vegas-implied spread for the target week.

It is built by **composition**, not from scratch — every external signal
reuses a primitive already in production elsewhere in this app:

| Signal | Reused from |
|---|---|
| Opponent-allowed rates | `data.transforms.build_stat_allowed_matrix` (same one `build_player_projection` uses) |
| Pace | `data.loaders.load_team_pace` |
| Game script | Same bucket edges as `data.matchup_signals.game_script_sensitivity_curve`, vectorized across the whole pool instead of one player at a time |
| Injuries | `data.draft_sources.fetch_injury_report` |
| Scoring | `data.transforms.score_projected_stats` (same function `build_player_projection` scores with) |

## The one shrinkage mechanism

Every per-game rate (targets, carries, yards, TDs, ...) goes through the
same weighted blend:

```
in_season_rate = 0.6 * trailing-4-game average + 0.4 * season-to-date average
w_current       = games_this_season / (games_this_season + K[stat])
blended_rate    = w_current * in_season_rate + (1 - w_current) * prior
```

`prior` is the player's own prior-season rate when he has one, else the
CURRENT season's games-weighted position average (a rookie or new-role
player lands on the position baseline, not on nothing). `K` is bigger for
touchdowns/interceptions than for volume stats, so lumpy scoring stats get
pulled toward the prior harder on a small sample. Role confidence (recent
snap share + PFF season route rate) scales `K` down for a confirmed
every-down role and up for a thin one, per `K_EFFECTIVE_RANGE`.

This is the literal mechanism behind "the current season should outweigh
the past as the sample grows": `w_current` climbs from 0 toward 1
automatically as `games_this_season` increases — there's no separate
schedule to hand-tune, one formula produces the behavior for every stat.

## Why Vegas is used the way it is, not the way it failed before

`data/odds_market.py` already ran a real backtest (748 player-seasons,
2023–2025) on scaling a player's SEASON projection by his team's Vegas
implied points, and it made the projection worse at every strength tested —
see that module's own docstring. This module deliberately does **not**
repeat that: no flat "multiply by implied team total" anywhere.

What it does instead: for each player, bucket his own real games by that
game's actual final margin (same 4 buckets `game_script_sensitivity_curve`
uses — Trailed big / Lost close / Won close / Won big), then read his
projection off that curve at the **market's implied margin** for the
target week (`implied_points − implied_allowed` from
`data.odds_market.implied_team_points`), the same "interpolate this
player's own measured curve at the target value" pattern
`data.matchup_signals.efficiency_elasticity_curve` already uses for
opponent softness. This is a personalized read of how THIS player's role
has actually shifted with game state, not a league-wide scale-by-offense-
quality — a materially different technique, not the same one applied
again. Capped at ±15%, applied only to volume stats (targets, receptions,
receiving yards, rushing attempts, rushing yards) — never touchdowns (too
sparse per player-game to bucket reliably) and never passing volume (a
QB's own dropbacks are far stickier to game state at the team level than
an individual skill player's role is).

## A real bug found building this: the injury discount contaminated the backtest

`fetch_injury_report(year)` always returns each player's **most recent**
designation — correct for a live, current-week projection, but wrong for
validating a PAST week months or years later, since by then it's reporting
that player's last designation of the entire season (often 'Out' from
season-ending IR, or an unrelated 'Questionable' from some other week),
applied uniformly regardless of which week is actually being tested.

Measured: this alone was discounting or zeroing out roughly **1,000 of the
~2,000** skill-position player-weeks in the 2025 backtest below, and was
the dominant source of what first looked like a broad, systematic
under-projection across every position (bias around −2 points/player
before this was isolated — see the git history of this file's own drafting
process for the full before/after chase, not reproduced here). Fixed by
adding `apply_injury=False` to `build_weekly_projections` for backtesting
only — the live app (and the Weekly Rankings tab) always calls with
`apply_injury=True`, where "most recent designation" is exactly right.

## August 2026 pass — the components, and what each one measured

Every change in this pass is a named, individually switchable component
(`data.weekly_projections.MODEL_FEATURES`) evaluated with
`scripts/eval_weekly_model.py` on **2024 and 2025, weeks 5-17, 8,107 paired
player-weeks**. "Paired" is load-bearing: per week, every variant is scored
on the intersection of the player pools all variants produced, so a
component that merely drops a few hard-to-project players can't look like an
improvement. Injuries are off in every run (`apply_injury=False`) for the
reason in the section above.

Three of the six shipped. The other three are still in the code, still
switchable, and are documented here with the numbers that kept them off —
same discipline `docs/draft_hq_methodology.md` applies to the three changes
it built, measured and rejected.

### Defense-profile reliability correction — not yet an accuracy claim

The original quality-adjusted defense estimator divided each individual
player-game by that player's own season average, then averaged those ratios
by defense. That is vulnerable to a low-volume replacement: a 75-yard relief
appearance against a 35-yard personal baseline looks like a 2.1× defensive
failure even if the offense's full QB passing game was ordinary. A live
Houston audit exposed this exact problem, but the flaw was not Houston-only.

Weekly Rankings now aggregates every projected position's rows into one
offense-versus-defense game before estimating the defense. It compares each
position-team total to that offense's own positional baseline and computes a
recency-weighted **pooled observed / expected** factor, with four neutral
league-average games as a transparent sparse-stat prior. Real zero-output
position games are retained; player-row count is never treated as evidence.
QB rushing, RB rushing, RB receiving, WR receiving, and TE receiving are
separate inputs. QB team rushing yards are floored at zero before forming a
baseline because box-score kneels can make net QB rushing negative.

The raw weekly offense (`game_team`) is preserved before the current-roster
merge, so a player's later team after a trade cannot rewrite the historic
offense-vs-defense assignment. Role-conditioned profiles use the same
team-game grain; QB passing deliberately bypasses role overlays, including
when the optional volume×efficiency rebuild is enabled.

This is a **data-integrity correction**, not a fitted performance claim. It
has deterministic all-stat partition-invariance tests and a no-leakage 2025
smoke backtest, but it must complete the project's locked multi-season
evaluation before becoming evidence of an accuracy improvement or a reason
to retune calibration/clip settings.

### Partial-game player evidence and expected-QB gate — data integrity, not an injury forecast

The weekly box-score feed contains a player’s recorded snap percentage, but
not a trustworthy historical injury timestamp or the clock time at which he
left a game. A quiet box score is therefore never enough to label a player
injured or to discard a normal lower-volume outing.

For a player’s own full-game production history only, Weekly Rankings removes
a game when the measured participation makes it an unusually clear
interruption:

- two QBs split the game’s offensive snaps in a normal relief range;
- an established player falls to at most 50% of snaps and at most 60% of his
  prior established role;
- a previously fringe same-position teammate takes a partial role in that
  exact game after the established player’s exit; or
- an established player is sharply reduced in a **28+ point win**, the narrow
  final-score pattern consistent with late-game rest.

The filter requires a real matched weekly snap source. Missing or zero-filled
snap data is explicitly left alone, and mild workload changes remain evidence.
An excluded row is removed from player rate averages, current-season evidence
counts, role trends, and expected snap shares; it remains in the raw
offense-team game used for defense profiles. The player popup records the
count and reason so a user can audit it. This fixes a denominator/data-shape
problem; it has not been presented as a measured accuracy improvement.

Quarterbacks have an additional participation rule: exactly one expected QB1
per team receives normal passing and rushing volume. A manual QB1 selection
is strongest. In a cold start, a lone 65% prior-season incumbent can be
automatic; in season, the candidate must be recently active for that team and
show a clear full-snap most-recent eligible game. All nonstarters receive zero
normal QB volume rather than inheriting a relief-game per-appearance rate. An
ambiguous room is held at zero until a visible manual selection resolves it.
This prevents a backup QB from appearing as a plausible 5–10 point weekly
option merely because he threw during a replacement or garbage-time drive.

### Local preseason depth-chart evidence

The model can use a user-imported snapshot of printer-friendly Ourlads depth
charts. This is a local-file import only: the app does not fetch, scrape,
automate a signed-in session, or contact Ourlads at projection time. The
raw pages and derived local snapshot stay outside Git. The parser preserves
the source's QB/RB/TE and `LWR`/`RWR`/`SWR` labels, source order, timestamp,
and availability class. In the experimental V2 path, an `lc_red` player is
an **unconfirmed chart warning**, not a medical determination: the resolved
player keeps the conditional depth-role signal unless a target-week injury
report or explicit manual availability override confirms that he is out. The
released V1 baseline keeps its prior red-row behavior as a control.

For a live preseason Week 1-style cold start, a uniquely matched first-listed
QB is a QB1 eligibility signal with this precedence: manual choice, imported
chart, clear prior-season incumbent, then an explicit unresolved room. A
current availability source can veto the chart; chart colour alone cannot. It
does not affect historical targets or in-season selection. For RB, WR, and
TE, imported chart order is a **low-evidence role floor**, not a workload
forecast: it can prevent a verified new starter from being treated as an
unknown, but it cannot reduce an established role or assert full snaps,
targets, carries, or equal workloads across the three listed WR formations.
For V2 RBs, a team-constrained allocator now distributes core-RB snaps,
carries, and targets separately among credible functional RBs, retaining an
explicit other-RB remainder. It uses stable player identity, literal source
rank, same-team and active-game evidence, draft signal, current availability,
and clear pre-absence/return segments. Fullbacks are excluded from the
core-RB allocator and retain only their own historic touch rate.

An optional local `data/availability_overrides.csv` supports an explicit
target-week decision when the public/current report needs correction. Its
columns are `year,week,team,player,status,plays_probability,workload_if_active,note`.
It is ignored by Git, resolves by stable ID/full name/reviewed alias/unique
suffix in that order, and refuses an ambiguous player rather than guessing.

### Headline: before this pass vs. what ships now

```
                        n      MAE     RMSE     bias   rank-corr   weeks won
before (Aug 2026)     8107    4.710    6.440   +0.176    0.654
AFTER                 8107    4.422    6.292   -0.640    0.689       26 / 26
naive trailing-4      8107    4.615    6.508   -0.126    0.668

by position (MAE / rank-corr):
  QB   6.759 -> 6.357    0.433 -> 0.476     22-4
  RB   4.687 -> 4.340    0.690 -> 0.727     26-0
  WR   4.691 -> 4.380    0.616 -> 0.643     26-0
  TE   3.717 -> 3.605    0.602 -> 0.622     24-2
```

The most important line is the third one. Before this pass the model was
**behind** a naive trailing-4-game average on both MAE and rank correlation
— the previous pass's own write-up says so, and flagged it as unexplained.
It is now ahead of that baseline on both, at every position, and it beat the
previous model in every single one of the 26 weeks tested.

### `role_volume` — SHIPPED, and it is essentially the whole improvement

The measured failure it fixes: of the 25 largest upgrades the old model made
over a trailing-average baseline, **sixteen were backup quarterbacks** — Joe
Milton, Joshua Dobbs, Kedon Slovis, Jalen Milroe, Tyson Bagent, Taylor
Heinicke — projected 12 to 17 points for a week they spent holding a
clipboard. The mechanism was subtle and entirely structural: a backup's
per-GAME rate is computed over the games he actually appeared in, which are
garbage-time drives where he really did throw the ball, so his rate looks
like a starter's on a small sample; every shrinkage path then pulls that
small sample toward the POSITION's average per-game production, which is a
starter's workload. Nothing in the model could tell the two apart.

Snap share tells them apart cleanly and without a judgment call. The
component re-denominates the position baseline from "per game played" to
"per FULL-SNAP game" and gives each player his own expected share of one
(`expected_snap_share`), and scales a prior-season per-game rate by the
change in his role since (`ROLE_VOLUME_CLIP`). It also catches the opposite
case for free, which is the one worth getting right: Tyler Shough went 4% ->
54% -> 90% -> 82% -> 95% -> 99% of snaps over six weeks of 2025, and a
four-appearance window reads him as a starter three weeks before a season
average would.

```
                        MAE      rank-corr    weeks won
role_volume vs base   -0.212      +0.035        26 / 26
```

**One real design decision inside it, settled by measurement.** The first
version averaged snap share over the player's TEAM's last four games,
scoring a week he missed as a zero. That reads a backup correctly and a
returning starter completely wrong — a back who missed two weeks came back
projected at a third of his role, and the startable-RB pool got materially
worse (MAE +0.28, rank-corr -0.09, losing 19 of 26 weeks). Averaging over
his last four APPEARANCES answers the question a start/sit call actually
asks — how big is his role when he is out there — and leaves "is he playing
at all" to the injury feed, which is the input that knows. Both readings
still separate the backups: over their last four appearances Joe Milton sits
at 21% of snaps and Joshua Dobbs at 18%, against 100% for a starter.

**Two bugs it exposed, both caught on real data rather than by inspection**,
both in the same place — what to do with a player who has no measured role
at all:

- `np.nan_to_num(share, nan=1.0)` treats "no snap data" as "every snap",
  which put three undrafted rookie running backs at the very top of a week-1
  board (Jacory Croskey-Merritt at 24.7 projected points). The position's
  own median share is the honest stand-in.
- In a cold start the share has to be read off the prior season, and reading
  it as "share when he appeared" hands a mop-up QB3 a starter's baseline off
  three blowouts — it put a third-string quarterback at QB5 overall on the
  2026 week-1 board. A cold start has no injury feed answer to "is he the
  starter", so it uses share of the whole team season instead (see
  `season_snap_share`'s two modes).

### `role_matchup` — SHIPPED, measured NEUTRAL, kept because it was the ask

This is the requested mechanism, made concrete: "a defense soft to a
possession receiver and airtight deep", "a receiving back vs. a high-volume
runner", "a high-completion QB vs. a high-ADOT low-completion QB" are all
one question — how good is this defense against a player who does THIS for a
living — and one mechanism answers all of them. Every player gets a role
label from his own measured season-to-date profile (never a hand-assigned
list, which goes stale the week a role changes); the defense gets a separate
rating per role; a player is priced against the rating for players like him,
shrunk toward the defense's overall rating by how much role-specific
evidence exists. Labels are TERCILES of the qualifying pool, not fixed
thresholds, so "downfield relative to his peers" means the same thing in a
season whose league-wide ADOT has moved.

It assigns roles correctly on real data — Chase, Nacua, St. Brown and
Flowers land as short/possession receivers, Tyreek Hill as deep; McCaffrey,
Achane and Bijan Robinson as receiving backs against Henry and Taylor as
rushers; Goff and Herbert as quick passers against Mayfield and Mahomes as
downfield ones.

It does not measurably help.

```
                                        MAE     rank-corr   weeks won
role_matchup on top of role_volume    +0.000     -0.001       12 / 26
   (at ROLE_MATCHUP_K = 4, the first try)  +0.006  -0.002     12 / 26
```

Kept, at `ROLE_MATCHUP_K = 10`, on the same grounds `HISTORY_MATCHUP_CLIP`
was kept in the previous pass: it is exactly the mechanism that was asked
for, it is measurably harmless (RMSE is a hair better, 6.378 -> 6.369; WR
and RB MAE a hair better, QB and TE a hair worse), and it makes the model's
matchup read legible. It is **not** claimed as an improvement. The honest
read on why it doesn't move anything: a defense plays ~9 games, splitting
those three ways leaves 2-4 observations per bucket, and the shrinkage that
keeps that from being noise also keeps it from being signal.

### `calibration` — SHIPPED

A projection should be a conditional expectation: among every player
projected for 20 points, the average one should score 20. This model's
wasn't. The top 15% of each position came in **+2.6 (QB), +2.0 (RB), +2.3
(WR), +0.5 (TE)** above what they actually scored, and regressing actual on
projected gave a slope well under 1 at every position — over-dispersion, not
bias. That is what selection always produces: the players a noisy projection
ranks highest are disproportionately the ones its own noise pushed up.

The correction is a per-position line, `actual ~ a + b * projected`,
**fitted on 2021-2023** — deliberately outside the 2024-2025 evaluation
window, so it is a measurement rather than a curve fitted to its own test
(`scripts/fit_weekly_calibration.py`).

Two things about how it is applied were settled by measurement, not taste:

- **Fitted on the whole pool, not the startable pool.** Fitting only on the
  top 40 per position produced slopes of 0.58-0.65 with intercepts of
  3.4-6.1 — a fine description of the top of a position and a transform that
  turns a 2-point bench receiver into a 5-point one.
- **Applied one-sided**, `min(projection, line(projection))`. The whole-pool
  line crosses the identity around 13/10/8/7 points (QB/RB/WR/TE), so it
  shrinks above that and *inflates* below — and the bulk does not need
  inflating. The two-sided version bought every startable gain and cost
  +0.116 whole-pool MAE, winning 1 week of 26, entirely from lifting several
  hundred near-zero bench rows. Clipping it to the shrink half keeps the
  correction where the defect is.

```
                                       MAE     RMSE   rank-corr   weeks won
calibration on top of the above       -0.076   -0.077   +0.000      24 / 26
startable-pool MAE:  QB -0.069   RB -0.202   WR -0.289   TE -0.109
startable bias:      +0.80 -> -0.81 (QB), +0.81 -> -0.09 (RB), +0.87 -> -0.38 (WR)
```

It is a monotone transform inside a position, so it **cannot** change who is
ranked above whom and does not pretend to. What it changes is the level —
which is what a projected point total is read for when it sits next to
FantasyPros' and the market's numbers on the same row.

### `teammate_vacancy` — SHIPPED, but unmeasured, and flagged as such

When a team's WR1 is ruled out his targets do not evaporate; they go to the
other receivers, and a model built on games he played in cannot know that.
This redistributes a sidelined player's projected targets and carries onto
his healthy teammates in proportion to their own volume, then scales the
stats that ride on that volume, capped (`VACANCY_ABSORB = 0.75`,
`VACANCY_MAX_GROWTH = 1.40`).

**It is not measured and cannot be by this harness.** It fires only off the
live injury feed, and the backtest runs with injuries off, so it is inert in
every number above — the shipping model's measured results are identical
with it on or off. It ships anyway as a judgment call: a receiver's targets
demonstrably do not disappear when he is inactive, so ignoring it is
knowably wrong rather than merely unmeasured. The constants are conservative
for exactly that reason.

A real bug in it was caught by a unit test rather than by inspection: the
first version recovered a sidelined player's vacated volume as
`projection / injury_multiplier`, and a player ruled Out has a multiplier of
exactly 0.0 — so his projection is 0 and there is nothing to divide back
out. It silently redistributed zero for every Out player, which is the only
case that matters. The pre-injury volume is now stashed by the position loop.

### `volume_efficiency` — BUILT, MEASURED, REJECTED

The industry-standard layering: project OPPORTUNITY first (attempts,
carries, targets), then apply a per-opportunity efficiency to it, with
efficiency evidence counted in opportunities rather than games and shrunk on
published stabilization ranges. The motivation was real and measured — the
old model over-projected the top 15% of every position on every counting
stat at once, WR targets +11% / receptions +16% / receiving yards +18%,
which is the signature of yardage being modelled as its own independent
per-game rate rather than as opportunities × efficiency.

```
                                       MAE     rank-corr   weeks won
volume_efficiency on top of role_volume  +0.051   -0.005     5 / 26
```

Rejected. The diagnosis was right and the fix did not follow from it: the
shrinkage target for a top player's efficiency is his own prior-season
efficiency, which is also high, so the layer didn't pull down the players
that were over-projected. `calibration` addresses the same defect directly
and does work. The code stays, off, with this note.

### `game_env` — BUILT, MEASURED, REJECTED

Market-implied team total plus venue, with the elasticities measured on
**2019-2023** (21,330 player-games, outside the evaluation window): log-log
elasticity of a player's own game-to-season ratio against his team's implied
points is QB 0.416, TE 0.301, RB 0.168, WR 0.140, and indoor/outdoor is
QB 1.070, TE 1.052, WR 1.040, RB 1.001.

```
                                     MAE     rank-corr   weeks won
game_env at measured elasticity     +0.012    -0.000     11 / 26
game_env at half elasticity         +0.006    -0.000     10 / 26
```

Rejected at both strengths. QB rank-corr does improve (+0.013 at full
strength, and +0.034 on the startable-QB pool) which is not nothing given QB
is the model's weakest position — but it is one position moving inside noise
against a whole-pool cost, and that is not enough to ship on.

**The largest effect measured in that study is deliberately unused.** Wind,
in outdoor games at 15+ mph: QB 0.880 against 1.017 in calm air, TE 0.907,
WR 0.895, and RB unaffected at 0.965 — teams run more into a wind, which is
exactly the right shape for the effect to be real. nflverse populates `wind`
and `temp` AFTER a game is played, not when the schedule is published, so a
backtest would happily consume it and report an improvement the live model
could never reproduce: on the Thursday you actually set a lineup that column
is empty. Recorded so the next person to spot the wind column knows it was
measured, and why it was left out anyway. A real forecast feed would make
this the most valuable single addition available to this model.

### `v2_pff_alignment_matchup` (WR/TE slot/non-slot defense residual) — BUILT, MEASURED, REJECTED

The user's proposed design, built as specified: a WR/TE's own slot-rate /
non-slot-rate mix (`data.pff_alignment.load_weekly_alignment_profiles`, time-
valid weekly-grain PFF data, in-season only — 2025 is the only year with
weekly-grain files, see `pff_imports/`) run through the opponent's shrunk
slot vs. non-slot allowed rate (`aggregate_alignment_defense_profiles`),
blended as `player_factor = slot_rate * defense_slot_ratio + (1 - slot_rate)
* defense_non_slot_ratio`, expressed as an incremental residual against the
position-normal blend, double-shrunk toward 1.0 by both sides' confidence,
and clipped to `ALIGNMENT_DEFENSE_RESIDUAL_CLIP = (0.90, 1.10)`
(`alignment_defense_residual_multiplier` in `data/pff_alignment.py`). Wired
into the existing matchup step for targets/receptions/receiving_yards only —
touchdowns stay neutral, same reasoning as everywhere else in this model.

```
                                          MAE       rank-corr   weeks won
WR (whole pool)                        -0.003        -0.000      11 / 17
TE (whole pool)                        +0.001        +0.000       6 / 17
START-WR (startable, decision pool)    +0.022        -0.004       7 / 17
START-TE (startable, decision pool)    +0.082        -0.026       4 / 17
```

Paired A/B, `DEFAULT_FEATURES` vs `DEFAULT_FEATURES + v2_pff_alignment_matchup`,
2025 weeks 2-18 (week 1 excluded: cold start / season-prior fallback is a
separate code path). Rejected. The whole-pool WR number looks like a win but
is exactly the false signal `scripts/eval_weekly_model.py`'s own docstring
warns about — a pool dominated by bench players who are trivially easy to
rank. The population that actually drives a start/sit decision lost on both
metrics, worst on START-TE (4-13 losing weeks, +0.082 MAE — a larger loss
than either whole-pool WR gained). Most likely cause: 2025 is the only season
with weekly-grain PFF alignment data, so even with
`ALIGNMENT_DEFENSE_SHRINKAGE_GAMES=4` the defense-side slot/non-slot split is
built on a handful of games per team at this point in the season — thinner
than what `role_matchup`'s existing defense-vs-position table already has to
work with. Not a parameter to retune (the shrinkage/clip constants are
already conservative starting defaults, not fitted claims); more likely just
needs more weekly-grain seasons before this evidence is worth trusting. The
code stays in place, reachable by the explicit feature name, for a future
re-study.

**Update, 2026-08-24, same day:** re-enabled in `V2_EXPERIMENTAL_FEATURES`
(only — `DEFAULT_FEATURES` is unchanged) at the user's explicit request, to
inspect real per-player/week numbers on a live V2 board while looking for a
fixable upstream cause rather than accepting the rejection at face value.
The Weekly Rankings decomposition table shows an "Alignment residual" column
whenever it's active. This is a diagnostic convenience, not a reversal of
the result above — if a real cause is found and fixed, re-measure before
promoting it anywhere; if the re-look just confirms the rejection, pull it
back out of `V2_EXPERIMENTAL_FEATURES` too.

**Update, 2026-08-26:** two changes, both per explicit request, neither yet
re-measured against `scripts/validate_weekly_projections.py`.

First, `v2_pff_alignment_matchup` was folded into `DEFAULT_FEATURES` when the
separate V1/V2 toggle was retired (see that commit) — it now ships live, not
experimental, despite the measured loss above.

Second, the mechanism itself was redesigned the same day, for two stated
reasons: (a) it was "normalizing too aggressively back to league average"
for a model that should be confident in its reads, and (b) multiplying an
alignment residual on top of the broad role/defense matchup was two
independent opinions of the same WR/TE matchup stacked together —
redundant. Fix: `alignment_defense_residual_multiplier` (in
`data/pff_alignment.py`) no longer divides by a position-normal alignment
mix, and no longer applies a second confidence-based shrink toward 1.0 on
top of each alignment's own sample-size shrinkage — see that function's own
docstring. And in `data/weekly_projections.py`, its output now REPLACES the
broad matchup multiplier for a WR/TE stat with available alignment evidence,
rather than multiplying alongside it. Separately, the 2024 weekly-grain PFF
archive (`pff_imports/2024/weekly/`) — the "more seasons of evidence" fix
the original rejection's own "likely cause" pointed at — is now present and
loaded (previously excluded even at cold start; see
`ALIGNMENT_PRIOR2_MAX_WEIGHT`'s own comment).

The A/B numbers above describe the OLD incremental design measured against
2025-only evidence. They do not describe current behavior. Re-run the
backtest before drawing any conclusion about this component's accuracy —
in either direction.

**Update, 2026-08-26, same day, re-measured:** paired A/B via
`scripts/eval_weekly_model.py`, isolating exactly `v2_pff_alignment_matchup`
(`DEFAULT_FEATURES` with vs. without that one flag — every other component
held identical), 2025 weeks 2-18, same window as the original measurement
above.

```
                                          MAE       rank-corr   weeks won
WR (whole pool)                        -0.001        -0.001       8 / 17
TE (whole pool)                        -0.018        +0.000       8 / 17
START-WR (startable, decision pool)    -0.069        +0.024      11 / 17
START-TE (startable, decision pool)    +0.025        +0.002       8 / 17
```
(Sign convention here: negative MAE / positive rank-corr = alignment wins.
"weeks won" = weeks alignment's own MAE beat the without-alignment variant's.)

START-WR — the scope the original 2026-08-24 rejection failed worst on after
whole-pool WR's misleading near-zero "win" — reverses outright: -0.069 MAE,
+0.024 rank-corr, winning 11 of 17 weeks. START-TE moves the other way, a
small MAE loss (+0.025) though its rank-corr still edges in alignment's favor
(+0.002) — a much smaller and more ambiguous effect than the old design's
+0.082 MAE / 4-13 losing weeks on the same scope. Whole-pool WR/TE are
essentially a wash either way, consistent with those pools being bench-heavy
and easy to rank regardless of matchup detail. QB/RB are unaffected, as
expected (alignment only ever touches WR/TE targets/receptions/receiving_yards).

Kept ON in `DEFAULT_FEATURES` either way, per explicit instruction: "if it
doesn't pass don't just remove it, just report the statistics." This is not
a pass/fail gate — these are the current honest numbers, not a claim the
component is settled. Re-run this A/B again after any future change to
`alignment_defense_residual_multiplier` or its inputs.

## Backtest — one honest pass, not an iterated one

`scripts/validate_weekly_projections.py`. Every week in 2025 weeks 5–17,
using `as_of_week=<that week>` so no result the model is trying to predict
ever leaks into its own inputs (see `build_weekly_projections`'s own
docstring on this). Compared against a naive baseline (each player's own
trailing-4-game actual-points average) over the **same player pool** the
model produced that week — not the whole league (that inflates a naive
baseline's apparent accuracy by padding it with hundreds of near-zero
bench/DST/K rows that are trivially easy to predict; see the script's own
comment on this for the numbers before the fix).

The model's constants (`STAT_K`, the clip ranges) were set from the
reasoning above, run through this backtest ONCE, and left alone — tuning
them against this exact script's own output would be fitting to the test
set, not validating against it.

```
                    n      MAE      bias     rank_corr
Model (all pos)   4093    4.651    +0.280      0.655
Naive baseline    4093    4.582    −0.080      0.663

Model by position:
  QB   n=444   MAE=7.015   bias=+0.705   rank_corr=0.403
  RB   n=1067  MAE=4.663   bias=+0.209   rank_corr=0.706
  WR   n=1702  MAE=4.497   bias=+0.448   rank_corr=0.623
  TE   n=880   MAE=3.743   bias=−0.174   rank_corr=0.601
```

**Read honestly** (this paragraph describes the model as it stood BEFORE the
August 2026 component pass documented above — the table it refers to is the
pre-pass one; see the headline table in that section for where it stands
now): the model is essentially at parity with a simple trailing-average
baseline on this one-season backtest (MAE within 1.5%, rank correlation
within 1.2%), not a decisive improvement on either metric. It is not
overclaimed as one. What it adds over the naive baseline isn't
visible in these two numbers: a real prior-season floor for players with a
thin current-season sample (a naive trailing average has nothing to fall
back on for a player's first few games — this model does), explicit
matchup/pace/game-script context a bare average has none of, and a
touchdown-rate that's shrunk rather than taken at face value (naive treats
a fluky 3-TD game exactly like a normal one going forward). QB is the
weakest position (rank_corr 0.403) — a genuinely harder position to
project week-to-week because a single QB's role rarely shifts, so most of
the swing in his score is pure game-to-game variance in a small number of
big, discrete plays (a long TD run, a garbage-time INT) that no usage-rate
model captures.

## 2026-09-07 pass — practice-squad roster fix + cold-start receiver vacancy

Two changes, after a live 2026 Week-1 board review. The roster fix is a
reasoned correction; the receiver-room change was chosen from a backtest
(see item 2).

1. **Practice-squad players were entering the Week-1 pool.** A live season
   reads the nflverse roster feed (`data.loaders._load_feed_roster`), whose
   status vocabulary spells practice squad `DEV`. `_cold_start_pool`'s hard
   filter was a private `{'RET','CUT','RES','FA'}` set written against the
   frozen local snapshot's vocabulary and never updated for the feed, so
   ~540 practice-squad players/season (Cedric Tillman, Stone Smartt, Trey
   Palmer on 2026 NO, and the equivalent on every team) landed on the board
   with real snap shares and target volume. Fixed by pointing that filter at
   the shared `INELIGIBLE_ROSTER_STATUSES` set (`data.rb_role_allocator`) and
   adding `DEV`/`EXE` to it. A genuine Week-1 starter stuck on a lagging feed
   is still re-added by `apply_ourlads_starter_roster_overlay` (starters
   only) or a `data/availability_overrides.csv` row.

2. **`v2_receiver_cold_start_vacancy`** promoted to `DEFAULT_FEATURES`
   (cold start only). Symptom on the 2026 Week-1 board: a wideout left a
   team and his targets were not reclaimed by the remaining WRs, so the
   pass-capacity allocator's uniform WR/TE fit scaled the *tight end* up
   with them (LAC Gadsden after Keenan Allen, GB Kraft after Doubs+Wicks,
   TB Otton after Evans). This flag (`apply_cold_start_receiver_vacancy`)
   fixes it at the source: any WR/TE who held real role in last season's
   reference but is absent from this year's pool entirely has
   `RECEIVER_COLD_START_VACANCY_SURVIVAL` (0.70) of his prior share
   redistributed to the players who remain, weighted by each recipient's
   own current share — so the vacated targets flow to the other WRs before
   the capacity fit ever runs.

   Chosen over **`v2_wr_te_capacity_split`**, a same-goal lever that damped
   the WR/TE reconciliation instead of fixing the input. Three backtests
   (`.sweeps/wr_te_capacity_split_2022-2025.txt`,
   `receiver_cold_start_vacancy_wk1_2022-2025.txt`,
   `split_vs_vacancy_combo_2022-2025.txt`, all 2022-2025 wk1-2 / wk1, paired
   vs. the then-shipped stack):

   | config | ALL | WR | START-WR | START-TE |
   |---|---|---|---|---|
   | split ON (old default) | wash at every weight | +0.03…+0.13\* worse | +0.06…+0.22\* worse | −0.13…−0.35 better |
   | **vacancy ON, split OFF** | **−0.019\*** | **−0.098\*** (8-0) | **−0.275\*** | +0.117 (n.s.) |
   | both ON ("combo") | −0.008 (n.s.) | −0.077\* | −0.237\* | **+0.148\*** worse |
   | neither | −0.007 (n.s.) | −0.063\* | −0.101\* | +0.245 (n.s.) |

   `*` = bootstrap 95% CI excludes 0. Vacancy-alone is the only arm that
   moves ALL significantly in the right direction; it costs startable TEs
   ~+0.12 MAE (not significant, 2-6 by week) to route the vacancy where it
   belongs, on ~2.8× the startable population. Stacking both was strictly
   worse — the capacity split piles on after the vacancy layer already
   moved the volume, and it makes startable TEs significantly worse.
   `v2_wr_te_capacity_split` is retained as an opt-in flag only.

## 2026-09-07 — cold-start over-projection: deadband + season-phase calibration

A signed-bias check (`mean(pred - actual)`, wk1-2 2022-25) found the model
projects HIGH at cold start at **every** position — startable QB +1.07,
RB +1.41, WR +1.59, **TE +2.85** — and 8 of 8 weeks high at TE. This is the
opposite sign from the wk5-17 hold-out the single `WEEKLY_CALIBRATION` line
is fitted on, which is why every WR↔TE reallocation lever (`v2_wr_te_capacity_
split`, cold-start-vacancy cross-position bleed, the TE-2 dock) only ever
traded the error sideways: there is no under-projected room to move it to.

Two changes:

1. **`PASS_CAPACITY_DEADBAND` 1.0 → 0.5** (`data/pass_capacity_allocator.py`).
   The ±1 band left a re-shaped cold-start room (prior-year target shares
   summing past 100%) ~1 target/player over budget uncorrected. The per-stat
   bias is a volume problem (startable TE targets +0.9, receiving yards +9.7),
   so tightening the conservation fit is the on-target correction.

2. **Season-phase `WEEKLY_CALIBRATION` (v4)** — the single per-position line
   is refit on 2021-2025 and, for WR and TE only, split into two season
   phases: `WEEKLY_CALIBRATION_BY_BUCKET['cold']` for weeks 1-4 (the harder
   shrink), `['rest']` for weeks 5-18. QB and RB keep one line all year.
   `_weekly_calibration_for(pos, week)` does the lookup and is called at both
   calibration sites and the decomposition dialog.

   *How the scheme was chosen* (`scripts/fit_seasonal_calibration.py`:
   `--mode dump` builds every week 1-18 × 2021-2025 with
   `CALIBRATION_INPUT_FEATURES`, then `--mode analyze` runs a per-(pos, week)
   bias/slope grid and a bucketing bake-off, `--mode emit` prints the ship
   values). The per-week grid, startable pool, showed the cold-start *high*
   is a receiver-room effect that decays over ~4 weeks:

   | week | 1 | 2 | 3 | 4 | 5–18 mean |
   |---|---|---|---|---|---|
   | WR bias | +1.8 | −0.0 | +0.0 | +0.0 | −1.6 |
   | TE bias | +3.0 | +0.9 | +1.0 | −1.2 | −1.1 |
   | QB bias | +1.2 | −0.1 | +1.3 | +0.8 | +0.6 (noise, no phase) |
   | RB bias | +3.0 | +1.5 | +0.6 | −0.7 | −0.5 (wk1-2 only, too thin) |

   Bake-off (fit 2021-2023, scored held-out 2024-2025; re-checked fit
   2021-2024 / held-out 2025). Only WR and TE clear the bar and a 2-bucket
   split (`cold4_rest`) captures all of it — a third "late" bucket adds
   nothing; QB/RB bucketing is a wash-to-worse (d-START-MAE QB +0.010,
   RB +0.002), so they stay single.

   *A per-STAT calibration was checked and rejected.* The cold-start
   distortion is concentrated in `receiving_yards` for WR/TE (raw bias
   +10.6 / +11.6 in weeks 1-2), which the points-level cold bucket already
   absorbs (startable TE |bias| 1.07 → 1.01). An 11-stat × 2-bucket ×
   4-position layer bought no measured gain over the points bucket.

   *Held-out and end-to-end results.* Held-out 2025 startable MAE, v3 single
   line → v4: QB 6.47 → 6.47, RB 6.18 → 6.14, WR 6.10 → 6.03, TE 5.38 →
   5.25. Full-model A/B through `DEFAULT_FEATURES`, 2024-2025 wk1-17
   (`scripts/eval_weekly_model.py` logic, v3 globals vs v4 globals):

   | scope | START-MAE v3 → v4 | startable bias v3 → v4 |
   |---|---|---|
   | ALL | 4.554 → 4.518 | −0.42 → −0.56 |
   | START-QB | 6.251 → 6.247 | −0.12 → −0.22 |
   | START-RB | 6.250 → 6.215 | +0.12 → −0.04 |
   | START-WR | 6.478 → 6.390 | −0.41 → −0.71 |
   | START-TE | 5.560 → 5.404 | −0.51 → −0.78 |

   Startable MAE — the ranked metric — improves at all four positions, most
   where it was aimed (WR −0.088, TE −0.157); rank correlation is flat
   (±0.01), so lineup ordering is unchanged. **Known cost, accepted:**
   startable bias drifts ~0.15-0.30 more negative on QB/WR/TE, concentrated
   in the in-season weeks (not the cold weeks this targets) — the same
   MAE-for-bias trade the v3 two-sided line already made. Re-fit whenever
   `DEFAULT_FEATURES` or `PASS_CAPACITY_DEADBAND` changes: `--mode dump` then
   `--mode emit`.

## 2026-09-07 — implied-total elasticity moved to per-stat

`v2_game_total_elasticity` (one flat per-position exponent — QB 0.42 — applied
to *every* projected stat alike) was replaced in `DEFAULT_FEATURES` by
`v2_game_total_elasticity_perstat`, which carries a separately fitted exponent
per `(position, stat)`. Motivation, from a live 2026 Week-1 board review: an
underdog QB (ARI's Brissett, implied team total 18.75 vs a 22.7 league mean)
was getting his pass **attempts** scaled by `(18.75/22.72)^0.42 = 0.92`, on top
of an independent opponent-pace multiplier (0.93) that largely encodes the same
"this team will be behind" fact. A trailing team does not throw the ball 8%
less — pass volume is game-script and pace, not scoring environment.

The fitted QB exponents (`_GTE_PERSTAT_FITTED`, from
`scripts/fit_game_total_elasticity_perstat.py` on 2016-2023) bear that out:
`passing_attempts` **0.030**, `passing_completions` 0.083, `passing_yards`
0.138, `passing_tds` 0.266. The scoring-environment signal lands on TDs and,
softly, yardage — and barely touches attempts.

Held-out confirm, 2021-2023 **and** 2024-2025, weeks 3-18
(`scripts/gte_perstat_confirm.py`, `.sweeps/gte_perstat_confirm_*.txt`):

```
                              dMAE 2021-23    dMAE 2024-25 (held out)   CI excl 0
ALL (points)                    -0.001          -0.000
START-QB (points)               +0.040          +0.023                   no
START-TE (points)               -0.041          -0.059                   no
passing_attempts (startable)    -0.136          -0.196                   yes (2024-25)
passing_completions (startable) -0.066          -0.110                   yes (2024-25)
passing_yards (startable)       -0.580          -0.606                   no (close)
```

Points-level it is a wash (ALL ≈ 0.000), with a small, non-significant
startable-QB points cost and small WR/TE gains. The decisive line is the
volume breakdown: pass attempts and completions get materially and
significantly more accurate — which is what a Week-1 QB board, dominated by
pass-volume-driven projections, is actually read for. End-to-end on 2026
Week 1: Brissett 31.8→34.2 att / 214→226 yд; Herbert (−10 favourite)
37.6→34.3 att / 277→259 yд — the flat 0.42 had been symmetrically inflating
the favourite and deflating the underdog.

The two flags are mutually exclusive on the implied-total channel
(`_game_total_stat_multipliers`); venue is unaffected (its own flag).
`GAME_TOTAL_ELASTICITY_BY_STAT` values are now inlined; the fit script's JSON
override still layers on top if a re-fit writes one.

**Deferred:** `WEEKLY_CALIBRATION` was fitted against the old
`CALIBRATION_INPUT_FEATURES` (flat flag in the set). The ALL-scope move is
~0.000, so a re-fit is a queued follow-up, not a blocker — same call the
`v2_pff_defense_prior_blend` ship made. Re-fit: `fit_seasonal_calibration.py
--mode dump` then `--mode emit`.

## 2026-09-07 — cold-start receiver-room over-projection: two fixes tried, both rejected

Live 2026 Week-1 case: LAC's Oronde Gadsden II (a returning TE-2 who played
~62% of snaps in 2025, charted TE-2 again in 2026) projected for a **0.92**
expected snap share — the exact value of `RECEIVER_COLD_START_VACANCY_MAX_SHARE`.
Cause: three LAC tight ends who time-shared the *other* TE role in 2025 (Fisk
0.35, Dissly 0.32, Conklin 0.30) all left, `v2_receiver_cold_start_vacancy`
**summed** their shares (further inflated by the `_blend_with_prior2` step,
which pulls Conklin toward his 2024 NYJ starter role and Dissly toward his
2024 SEA role), and redistributed 70% of that ~1.2 pool onto the remaining
TEs weighted by current share — pinning the biggest incumbent at the cap.
The LAC TE room summed past 2.0; David Njoku (charted **TE-3**) sat at 0.34
while Gadsden sat at 0.92.

Snap share is genuinely not conserved to 100% — a team runs one, two, or
three TEs per play, so a room legitimately sums to ~1.2–1.5 for TE and
~2.1–2.4 for WR (measured 2025: LAC TE 0.89, ARI TE 1.52, PHI TE 1.21, league
WR ~2.2) — but it *is* bounded, and by a real team signal.

### `v2_cold_start_room_budget` — BUILT, BACKTESTED, REJECTED

Clamp the sum of a team's WR (or TE) room shares to `prior_room_snap_budget`
(that team's own prior-season Σ of whole-season participation shares) ×
`(1 + COLD_START_ROOM_BUDGET_TOLERANCE)`, water-filling the excess out of the
players the Ourlads chart lists as deep reserves first
(`apply_cold_start_room_snap_budget`), only scaling the protected top tier
if zeroing the whole unprotected tail is not enough. On the live board it did
exactly what was wanted: LAC TE room 2.07 → 1.15, Gadsden 0.92 → 0.59,
Njoku 0.34 → 0.03, Kolar 0.82 → 0.53.

```
scripts/sweep_cold_start_room_budget.py, wk1-2 2022-2025, paired vs the shipped stack
                     n   MAE base   MAE var     dMAE            95% CI     wk W-L
ALL               2358      4.882     4.902    +0.019  [+0.005,+0.034] *     0-4
WR                1016      5.306     5.353    +0.047  [+0.012,+0.086] *     0-4
START-WR           417      6.964     7.041    +0.077  [+0.013,+0.153] *     1-3
TE                 459      3.566     3.562    -0.005  [-0.040,+0.037]       3-1
START-TE           151      4.512     4.471    -0.042  [-0.128,+0.035]       2-2
startable recv-yд  568     30.416    30.725    +0.308  [+0.066,+0.583] *     0-4
```

Rejected. It reshapes ~115 rooms per Week 1, not the ~5 pathological ones,
and the depth-chart protection is not robust on the frozen historical
Ourlads charts — it water-filled genuine WR1s to the floor (2025 NE Stefon
Diggs 0.63 → 0.03, projected 8.3 → 1.7, actual 11.7). Every significant
move is a *regression*; the only improvements (whole-pool TE, startable TE)
are not significant. Kept as an opt-in `MODEL_FEATURES` flag, OFF.

### Dampening the vacancy pool itself — BUILT, BACKTESTED, REJECTED (not kept)

The narrower alternative: leave rooms alone, just stop the *vacancy* step
over-counting. Read each departed player's **unblended** prior-season share
(so `RECEIVER_COLD_START_VACANCY_MIN_SHARE` can drop a real 2025 bit-part),
then fold a room's departures instead of summing them — largest in full,
each additional at half, a hard `0.80` ceiling (`_effective_vacated_pool`).
On the board this took Gadsden 0.92 → 0.81.

```
scripts/sweep_vacancy_dampen.py, wk1 2022-2025, 3-arm (none / raw vacancy / guarded vacancy)
GUARDED vs RAW        n   MAE raw   MAE grd    dMAE            95% CI     wk W-L
ALL               1208     4.853     4.866    +0.013  [+0.002,+0.024] *    1-3
TE                 245     3.586     3.695    +0.109  [+0.082,+0.150] *    0-4
START-TE           77      4.253     4.563    +0.311  [+0.136,+0.563] *    0-4
START-WR          209      6.831     6.896    +0.065  [-0.075,+0.178]      1-3
```

Rejected and **not** kept in the tree. Same failure shape as the room
budget: the pool cap trims ~300 legitimate redistributions across the slate
to correct ~5 pathological ones, and it makes startable TE significantly
worse than the shipped raw vacancy. The `GUARDED-vs-NONE` and `RAW-vs-NONE`
arms both still show the original startable-WR win (−0.275 / −0.339), so the
vacancy feature itself stays exactly as it was.

**Net: the shipped `v2_receiver_cold_start_vacancy` is unchanged** by the two
room/pool-sizing attempts above. Both cost more accuracy across the slate
than they save on the handful of inflated rooms.

## 2026-09-08 — surgical vacancy-recipient guards (`v2_vacancy_bump_cap` SHIPPED)

Third pass, after the two failures above. Insight: don't touch the pool size
or any non-recipient — the thing to shape is *how far one recipient can be
moved*. Three opt-in flags, each guarding only the redistribution
(`apply_cold_start_receiver_vacancy`), each gated to recipients **with a real
prior role** so a no-prior rookie inheriting a departed starter's whole job
(Sam LaPorta, DET 2023, sole rostered TE after the Hockenson trade) keeps the
full inheritance — the earlier ungated version stranded him at 0.32:

- **`v2_vacancy_bump_cap`** — no one prior-role recipient gains more than
  `RECEIVER_COLD_START_VACANCY_MAX_BUMP` (0.15) from a team's vacancy;
  leftover pool dropped.
- **`v2_vacancy_growth_cap`** — post-vacancy ≤ pre-vacancy ×
  `RECEIVER_COLD_START_VACANCY_GROWTH_CAP` (1.35), with a `MIN_ABS_GAIN`
  (0.12) absolute floor. The cold-start analogue of the in-season
  `VACANCY_MAX_GROWTH`, which the cold-start path never had.
- **`v2_vacancy_chart_split`** — split the pool by Ourlads chart rank so a
  vacated role flows to the charted starter, not to a returning backup the
  chart still lists behind him. Pool total unchanged.

`scripts/sweep_vacancy_recipient_guards.py`, wk1 2022-2025, vs the shipped
stack:

```
arm            ALL       WR        TE        START-WR      START-TE      START-QB
bump_cap     -0.010    -0.002   -0.045*    +0.098 n.s.   +0.350 n.s.   -0.052
growth_cap   -0.007    +0.004   -0.042*    +0.084 n.s.   +0.333 n.s.   -0.125
bump+growth  -0.012*   -0.001   -0.055*    +0.147*       +0.353 n.s.   -0.109
all3         -0.015*   -0.008   -0.059     +0.128 n.s.   +0.206*       -0.109
```

(`*` = bootstrap 95% CI on the pooled weekly dMAE excludes zero. START-TE
n=77 — the small, noisy cold-start pool the calibration section already
flags; its CI spans zero and the by-week record is 1-3, not a rout.)

**`v2_vacancy_bump_cap` shipped** (`DEFAULT_FEATURES`, 2026-09-08). It is the
only arm with **no CI-excludes-0 regression on any pool**: `bump+growth`
makes START-WR significantly worse, `all3` (the chart-split stack) makes
START-TE significantly worse, and chart-split alone barely moves the target
case (it hands the charted TE-1 the pool instead). `bump_cap` improves
whole-pool TE significantly (−0.045) and ALL slightly (−0.010), for a
START-TE cost that stays inside noise. On the live 2026 board it takes **LAC
Gadsden 0.92 → 0.75** (and MHJ 0.92 → 0.84, Kolar 0.82 → 0.65 — both also
vacancy-inflated).

Known residuals, accepted at ship: it does not reach the ~0.62 a clean fix
would give — 0.75 is a returning TE-2 who genuinely absorbs *some* of a
departed rotation — and it clips a real incoming TE-1 whose own prior role
was also starter-level (Darren Waller, NYG 2023) by more than it should. A
second gate on the recipient's *own* prior ceiling would tighten that; not
built. `MAX_BUMP = 0.15` is a first-pass value, not swept. A
`WEEKLY_CALIBRATION` re-fit is the deferred follow-up (the ALL move is small,
same grounds as the per-stat-elasticity ship — re-fit both together:
`fit_seasonal_calibration.py --mode dump` then `--mode emit`).

`v2_vacancy_growth_cap` and `v2_vacancy_chart_split` stay switchable and OFF.

## 2026-09-08 — `v2_td_volume_shrink` (regress cold-start WR/TE TD rate to league) — BUILT, BACKTESTED, REJECTED

Observation: a projected WR1 off a TD-unlucky season (Justin Jefferson, 2
receiving TDs in 17 games on a bottom-tier 2025 offence) stays anchored near
that rate. `credibility_shrunk_td_prior` weights the player's own rate by his
OPPORTUNITY count - a ~550-target WR keeps ~91% of his rate though only
~15 TD *events* stand behind it - and it regresses toward a per-game position
mean diluted by every low-snap WR, which for a WR1 barely moves and can pull
down.

`v2_td_volume_shrink` re-does the shrink for WR/TE `receiving_tds` at cold
start: credibility from the 2-year TD COUNT (`n / (n + 12)`), regressed toward
`LEAGUE_TD_PER_TARGET[pos]` × the player's own projected target rate
(`td_volume_shrunk_prior`). On the live 2026 board it does the right thing
two-sided: Jefferson 0.25 → 0.32, Lamb 0.36 → 0.52, Burden 0.20 → 0.36 up;
St. Brown 0.62 → 0.58, Kittle 0.39 → 0.33, G. Wilson 0.54 → 0.48 down.

```
scripts/sweep_td_volume_shrink.py, wk1 2022-2025, vs the shipped stack
scope        n      MAE base   MAE var    dMAE             95% CI      wk W-L
ALL        1208      4.843     4.868    +0.024  [+0.006,+0.042] *      0-4
TE          245      3.541     3.639    +0.099  [+0.068,+0.134] *      0-4
START-WR    208      6.929     6.950    +0.020  [-0.064,+0.124]        2-2
START-TE     77      4.603     4.558    -0.044  [-0.272,+0.164]        2-2
receiving_tds MAE, startable WR/TE:  0.445 -> 0.475  +0.030 [+0.020,+0.043] *  0-4
```

Rejected. Every significant move is a regression, **including the target
stat** (startable WR/TE `receiving_tds` MAE +0.030, CI excludes 0). The
`LEAGUE_TD_PER_TARGET` anchors (WR 0.052, TE 0.058) applied to every player's
projected volume systematically lift the position - the TE ledger is ~all `+`
shifts toward a per-game rate a tight end does not hit in a single game -
because selection means the low-observed-rate players get pulled up while
credibility protects the high ones from coming down. Regressing an unlucky
rate UP adds more error than it removes on this window.

**Strength sweep** (`TD_VOLUME_SHRINK_STRENGTH` 0..1, two passes: `--strengths
0.25,0.4,0.55,0.7,1.0` then a softer `--strengths 0.1,0.175,0.25`, same
window): no dilution passes.

```
strength    ALL       WR       TE      recv_tds MAE   recv_tds MEDIAN
0.10      -0.010*  -0.021*   -0.007      +0.012*         +0.025
0.175     -0.007   -0.017    +0.003      +0.013*         +0.028
0.25      -0.004   -0.015*   +0.011      +0.015*         +0.030
0.40      +0.000   -0.013    +0.030*     +0.017*         +0.033
0.55      +0.005   -0.010    +0.047*     +0.021*         +0.039
1.00      +0.024*  +0.010    +0.099*     +0.029*         +0.049
```

`receiving_tds` MAE is significantly worse at **every** strength down to 0.10,
and its MEDIAN error never improves - so the TD projections themselves get
less accurate however lightly the shrink is applied. `START-TE` (a ship-gate
pool) is +0.129\*/+0.119\*/+0.127\* at strengths 0.10/0.175/0.25 - a
consistent, significant startable-TE regression at every soft strength,
because the shrink pulls elite TEs' durable red-zone TD rate (real role, not
luck) down toward a league mean. The whole-pool WR points improvement at
0.10-0.25 (-0.015\* to -0.021\*) is *not* coming from the TDs (which got
worse): it is measured on the full ~180-WR pool - mostly deep guys whose own
TD rate is noise - is non-monotonic across strength, and does not touch
targets/QB/RB (the shrink only edits the WR/TE `receiving_tds` line, verified
- no cross-position path). Kept as a switchable flag, OFF.

## 2026-09-08 — `v2_rookie_backup_wr_dampen` (dock a charted rookie backup WR) — BUILT, BACKTESTED, REJECTED

Live 2026 case: J. Michael Sturdivant (GB rookie, no NFL history) charted
`RWR-2` on Ourlads, projected **0.32 expected snaps / ~1.9 targets** behind a
GB WR room that lost Doubs. He gets the 0.16 rank-2 role floor AND a slice of
the cold-start vacancy pool. ~12 other rookie deep-WRs (Antonio Williams,
Caleb Douglas, Bryce Lance, ...) show the same shape.

`v2_rookie_backup_wr_dampen`: a no-prior WR the chart lists at slot rank >= 2
is pulled to `ROOKIE_BACKUP_WR_SHARE` (0.06) instead of the 0.16 floor, and
`apply_cold_start_receiver_vacancy` gives him zero weight (a departed WR1's
snaps flow to the proven WRs and the charted WR1, not a rookie 4th). Rank-1
no-prior WRs - a charted rookie *starter* - are untouched. On the board it
takes Sturdivant to ~0.05 snaps and correctly nukes Zavion Thomas, Chris
Bell, Barion Brown, Josh Cameron; the GB vacancy it removed from Sturdivant
lands on Bo Melton (a 3rd-year vet) instead.

```
scripts/sweep_rookie_backup_wr_dampen.py, wk1 2022-2025, vs the shipped stack
scope       n      MAE base   MAE var    dMAE             95% CI     wk W-L
ALL       1208      4.843     4.853    +0.009  [-0.006,+0.024]       1-2
WR         514      5.369     5.382    +0.013  [-0.018,+0.044]       1-2
TE         245      3.541     3.559    +0.018  [+0.002,+0.040] *     0-3
START-WR   208      6.929     6.952    +0.022  [-0.008,+0.058]       1-2
```

Rejected. Nothing improves; whole-pool TE is significantly worse (allocator
knock-on - cutting rookie WR targets re-spreads the team budget onto the TE
room against a noisy Week-1 actual). The deeper reason is in the ledger: a
charted rank-2 rookie WR is a genuine **boom/bust** population. The flag
correctly zeroes the camp bodies (Malik Heath, Jalin Hyatt, Xavier Gipson,
all 0 pts) but also docked **2023 Puka Nacua** (5th-round rookie, charted a
backup, behind injured Kupp Week 1 -> 21.9 pts) and 2022 Christian Watson /
Romeo Doubs.

**Strength sweep** (`ROOKIE_BACKUP_WR_DAMPEN_STRENGTH` 0..1, two passes:
`--strengths 0.3,0.5,0.7,1.0` then a softer `--strengths 0.1,0.2,0.3`), with a
direct test of the "the docked guys mostly produce nothing" hypothesis:

```
strength   ALL      WR       TE     START-WR   START-TE   START-WR MEDIAN-AE
0.10     -0.002   -0.005   +0.002     -0.004     +0.003        +0.000
0.20     -0.002   -0.005   +0.002     +0.014     +0.005        +0.000
0.30     -0.001   -0.005   +0.005*    +0.014     +0.009        +0.000
0.50     +0.004   +0.007   +0.007*    +0.016      --           +0.000
1.00     +0.009   +0.013   +0.018*    +0.022      --           +0.000

what the dock hits:   n   mean act  median act  % under 5   Σ|err| base->var
strength 0.10         3     5.30       4.80        67%         9.1 -> 9.3
strength 0.20        11     6.05       4.80        55%        50.9 -> 48.3
strength 0.30        17     4.46       1.90        65%        70.6 -> 66.9
strength 0.50        20     4.09       0.95        65%        80.9 -> 79.5
strength 1.00        25     5.27       4.80        52%       114.7 -> 114.6
```

No strength passes, including the ultra-soft 0.10-0.20. Nothing improves
significantly in the right direction at any strength (WR is a flat -0.005,
never starred). TE turns significantly worse by strength 0.30 and stays there
(allocator knock-on - cutting rookie WR targets re-spreads the team budget
onto the TE room against a noisy Week-1 actual). The startable-WR **median**
error is +0.000 at every strength (no improvement even on the outlier-robust
metric the eye-test appeals to). And - the point of the "what the dock hits"
table - the population is **not** the near-zero group that premise assumes: at
strengths 0.2-0.5 the *median* docked WR scored ~1-5 pts and only 52-65%
landed under 5; at 0.10 the dock fires on only 3 player-games in four seasons
(median actual 4.8) and total abs error goes the wrong way (9.1 -> 9.3). A
charted rank-2 rookie WR who ends up with a real 3-5 target role is common,
not rare - so docking the whole population trades "too low on the zeros" for
"too low on the many who play". Kept as a switchable flag, OFF.

## 2026-09-08 — `v2_rookie_backup_wr_dampen_narrow` (the same dock, gated on a proven trio) — SHIPPED 2026-09-09 (untestable; eyeball judgement)

The narrower gate the section above flagged as "the shape that might survive":
fire the same 0.16 -> `ROOKIE_BACKUP_WR_SHARE` (0.06) share dock **only** when
the rookie's team already has >= `ROOKIE_BACKUP_WR_NARROW_MIN_AHEAD` (3)
*established* WRs (finite prior-season role share >=
`ROOKIE_BACKUP_WR_NARROW_ESTAB_SHARE` = 0.10) charted AHEAD of him. A team that
lost a starter no longer has three proven rank-1 WRs, so the gate structurally
cannot catch a WR1-injury inheritor (2023 Puka Nacua) or a rookie who won a
real camp role. Share dock only - no vacancy-weight zeroing
(`count_established_receivers_ahead` + a `& (_estab_ahead >= 3)` on the
`rookie_charted_backup` mask). On the live 2026 board it fires correctly:
Sturdivant 1.91 -> 0.07 targets (his freed share -> Bo Melton, a GB vet), plus
Zavion Thomas (CHI), Josh Cameron (JAX) and ~5 small rookies.

```
scripts/sweep_rookie_backup_wr_dampen_narrow.py, wk1 2022-2025, strengths 0.2/0.35/0.5
every scope, every strength:  dMAE = +0.000   (narrow gate caught NOBODY)
```

Not rejected - **untestable**. The `v2_historical_ourlads` archive is exactly
2019-2025 (extended back from 2022 in `115651f`) and weeks 2+ are not cold
starts, so this is the entire available cold-start backtest, and zero historical
Week-1 cases match "rank-2 no-prior WR behind a fully-established trio". Every
rank-2 rookie the broad flag docked in that window was behind an *incomplete*
room - precisely the case this gate is built to skip. So it demonstrably works
on the 2026 board and provably never fired on seven years of historical openers;
shipping it is low-risk but formally unvalidated.

**Shipped to `DEFAULT_FEATURES` 2026-09-09** at the user's explicit request,
overriding the backtest-gated convention for this one flag because no backtest
can ever bind on it (0 historical hits, root-caused to the `not
historical_target` gate on the Ourlads preseason role-floor block at
`weekly_projections.py:7392` - `ourlads_role_rank` is all-NaN in every
backtest). Validated by eye on the live 2026 Week-1 board: 8 rank-2 no-prior
WRs, all deep reserves, none startable. One-line reversible. The residual risk
is a post-snapshot injury to a WR charted ahead of one docked reserve turning
him into a real role mid-week; magnitude is small (~0.06 share on players
otherwise projected 3-4 targets).

## 2026-09-08 — `v2_td_career_regress` (regress a TD-light season to the player's OWN career rate) — BUILT, BACKTESTED (gated + ungated), REJECTED

The successor idea to `v2_td_volume_shrink`: instead of a league/position
anchor, regress cold-start WR/TE `receiving_tds` toward the player's OWN
opportunity-weighted CAREER TD-per-game rate (sum tds / sum games across up to
`TD_PRIOR_CREDIBILITY_SEASONS` = 4 looked-back years), with a pull that GROWS
with how much career he has:

```
season_factor = clip((role_seasons - 1) / (TD_CAREER_REGRESS_SEASONS_FULL - 1), 0, 1)
vol_factor    = career_targets / (career_targets + TD_CAREER_REGRESS_OPP_K)   # K = 200
pull          = TD_CAREER_REGRESS_STRENGTH * season_factor * vol_factor
out           = last_rate + pull * (career_rate - last_rate)
```

Two-sided; never fires under `TD_CAREER_REGRESS_MIN_ROLE_SEASONS` (2) role
seasons or a non-finite career rate; alternative to `v2_td_volume_shrink` on
this channel (`career_regressed_td_prior`, wired off `_prior_rate_pre_cred`).
Eye-test on the live 2026 board (strength 1.0) is exactly the ask - UP: Lamb
+0.157, Kupp +0.105, Kelce +0.102, Jefferson +0.100, Diggs +0.087, Andrews
+0.060; DOWN: G.Wilson -0.172, D.London -0.127, Adams -0.073, Pickens -0.079;
untouched where career == recent: Kittle 0.389->0.389, A.J. Brown ~flat.

```
scripts/sweep_td_career_regress.py, wk1 2022-2025, strengths 0.3/0.6/1.0
strength      ALL       WR       TE      START-WR   START-TE   recv_tds  recvTD-medn
0.30       -0.003*   +0.003   -0.023     +0.036*     -0.015     +0.004*     +0.019
0.60       -0.004    +0.001   -0.024     +0.034      +0.019     +0.004*     +0.017
1.00       -0.004    +0.002   -0.025     +0.035      -0.064     +0.002      +0.017

what it moves:  n    n up   n down   mean|d|   Sum base|err| -> var|err| (recv_tds, touched set)
0.30           151    75      76      0.052     55.5 -> 52.6
0.60           198    99      99      0.051     76.9 -> 74.2
1.00           242   119     123     0.058     91.6 -> 89.4
```

Fails the bar: **START-WR +0.034..+0.036, CI-excludes-0 at strength 0.30** - a
real regression on a decision pool. `receiving_tds` MAE on the startable pool
is also marginally worse (+0.004\*, and its MEDIAN +0.017..+0.019). The
favourable side is genuine but sub-significant: whole-pool TE -0.023..-0.025
at every strength (never starred, n too small on 4 slates), ALL -0.003\*/-0.004,
and the touched set's own recv_td error always drops (Sum|err| 55.5->52.6 etc).
Direction is honestly two-sided (75 up / 76 down at 0.30).

First hypothesis for the START-WR cost was the DOWN arm on ascending WRs
(G.Wilson 0.53->0.36, D.London 0.48->0.36) being dragged toward a career
average still weighted by their weaker early seasons.

**v2 - role-comparability gate added and RE-SWEPT (2026-09-08): did not help,
made it worse.** The gate (recent opp/g within [0.60, 1.67] x career opp/g,
mirroring `blend_comparable_td_priors`) removed ~1/4 of the moved set, mostly
DOWN moves (n_down 76 -> 63 at strength 0.30):

```
scripts/sweep_td_career_regress.py (gated), wk1 2022-2025
strength      ALL       WR       TE      START-WR   recv_tds
0.30       -0.001    +0.010*  -0.024     +0.036*     +0.004*
0.60       -0.001    +0.009*  -0.024     +0.034      +0.004*
1.00       -0.001    +0.011   -0.026*    +0.035      +0.002
```

START-WR is still +0.036\* at strength 0.30 (unchanged), and whole-pool WR
went from flat (+0.003, v1) to a SIGNIFICANT regression (+0.009\*..+0.011\*),
while ALL lost its small v1 improvement. So the START-WR cost is NOT the
down-regression of ascending WRs - it is the UP arm: rescuing a TD-light
startable star (Jefferson 0.25 -> 0.35) adds projected TDs that mostly meet a
Week-1 zero, the exact mechanism that killed `v2_td_volume_shrink`. The anchor
(league mean vs own career mean) does not matter; regressing startable pass-
catcher TD rates UPward loses MAE against a mostly-zero Week-1 actual every
time.

**Direction closed.** Four sweeps now - `v2_td_volume_shrink` (league anchor,
soft + full) and `v2_td_career_regress` (career anchor, gated + ungated), every
strength from 0.10 to 1.0 - and each one trips a CI-excludes-0 regression in a
decision pool (START-WR or START-TE or whole-WR). The only recurring favourable
signal is whole-pool TE ~-0.02..-0.10, which never once clears significance on
the 4-slate cold-start window. Both flags kept OFF and switchable; the machinery
(`career_regressed_td_prior`, `td_volume_shrunk_prior`, the per-season TD-count
context) stays in place for a future idea with a different mechanism.

## 2026-09-09 — `v2_pass_capacity_matchup_flex` (let a matchup tilt survive the pass-capacity reconciliation) — SHIPPED

`apply_pass_capacity_conservation` is the LAST step on the target channel. It
fits each team's RB and WR/TE targets to a real budget (`QB projected attempts
x league target/attempt`), and that budget is split into an RB slice
(`capacity x prior-season RB catcher share`, ~14%) and a WR/TE slice. Each
player's own +-22% forward matchup multiplier is already baked into `targets`
one step earlier - so when a matchup should tilt volume *toward* the RBs (a
checkdown-friendly coverage look), the model applies it, then this pass, whose
RB sub-budget never moved, reconciles it straight back out with a uniform
`budget/claim < 1` factor. The raw board over-claims team targets league-wide,
so that factor is nearly always < 1: matchup UP-tilts on RBs get shaved
systematically.

Two bounded relaxations were built behind the flag (both dials env-overridable,
`data/pass_capacity_allocator.py`):

- **(1) RB share band.** `rb_capacity = capacity x clip(model_rb_share, prior
  +- BAND)` where `model_rb_share = rb_claim / (rb_claim + wr_te_claim)`. The
  split follows this week's projected mix, clamped to `+-BAND` of the prior.
- **(2) Multiplicative factor deadband.** A group is also left unadjusted when
  its fit factor is within `[1/(1+M), 1+M]` - the whole room only ~M off
  budget.

```
scripts/sweep_pass_capacity_matchup_flex.py, in-season 2022-2024 wk4-14 (33 slates)
band  dead   ALL    START-RB   WR      RB tgt MAE  RB rec MAE  RB recYd MAE  Sigma tgt/att
0.03  0.00  -0.004  -0.062*   -0.001    -0.060*     -0.046*     -0.334*       .962->.962
0.05  0.00  -0.004  -0.071*   -0.001    -0.081*     -0.068*     -0.471*       .962->.962
0.08  0.00  -0.005  -0.060    +0.001    -0.108*     -0.091*     -0.609*       .962->.963
0.00  0.10  +0.003  +0.004    +0.002    +0.007      +0.003      +0.045        .962->.965
0.00  0.15  +0.016* +0.022*   +0.019*   +0.013      +0.007      +0.125*       .962->.979
```

(`*` = bootstrap 95% CI excludes 0. RB *MAE on the startable/pass-catching RB
pool. Sigma tgt/att = mean team catcher-targets / QB attempts - the
conservation guarantee.)

**Arm (2) REJECTED.** `M=0.10` is neutral-to-slightly-worse; `M=0.15` is a
significant regression across ALL / START-RB / WR / TE and pushes the
catcher-target ratio to 0.979 - it just reopens the team-target over-claim this
pass exists to close. Shipped default `M = 0.0`.

**Arm (1) SHIPPED at band 0.08.** RB startable targets / receptions /
receiving_yards MAE all significantly better at every band; START-RB fantasy
points significantly better at 0.03 and 0.05 (`-0.062*`, `-0.071*`), directionally
better at 0.08 (`-0.060`, CI just spans 0 - a mild overcorrection). No
significant regression on any decision pool at any band; `START-WR +0.019` at
0.08 is the only negative and is not significant. Conservation is untouched
(0.962 -> 0.963). The "RBs the flag lifted" table settles the mechanism: ~860
RB-slates carried a **-0.65-point SIGNED under-projection** at base, moving to
`-0.04` at band 0.08 - the allocator *was* washing out a real RB receiving
matchup edge. Shipped at 0.08 per user (the non-significant WR / START-WR
downtick is worth the larger, significant RB receiving-line accuracy;
`-0.108*/-0.091*/-0.609*` vs `-0.081*/-0.068*/-0.471*` at 0.05).

ALL-scope move is `-0.005`; `WEEKLY_CALIBRATION` re-fit deferred per the
established small-move precedent.

## 2026-09-10 — a partially-played target week no longer flips the board into as-of/backtest mode — BUG FIX

`historical_target` was `latest_observed_week >= as_of_week`. The instant the
FIRST game of the target week went final — a Thursday opener — that became true
for a live Week-1 board, with two visible consequences:

- `_cold_start_pool` filtered player identity to rows whose `week == as_of_week`.
  With one game played that is **only the two rosters that kicked off**, so the
  board collapsed from ~500 players to ~35 (2026: NE / SEA only).
- Every live path keyed off `not historical_target` switched off: the live
  injury feed, the market game-script read, and the Ourlads preseason
  role-floor block at `weekly_projections.py:~7400` (which also gates both
  rookie-backup gates). A live board silently became a backtest.

The target week's own box score was *not* leaking into the rates —
`_played_weeks_before` uses a strict `< as_of_week` — so this was a pool /
live-source regression, not a projection-leak one.

**Fix.** `historical_target` now also requires the target week to be genuinely
finished: a strictly later observed week (only a completed-season backtest has
one), OR `_week_is_complete(schedule_df, as_of_week)` — every REG game that week
carries a final score. A scoreless / unreachable schedule returns `True`, so a
backtest whose schedule feed is down keeps its old behaviour; the fix can only
ever make a live board *more* live. `_cold_start_pool` takes a matching
`target_week_played` argument and only applies its `week == as_of_week` identity
filter when that is true (the anti-leak reason for that filter — a later week's
post-trade team — cannot apply mid-week-1 anyway).

Verified: real 2026 Week 1 after the opener rebuilds to 503 rows / 32 teams,
`historical_target=False`, `cold_start=True`, live injury feed on; 2024 w1 /
2024 w10 / 2023 w18 backtests are unchanged (`historical_target=True`,
box-score pace proxy). New regression test
`test_partially_played_week_one_stays_a_live_cold_start_and_keeps_every_team`
pins that the opener's box score moves neither team's projection and no team is
dropped. 544 tests pass.

## 2026-09-14 — team pace leaked a single already-played game into that team's own live projection — BUG FIX

A second, narrower leak in the same family as 2026-09-10 above, reported by the
user against the same NE/SEA opener: their own frozen Week-1 projections were
moving anyway, even though the board/pool fix above was already live.

Root cause was one line downstream of `historical_target`, in the branch that
fix correctly keeps disabled: `pace = load_team_pace(year)` on the "live" side
of the pace source split (`weekly_projections.py:~6201`). `load_team_pace`
(`data/loaders.py:1096`) pulls nflreadpy's team-week stats for the whole year
with **no as-of-week concept at all** — it returns whatever nflreadpy currently
has. The moment any game in the target week goes final, that call starts
returning real one-game pace for exactly the team(s) that already played and
nothing for the rest, since `groupby('team')` only sees teams present in the
data. That frame is never empty once any 2026 game exists, so the existing
`if cold_start and pace.empty: use last season` fallback never fires.

Two effects, both keyed to a team that has already played THIS target week:

- `league_pace = pace['def_pace'].mean()` is computed from only the played
  team(s) — an N=1-or-2 sample standing in for a league average.
- `pace_mult = clip(opp_pace.fillna(league_pace) / league_pace, 0.85, 1.15)`
  (`weekly_projections.py:~8537`) is neutral (exactly 1.0) for every player
  whose opponent hasn't played yet, because `fillna(league_pace)` divided by
  that same `league_pace` cancels to 1.0 — **but** any player whose own team
  already played has a real opponent entry in `pace`, so that player gets a
  real, single-game, un-clipped-by-sample-size pace ratio instead of the
  neutral 1.0 every other frozen cold-start row gets. On 2026-09-10 that meant
  NE/SEA specifically (they are each other's only possible "already played"
  opponent in week 1). Checked again on 2026-09-14 with Week 1 nearly complete
  (30 of 32 teams already final, only the KC/DEN game outstanding), the same
  bug would by then have been live for the *entire* board — every player whose
  opponent was one of those 30 teams — not just two teams' rows.

**Fix.** `load_team_pace` takes an optional `through_week`; when given, it
drops any row with `week >= through_week` before aggregating — the same strict
cutoff `_played_weeks_before` uses everywhere else. The live branch now calls
`load_team_pace(year, through_week=as_of_week)`. For a target week that
genuinely hasn't started, this changes nothing (there was no such-week data to
drop anyway). For a target week that has partially started, it now correctly
returns empty, which lets the existing `cold_start` fallback do what it always
intended — fall back to last season's full-year pace for every team, not a
live read for a lucky/unlucky few.

Verified: `load_team_pace(2026, through_week=1)` is empty against real
9/14/2026 data even though the unfiltered call already returns real pace for
30 of 32 teams; the live Week-1 board still builds to 519 rows / 32 teams with
`historical_target=False`, `cold_start=True`. New test
`test_load_team_pace_through_week_drops_the_in_progress_week`
(`tests/test_loaders.py`) pins the cutoff directly against a mocked nflreadpy
response. 545 tests pass. `current_plays` / `load_team_weekly_plays` has the
identical unfiltered-source shape but is never read on the cold-start branch
(only `prior_plays` is), so it was left alone rather than changed speculatively.

## 2026-09-14 — PFF alignment/scheme lookup used the wrong team-code comparison for a traded-team roster mismatch — BUG FIX

Reported as "alignment profile doesn't populate for all receivers" - shows for
DK Metcalf and Alec Pierce, not for Michael Pittman Jr., Zay Flowers, or A.J.
Brown, all in the same week.

`lookup_alignment_profile`/`lookup_scheme_profile` (`data/pff_alignment.py`)
try a PFF `player_id` match first (currently always a no-op live - nothing
populates a real `pff_id` on the board frame yet), then fall back to a
name+team+position match. The stored `"team"` field on each archived profile
is deliberately the RAW PFF export value (`_TEAM_CODE_ALIASES`' own comment:
"raw player-role output remains exactly as supplied"), which for PFF is
sometimes a non-nflverse code - Baltimore exports as `"BLT"`, for instance.
The lookup's team comparison used the plain `_team_key()` (uppercase +
strip-non-alnum only) on BOTH sides instead of the alias-aware
`_canonical_team_key()` every OTHER identity match in this module already
uses (every `defense_team` key, the schedule-join home/away pair) - so
`"BLT"` (stored) was compared against `"BAL"` (this app's own board), never
matched, and Zay Flowers fell through to a neutral profile despite his real,
correctly-spelled row sitting right there in the archive.

Root-caused by direct inspection: all five reported names ARE present,
correctly spelled, in `pff_imports/2025/weekly/{1,10}/receiving_summary.csv`.
Metcalf and Pierce work because their archived team (`PIT`, `IND`) already
matches the live board's team with no aliasing needed. Flowers' archived team
is the quirky `BLT` - the bug above. Pittman and Brown are a DIFFERENT,
unfixed case: their live-board team this season (`PIT`, `NE`) is genuinely
not their 2025 archived team (`IND`, `PHI`) - a real offseason move, not a
code quirk - and `lookup_alignment_profile` is deliberately conservative
about trusting a name match across a team change (own docstring: "never
guesses which of two same-name players should receive an alignment effect").
Whether a trade should still carry the player's own alignment tendency
forward (probably still better evidence than neutral, especially at a Week 1
cold start) is a product call left open - see the session notes for where
that was raised.

**Fix.** Both lookups now compare `_canonical_team_key(stored team)` against
`_canonical_team_key(queried team)`, matching the pattern already used for
every other team-identity comparison in this file. The raw stored value
itself is untouched (still exactly as PFF supplied it) - only the comparison
during lookup is now alias-aware.

Verified against real 2026 Week 1 data: Zay Flowers now resolves
(`alignment_available=True`, `source_notes="Audited regular-season-only 2025
PFF player-alignment prior for Week 1 of 2026."`), Metcalf/Pierce unchanged
(still available, no regression), Pittman/Brown unchanged (still neutral,
correctly - team-change case, not a code-alias case). 545 tests pass.

The lookup feeds both scoring and display from the same call
(`weekly_projections.py:6878`), so this was never a display-only gap: a
missed match also meant that player's projection silently fell back to the
broad (non-alignment-specific) matchup multiplier for that stat.

## 2026-09-14 — PFF alignment/scheme lookup now carries a profile across a trade or a suffix-only name mismatch — FOLLOW-UP

Immediate follow-up to the team-code-alias fix above, which resolved Zay
Flowers but left Michael Pittman Jr. and A.J. Brown still neutral. Both were
explicit requests once traced to their actual root causes.

- **A.J. Brown**: exactly one `player`(+position) match exists in the
  archive, under `PHI` — his team on this season's board is `NE`, a real
  trade since the archive was built. `lookup_alignment_profile` previously
  discarded this outright (never trusts a name match across a team it
  didn't ask for). Now: when the team-scoped match is empty but the
  name(+position)-only match is exactly one row, that row is used, with
  `identity_quality='name_position_cross_team'` and a `source_notes`
  suffix recording the trade. A player's slot/wide/inline tendency is
  mostly personal, so this is materially better evidence than neutral at a
  Week 1 cold start.
- **Michael Pittman Jr.**: this app's own roster lists him as "Michael
  Pittman" (no suffix); PFF's export has "Michael Pittman Jr." - the strict
  name key (`_name_key`) never matched. New `_loose_name_key` reuses
  `data.utils.clean_name_for_merge` (strips Jr./Sr./II/III/IV/V, plus its
  curated first-name-variant table) as a FALLBACK, tried only when the
  strict key finds nothing at all, and trusted only when it then resolves
  to exactly one candidate — the same two-tier discipline
  `clean_name_for_merge`'s own docstring documents (a naive suffix-strip-
  always key would collide two different real players, e.g. Byron Murphy
  vs. Byron Murphy II). Pittman also changed teams (IND -> PIT), so both
  fixes fire together for him.

Two or more same-name matches at any stage (regardless of team, or after
the suffix retry) still returns neutral — this never guesses between two
real, distinct players. New test
`test_ambiguous_same_name_different_teams_still_returns_neutral` pins that
boundary; the existing team-change test now asserts the carried-forward
result instead of the old refusal.

Verified against real 2026 Week 1 data: all five names from the original
report now resolve (`alignment_available=True`) - Pittman and Brown via
these two fixes, Flowers via the team-alias fix above, Metcalf/Pierce
unaffected. 546 tests pass.

## 2026-09-14 — a charted RB ruled OUT no longer shrinks the team's own carry/target allocation — BUG FIX

Case study: Tampa Bay Week 1 2026, Sean Tucker OUT, Bucky Irving and Kenny
Gainwell active. Snap share correctly summed to ~100%+ (confirmed already
working). Carries and targets summed to only ~90%.

Root cause (`data/rb_role_allocator.py`, `allocate_preseason_rb_roles`):
`_other_fraction(charted_players)` reserves a residual slice of team
capacity for personnel not clearly in the top 3 of the depth chart - 5% at
3 charted, 10% at 2, rising further with fewer. Tucker's in-week
availability exclusion happens BEFORE this count is taken, so a 3-back room
reads as only 2 charted the moment its 3rd back is ruled out, and the
reserve jumps 5% -> 10% - correctly modeling "we don't know who the real
RB3 is" when that's actually the situation, but the SAME formula also fires
when the answer is "there is no RB3 this week, the only candidate is
confirmed out." Snap share has a rescue rescale for exactly this
(`RB_TEAM_SNAP_SHARE_TARGET`, already documented above); carries and
targets never got the equivalent pass, so that reserved slice - with
nobody eligible to claim it - simply vanished from the board's own touch
totals instead of landing back on the two real backs.

**Fix.** After each is allocated (and after the existing cross-team-
distrust bound), `carry_alloc`/`target_alloc` get their own rescale back up
to the full, un-reduced `carry_capacity`/`target_capacity` -
`_bounded_allocation(carry_alloc, carry_capacity)`, mirroring the snap-share
rescale exactly, with no individual-share cap (matching carries/targets'
own first allocation pass - only snap share has ever had one, since a
player's touches are already self-limiting relative to the snaps he's
rescaled to).

This is a deliberate, mechanical choice, not a claim that `_other_fraction`
is wrong: it does not distinguish "genuine preseason role ambiguity" from
"a confirmed weekly injury," and could instead have been fixed by teaching
it that distinction directly. The rescale was chosen as the lower-risk of
the two options on an already heavily-tuned formula, and is exactly the
existing snap-share precedent.

Verified: real 2026 Week 1 Tampa Bay ledger now reads `rb_carries`
capacity=23.41 allocated=23.41 unallocated=0.0 and `rb_targets`
capacity=5.35 allocated=5.35 unallocated=0.0 (both were ~90% allocated
before), `core_rb_snaps` unchanged. New test
`test_carries_and_targets_fully_reconcile_when_a_charted_back_is_ruled_out`
pins a minimal 3-candidate/1-OUT fixture against this exact regression.
547 tests pass.

## 2026-09-15 — pace_mult trusted a one-game current-season sample as hard as a full season, and never corrected for overtime — BUG FIX

Reported by the user against the real 2026 Week 2 board, built the day after
Week 1 went final: Detroit's Week 2 pace read was inflated for two separate
reasons stacked on the same number - (1) it was driven entirely by New
Orleans' own tempo in Detroit's Week 1 game (a fast opponent inflates BOTH
sides' measured plays, and Detroit had played exactly one game), and (2)
that Week 1 Lions/Saints game went to overtime, adding bonus plays no part
of the pipeline discounted back out.

**Sample size.** `pace_mult = clip(opp_pace / league_pace, 0.85, 1.15)`
(`weekly_projections.py`) was un-shrunk by games played the moment
`cold_start` went false - which is Week 1's OWN cutoff (`hist.empty`), not a
gradual thing. The 2026-09-14 entry above already documented the mechanism
by which a team's real one-game pace, once that game is final, drives
`pace_mult` "as hard as a full season would" for every one of that team's
upcoming opponents; this is the same root cause, now visible for the entire
board every single week (not just the two-teams-already-played edge case
that entry fixed) because Week 1 fully completing is the normal, expected
state one day into Week 2, not a rare mid-week race condition.

**Fix.** `pace_mult` now shrinks toward neutral (1.0) by
`alpha = games / (games + PACE_PRIOR_GAMES)`, the same n/(n+prior_games)
shrinkage shape `DEFENSE_PRIOR_GAMES` already uses for defensive matchup
quality - same constant value (12.0), so a 1-game opponent keeps ~8% of its
raw pace read and a full ~17-game season still keeps ~59%, same asymptote
`DEFENSE_PRIOR_GAMES` itself settles at. `games` comes from a new
`off_games`/`def_games` column on both pace sources
(`data.loaders.load_team_pace` and `data.weekly_projections.as_of_team_pace`) -
each side's games-played count sitting next to the average it was built
from, so the shrink uses the SAME sample the ratio itself came from rather
than a second, potentially-inconsistent count.

**Overtime.** `load_team_pace`/`load_team_weekly_plays` sum `attempts +
carries + sacks_suffered` per team-game with no notion of how long that game
ran - a regular-season OT game (a single untimed 10-minute period, not
open-ended: sudden death, both teams guaranteed a possession unless the
first drive scores a TD) real-runs more plays than a same-tempo game that
stayed in regulation, purely from the extra 10 minutes. Both loaders now
scale any (team, week) game flagged `overtime=1` in `data.loaders.load_schedule`
by `OVERTIME_PLAY_DISCOUNT = 60/70`, converting it back to a
regulation-equivalent basis before it feeds either the season pace average
or the per-game defense-matchup-ratio denominator. Deliberately NOT applied
to `as_of_team_pace` (the historical/backtest box-score proxy) - that
source predates this fix and is only ever read against a fully-complete
historical season, where OT games are a small, already-fixed share of any
existing backtest measurement; correcting it retroactively would silently
shift past numbers rather than just improving new ones.

Verified: `tests/test_loaders.py::test_load_team_pace_discounts_a_game_that_went_to_overtime`
pins a synthetic OT game reading identical to a non-OT game of the same real
length once discounted;
`test_load_team_pace_reports_games_played_alongside_each_average` and the
`as_of_team_pace` games-column check in `test_weekly_projections.py` pin the
new sample-size columns; `test_pace_multiplier_shrinks_toward_neutral_for_a_thin_current_season_sample`
pins the shrink itself end-to-end through `build_weekly_projections`,
computing the expected multiplier from `PACE_CLIP`/`PACE_PRIOR_GAMES`
directly rather than a hard-coded number. 553 tests pass. Not gated behind a
new `MODEL_FEATURES` flag - like the two 2026-09-14 pace/team-code entries
above, this is a correctness fix to what `pace_mult` (an always-on, ungated
mechanism) reads as input, not a new hypothesis-driven component requiring
its own A/B measurement before shipping.

## 2026-09-15 — blowout-game "protection": a losing-team player exclusion, and a new defense-side discount (see 2026-09-16 below for the final ship decision)

Reported by the user against the real Week 2 slate: Jacksonville blew out
Cleveland, and Cleveland's WR1 logged a snap share in the ~60% range instead
of the ~85% his role otherwise supports - the user asked whether this app
had any "blowout protection" for players (all positions, not just this one
case) and, separately, for defenses (do they get credited/dinged
inconsistently for a blowout game's allowed stats).

**Player-side: the existing rule only fired on the WINNING side - FIXED.**
`annotate_player_history_participation` already excluded an established
player's own abnormal-share game from his rate history when his TEAM won by
`SEVERE_BLOWOUT_MARGIN` (28) or more (`_final_margin.ge(28)`) - built for a
starter getting pulled once a win is decided. It had no mirror for a player
whose team LOST by 28+, which is exactly the Cleveland WR1 case: a lost
cause pulling a veteran, or a rotation shuffle once the outcome is no longer
in doubt, produces the same "not a normal upcoming-role sample" game, just
on the other side of the score. Changed the winning-only `.ge(MARGIN)` check
to `.abs().ge(MARGIN)` and split the two directions into distinct exclusion
reasons (`'severe blowout rest'` for winning, `'severe blowout rest (losing
side)'` for losing) so the Deep Dive's exclusion summary still says which
happened. Same thresholds both directions (`SEVERE_BLOWOUT_MAX_SNAP_SHARE`,
`SEVERE_BLOWOUT_RELATIVE_MAX_SHARE`) - this is a symmetry fix to an
already-shipped, always-on mechanism, not a new hypothesis, so it ships
ungated like the 2026-09-14/09-15 pace entries above. (Position-general
already - it keys on snap share and prior role, never on position - so
"the same for all other positions" the user asked for was already true of
the existing rule; the fix just makes it true for both game directions.)

Note this is deliberately narrower than "does game script generally change
a player's role" - that forward-looking question is already answered by
`_vectorized_game_script_multiplier` (targets/receptions/receiving_yards/
rushing_attempts/rushing_yards, any position, reads each player's OWN
history across margin buckets against the market-implied line for the
target week, ±15% capped). This exclusion is backward-looking only: it
keeps one anomalous game out of a player's baseline rate; it does not
predict who is due for one.

**Defense-side: no equivalent existed - BUILT, gated, backtest pending.**
The opponent-allowed matrix that feeds every offensive player's matchup
multiplier (`build_team_game_quality_adjusted_matchup` /
`_team_game_quality_profile`) had no script awareness at all: a defense's
raw allowed total from a 28+ point blowout (either direction - a soft
prevent shell protecting a big lead, or an opponent running clock / pulling
its own starters once it's decided) fed the observed/expected ratio at full
recency weight, same as any competitive game. New optional component
`v2_defense_blowout_discount` (`DEFENSE_BLOWOUT_MARGIN=28`,
`DEFENSE_BLOWOUT_WEIGHT_DISCOUNT=0.5`, `_defense_script_weight_multiplier`)
halves - does not drop - a defense's own weight for a game it played that
was decided by 28+, on the reasoning that a whole defense doesn't bench
itself the way one player can, so this is noisier evidence, not unusable
evidence. Wired as a per-row `_script_weight` column on the same `game`
frame `_team_game_quality_profile` already recency-weights, so it survives
the function's role-partition recursion for free. Threaded through all three
`build_team_game_quality_adjusted_matchup` call sites in
`build_weekly_projections` (cold-start prior-season matrix, live
current-season matrix, live prior-season blend matrix), each passing its own
matching schedule only when the flag is set - `schedule_df=None` is a no-op,
so an unset flag costs nothing extra.

**Initial verdict (superseded 2026-09-16 below) - BUILT, BACKTESTED, split result, not a clean reject.**
Unlike the player-side change (a symmetry fix to a mechanism already proven
and shipped), this is a genuinely new signal path, so it went through this
repo's own `scripts/eval_weekly_model.py` paired A/B gate before touching the
shipped set (2024+2025, weeks 5-17, `default` vs `default+v2_defense_blowout_discount`,
8,058 paired player-weeks): whole-pool ALL is a wash (dMAE +0.001, rankρ
-0.000) but LOSES 19 of 26 weeks despite the near-zero average - the same
"tiny average, lopsided week record" pattern several other rejected
candidates above show. By position it's a wash everywhere at the full-pool
level (QB +0.002, RB +0.001, WR +0.001, TE -0.000). The startable subsets
split: START-QB (-0.022), START-RB (-0.019, and a real 17-9 week record) and
START-TE (-0.012) each nudge better, but START-WR - the largest and most
decision-relevant startable pool - gets WORSE (+0.027 MAE, 9-17 weeks lost).
Likely cause: `DEFENSE_PRIOR_GAMES`'s existing additive league-average prior
(see its own note above) already absorbs most of a single blowout game's
distortion in the aggregate ratio, so halving that one game's weight mostly
adds noise rather than removing it, and WR - the position most exposed to
what a defense allows through the air - is where that noise costs the most.

This first pass used `eval_weekly_model.py`, which has no bootstrap CI or
significance test - so at this point it was genuinely unclear which of these
moves were real and which were noise at this sample size. See 2026-09-16
below for the confirm run that settled it (and the eventual RB-only ship).

Verified: `tests/test_weekly_projections.py::test_partial_game_screen_uses_a_final_margin_for_a_losing_blowout_too`
mirrors the existing winning-side test with Cleveland/Jacksonville's real
score (7-35); `test_defense_script_weight_multiplier_discounts_a_blowout_either_direction`
pins the per-game weight directly; `test_defense_blowout_discount_tones_down_a_prevent_defense_garbage_time_game`
proves the discount actually moves `build_team_game_quality_adjusted_matchup`'s
output (a synthetic prevent-defense garbage-time game inflates a defense's
allowed ratio less once discounted). 556 tests pass.

## 2026-09-16 — `v2_defense_blowout_discount`: confirming the split result with a proper CI, a progressive-definition attempt at fixing WR, and the final ship decision (RB-only)

Follow-up to 2026-09-15 above. The user asked for a rigorous sweep of
`DEFENSE_BLOWOUT_WEIGHT_DISCOUNT` (how strongly to down-weight, vs. how much
to trust the defense's own blowout-game evidence directly) before finalizing
anything, since the original `eval_weekly_model.py` pass had no significance
test and QB/RB/TE had looked like wins there.

**Sweep tooling.** Neither existing sweep script fit: `sweep_model_constant.py`
assumes its flag is already in `DEFAULT_FEATURES` for both arms;
`backtest_component.py --add` compares an unshipped candidate against
default but only at whatever value the module constant currently holds, not
across a range. Wrote `scripts/sweep_defense_blowout_discount.py`, combining
the first script's constant-monkeypatch-with-cache-clearing pattern with the
second's "add an unshipped candidate" comparison and its bootstrap-CI /
sign-test reporting (imported directly from `backtest_component.py`, not
reimplemented).

**Coarse sweep was inconclusive by itself, and that's the point.** An 8-week
sampled sweep across discount values 0.0/0.25/0.5/0.75/1.0 showed no robust
win anywhere and, at the shipped 0.5, the OPPOSITE sign for QB/RB from the
original full-window pass - on its own this looked like the whole mechanism
should be dropped. But with 9 scopes × 5 values, some CI-excludes-0 results
are expected from multiple comparisons alone even under a true null, and an
8-week sample is a fraction of the original 26-week window - not sufficient
grounds to overrule the original result without checking on equal footing.

**Full-window confirm (2024+2025, weeks 5-17, `backtest_component.py --add`,
the authoritative tool) reproduced the original point estimates almost
exactly, now with bootstrap CIs - and that's what settled it.** Two of the
splits from 2026-09-15 are REAL, not noise:
- **START-RB: -0.019 MAE, CI[-0.042,-0.000] - excludes 0. A real win.**
- **WR (whole pool): +0.001 MAE, CI[+0.000,+0.003] - excludes 0.**
- **START-WR: +0.027 MAE, CI[+0.000,+0.053] - excludes 0. A real loss**, and
  the largest, most decision-relevant startable pool of the four.
- QB, START-QB, RB (whole pool), TE, START-TE: every CI spans 0 - genuinely
  inconclusive, not "small but real." (START-QB's point estimate, -0.022,
  CI[-0.076,+0.022], leans promising but the interval is too wide at this n
  to call it; TE reads as flat, dMAE -0.000, at both full-pool and startable
  cuts - the least promising scope of the four for this mechanism.)

This is itself the clearest demonstration in this whole exercise of why the
smaller coarse sweep was misleading for RB specifically: the same value, the
same definition, a bigger sample, and the sign the original run found holds
up under a real CI. The takeaway isn't "ignore small sweeps" - it's that an
8-week sample sits below this effect's detectable size, so a null result
there does not override a properly-measured signal on the full window.

**Progressive (quarter-checkpoint) blowout definition - built, backtested, REJECTED.**
The user proposed testing whether a richer "was this game actually decided"
test - not just a 28+ final margin, but e.g. up 21 at half, 17 through three
quarters, 24 at the final gun - would fix WR's loss without giving up RB's
win, on the theory that a final-margin-only test misses a game that WAS
effectively over well before the clock did (garbage-time scoring narrows the
final number back under 28) and possibly counts some that weren't (a big
first-half lead that became a real second half). Built as a new,
independent, mutually-exclusive candidate flag
`v2_defense_blowout_discount_progressive` alongside the plain one (this one
wins if both happen to be set - see `_blowout_weeks_for_matchup`):
`PROGRESSIVE_BLOWOUT_CHECKPOINTS = [(2, 21.0), (3, 17.0), (4, 24.0)]`
(quarter-end, absolute-margin) in `data/loaders.py`, and a new
`@st.cache_data`-cached `_progressive_blowout_team_weeks(year)` that pulls
`load_pbp` and, for each checkpoint, takes each game's score at (or just
before) that quarter's end (`qtr <= checkpoint`, smallest
`game_seconds_remaining` per `game_id`) and flags the game if ANY checkpoint's
margin threshold was hit. A single-week smoke test (2025 week 10) looked
promising across most scopes - which, in hindsight, is exactly the kind of
small-sample signal this whole session has been warning against.

The full 26-week confirm (same window, same tool) told a different, cleaner
story: **every single scope's CI spans 0** - ALL, QB, RB, WR, TE, and all
four STARTABLE cuts, week win-loss for ALL landing at an almost perfectly
even 13-13 (vs. the plain definition's lopsided 7-19). The progressive
definition does not reproduce the plain definition's real START-RB win, and
it does not fix the plain definition's real WR loss either - WR lands at a
near-zero, CI-spanning delta, which is "no signal either way," not a
targeted fix. Read together with the plain definition's own result, checking
three OR'd checkpoints is more permissive than one final-margin test - it
likely catches real prevent-defense/garbage-time games AND some that were
never truly decided (a big first-half lead that saw a real second-half
comeback), diluting whatever signal the narrower definition was picking up
on rather than sharpening it. Stays a documented, switchable, OFF candidate
(`v2_defense_blowout_discount_progressive` in `MODEL_FEATURES`, not
`DEFAULT_FEATURES`) - not wrong, just doesn't beat the simpler version at
these specific threshold values. (The 21/17/24 checkpoints were the user's
own starting guess, explicitly not yet swept - a threshold sweep is the
obvious next step if this approach gets revisited.)

**Final ship decision: position-gate the plain definition to RB/QB/TE, WR
excluded, rather than search for a better blowout definition.** With one
real, reproducible win (START-RB) and one real, reproducible loss
(WR/START-WR) both confirmed on the full window, and the "smarter
definition" attempt at saving both washing out both instead, the surgical
fix is gating by position rather than by game-decidedness:
`v2_defense_blowout_discount` is now in `DEFAULT_FEATURES`, but
`_blowout_weeks_for_matchup` (the nested closure inside
`build_weekly_projections` that all three
`build_team_game_quality_adjusted_matchup` call sites route through) only
returns a non-None discount set when `pos in ('RB', 'QB', 'TE')` - WR always
gets `None` (no discount), regardless of the flag. This leaves WR untouched
at its pre-2026-09-15 baseline while keeping the one confirmed win.

**QB and TE pushed live 2026-09-16 at the user's explicit request, on
direction rather than a CI confirmation.** Neither is a confirmed win OR a
confirmed loss at this sample size (every CI at both the full-pool and
startable cut spans 0), but neither showed any confirmed cost either - the
same standard WR failed and RB passed. What tipped it: START-QB (-0.022 MAE)
and START-TE (-0.012 MAE) both point the same favorable direction as RB's
confirmed win, at whole-pool QB/TE reading flat-to-neutral rather than
harmful. Revisit if a future full-window run with more weeks moves either
scope's CI off zero in either direction.

## 2026-09-16 — per-stat WR blowout-discount targeting: null result, WR stays excluded

Follow-up to the RB/QB/TE ship above, testing the user's own hypothesis:
"maybe receptions and receiving yards are different" - could the discount
be applied to only SOME of WR's stat channel (targets, receptions,
receiving_yards, receiving_tds) and recover part of the RB-style win
without WR's confirmed loss?

**Built:** `build_team_game_quality_adjusted_matchup` gained a
`blowout_stats` parameter (a subset of `stats` to actually discount - the
rest build at full weight in the same call, as if `blowout_team_weeks` were
empty for them), plus `DEFENSE_BLOWOUT_DISCOUNT_STATS` /
`DEFENSE_BLOWOUT_DISCOUNT_POSITIONS` module constants a sweep script can
monkeypatch without needing feature-flag plumbing of its own. New
`scripts/sweep_defense_blowout_wr_stats.py` tests each WR stat individually
against the confirmed-loss full-channel baseline.

**Two bugs found and fixed before the result could be trusted** (both
documented in commit messages, `git log` has the full detail):
- The credibility blend behind `v2_offense_prior_blend` (next entry) was
  K-independent due to a pandas Series/DataFrame alignment footgun -
  `.transform('size')` returns a bare Series while `.transform('mean')`
  returns a DataFrame, and multiplying the two silently misaligned rows
  against columns. Every nonzero K gave the identical (wrong) answer.
- The WR-stat sweep script itself had a confound: it REPLACED
  `DEFENSE_BLOWOUT_DISCOUNT_POSITIONS` with `{'WR'}` for every variant
  instead of adding WR to the already-shipped `{'RB','QB','TE'}` - silently
  disabling RB/QB/TE's shipped discount in every comparison, which leaked
  into the WR-scope numbers via pass_capacity_allocator's cross-position
  volume reconciliation (RB's own discount status changes RB's projected
  volume, which changes how much passing-game volume gets reconciled onto
  WR/TE). The 'none' sanity check (discount fires for no stat, should be a
  byte-exact no-op) read a nonsensical -0.04 dMAE before this fix and an
  exact 0.000 after it - the tell that caught it.

**Result (2024+2025, 10 sampled weeks, WR isolated, RB/QB/TE's shipped
discount left untouched):** the user's hypothesis doesn't hold the way it
was framed - receptions and receiving_yards do NOT behave differently from
each other. Discounting EITHER one alone reproduces essentially the same
small loss as discounting the whole channel:
- `receptions` alone: WR +0.001 CI[+0.001,+0.002] (excludes 0), START-WR
  +0.002 CI[+0.000,+0.004] (excludes 0), 0-8 weeks lost outright.
- `receiving_yards` alone: WR +0.001 CI[+0.000,+0.002] (excludes 0),
  START-WR +0.002 CI[+0.000,+0.005] (excludes 0).
- `targets` alone and `receiving_tds` alone: both flat, CI includes 0 -
  the two stats that carry no measurable cost also carry no offsetting
  benefit, so excluding them from the discount and keeping only
  targets/TDs discounted would not recover anything.

Read together: WR's regression isn't hiding in one specific stat that a
narrower discount could dodge - receptions and receiving_yards are both
volume-derived and correlated with the same underlying "how much did this
game's script inflate a WR's counting stats" signal the discount is trying
to correct for on the DEFENSE side, so discounting either one picks up
essentially the same contamination (and the same small cost). There is no
partial-channel configuration that beats full exclusion. **WR stays fully
excluded from `v2_defense_blowout_discount`** - this closes the question
rather than reopening it.

## 2026-09-16 — `v2_offense_prior_blend`: an early-season league-average credibility blend for the OFFENSE side

Built at the user's request, after the blowout-discount work above wrapped
up: "for early weeks, teams (offenses and defenses) don't have an
established volume/production profile... maybe we can introduce a
league-wide average... gradually dropped as team-independent evidence
increases." `DEFENSE_PRIOR_GAMES` already does exactly this for the DEFENSE
side of every matchup ratio in `_team_game_quality_profile` (an additive
neutral-games prior that shrinks a thin CURRENT-SEASON defense sample
toward 1.0). The OFFENSE side of that same ratio - `baseline`, each
offense's own season-to-date mean, used as the "expected" reference every
defense's ratio is compared against - had no equivalent guard: a team with
exactly 1 game has a baseline that trivially EQUALS its own single
observation, so a defense that has only faced that one team gets ZERO real
information from the game (observed/expected == 1.0 by construction,
regardless of how extreme that one game actually was).

**Built:** `OFFENSE_PRIOR_GAMES` (default guess 6.0 - half of
`DEFENSE_PRIOR_GAMES`'s 12.0, per the user's own instinct that a
generalized league signal should carry less weight than the defense side's
prior, which is last year's OWN evidence rather than a league-wide
average) and a credibility blend in `_team_game_quality_profile`:
`baseline = credibility * own_baseline + (1-credibility) * league_average`,
`credibility = games_played/(games_played+OFFENSE_PRIOR_GAMES)` - same
n/(n+K) shape as everywhere else in this file. Gated behind
`v2_offense_prior_blend` in `MODEL_FEATURES`, and further restricted to RB
by `OFFENSE_PRIOR_GAMES_POSITIONS` (see "Shipped" below) since only RB showed
a measured effect.

**The pandas bug above (K-independent output) voided the first sweep run.**
Once fixed - verified with a direct before/after check showing the blend
now scales monotonically with K instead of tying - `scripts/sweep_offense_prior_games.py`
was re-run on the actual target window (weeks 2-4, the real early-season
regime; week 1 is a true cold start that falls back entirely to prior-season
data, a different code path this never touches) across all four years with
posted historical data (2022-2025, 12 week-instances):

- **RB (whole pool): K=6 gives -0.003 MAE, CI[-0.006,-0.000] - excludes 0.**
- **START-RB: K=6 gives -0.020 MAE, CI[-0.041,-0.003] - excludes 0**, 9 of
  12 week-instances won.
- The effect is a real dose-response, not a flat win: K=3 is weaker and not
  significant (RB CI[-0.005,+0.003]), K=6 is where it peaks, and K=9/12/18
  fade back into noise (RB CI spans 0 at every one). The shipped guess of
  6.0 happens to sit right at the peak.
- QB, WR, TE and their startable cuts: every CI spans 0 at every K tested -
  no measurable effect either direction.

**Shipped 2026-09-16, RB only** (`OFFENSE_PRIOR_GAMES_POSITIONS = frozenset({'RB'})`,
`DEFAULT_FEATURES`). RB's result is real by this window's own bootstrap CI,
though the window is small (12 week-instances - there are only so many
distinct "weeks 2-4" per season to sample, unlike the standard wk5-17
confirms elsewhere in this file which draw from 13 weeks x however many
years) and the RB sign-test p-value (0.15) doesn't clear conventional
significance on its own. Pushed live at the user's explicit request on the
strength of the CI result despite the small window - not the wider confirm
this entry originally flagged as the ideal path, but a judgement call the
user made knowingly. QB/WR/TE stay ungated (no measured effect at any K, see
above); revisit `OFFENSE_PRIOR_GAMES_POSITIONS` if a future sweep finds one
for them, and revisit RB's inclusion if a larger window ever moves its CI
back to spanning 0.

## 2026-09-23 — harness v2 (paired pools + RMSE/pairwise_acc), market yardage skew fix, prediction ledger — items 1 and 2 of `docs/model_improvement_plan_2026-09-23.md`

Two of the seven items from that day's model audit, picked first per the
plan's own ordering: item 1 is foundational to trusting any later backtest
result, item 2 is cheap and every week of delay loses live market data for
good.

**Item 1 — `scripts/harness_v2.py`, built and unit-tested; NOT yet used for
a real re-ablation.** Two flaws in every backtest number in this file up to
this point (see the plan's E3/E5 evidence): `backtest_component.py`'s
`_scope_df` picked each variant's STARTABLE pool with its own separate
`nlargest`, so base and variant were scored on different players in every
START scope; and every ship/reject decision used MAE, which is minimized by
the conditional median and is provably gameable by a variant that just
shrinks predictions toward zero (real weekly points are right-skewed, mean
above median by ~+0.95-0.98 pts for startable RB/WR/TE). `harness_v2` fixes
both: `paired_start_pool`/`scope_pool` score both arms on the union of each
arm's own top-N restricted to players both boards actually projected;
`pairwise_acc` (ranking concordance) and RMSE are now primary, MAE is kept
only as a secondary/informational column. `tests/test_harness_v2.py`'s
`test_mae_rewards_shrinkage_but_pairwise_acc_does_not` is the proof this
matters: a synthetic variant that shrinks every prediction by a constant 10%
against right-skewed actuals reliably lowers MAE while being mathematically
incapable of changing any pairwise ranking (a positive rescaling preserves
order) - so a pure MAE artifact moves the old metric and leaves the new one
exactly unchanged. Also added: a `decide()` ship/reject/inconclusive rule
(START-ALL RMSE or pairwise CI must exclude 0 in the right direction, no
START-position scope significantly worse after a one-sided/Holm-corrected
check, |bias| growth capped at 0.3), a `START-ALL` scope (union of the four
position START pools), `td_metrics` (Poisson deviance + Brier, for item 6),
and `stat_metrics` (per-stat RMSE). `scripts/backtest_component.py` now
takes `--harness {v1,v2}` (v2 default); `v1` is kept so old numbers in this
file can still be reproduced exactly. Smoke-tested end to end on
`--flags calibration --years 2024 --weeks 10-12` - real board builds, real
verdict line, no plumbing errors - but the plan's actual deliverable for
this item (re-run every shipped/rejected flag in the ranked-priority list
under `--harness v2` and update the flag-by-flag verdict table here) is an
overnight, sequential job (~20 flags x 3 seasons x 15 weeks) that has not
been run yet. `scripts/sweep_model_constant.py` and
`scripts/eval_weekly_model.py` have not been ported to v2 yet either.

**Item 2a — market yardage skew fix (`data/market_devig.py`).**
`implied_mean_from_line` treated yardage as symmetric Normal, so an evenly
priced line returned unchanged as the "implied mean" - but a sportsbook
line is a MEDIAN, and weekly yardage is right-skewed, so the true mean sits
above it, more so for a low-volume player than a workhorse.
`scripts/fit_yard_skew.py` measured the real ratio on 2019-2025
`stats_player_week_*.csv` (player-seasons, >=8 games, terciled by the
player's own median yardage per (position, stat)):

| position/stat | low-volume tercile | mid | high-volume tercile |
|---|---|---|---|
| QB passing_yards | 1.015 (<=212) | 0.994 (<=246) | 0.986 |
| QB rushing_yards | 1.953 (<=6) | 1.314 (<=16) | 1.063 |
| RB rushing_yards | 1.745 (<=17) | 1.197 (<=45.5) | 1.039 |
| RB receiving_yards | 2.052 (<=7.5) | 1.379 (<=14.5) | 1.123 |
| WR receiving_yards | 1.597 (<=19) | 1.177 (<=42) | 1.047 |
| TE receiving_yards | 1.609 (<=12) | 1.200 (<=26) | 1.074 |

Shipped as `YARD_MEDIAN_TO_MEAN`, applied as a multiplier on top of the
existing vig-lean Normal shift, for a `period == 'game'` line only (a
17-game season sum is already close to symmetric) - including the no-`p_over`
fallback path, which previously left a bare board's yardage line completely
unadjusted. A missing/unrecognized position still returns the line
unchanged (no guessing). 5 tests updated, 8 new tests added across
`tests/test_market_devig.py`, `tests/test_odds_sources.py`,
`tests/test_market_book_lines.py`.

**Re-ran the E1 model-vs-market comparison (live 2026 Week 3 board) after
the fix:**

| stat | n | raw ratio (before) | corrected ratio (after) |
|---|---|---|---|
| receiving_yards | 125 | 1.106 | 0.988 |
| rushing_yards | 68 | 1.098 | 1.037 |
| passing_yards | 28 | 1.032 | 1.028 |

Receiving and rushing yardage moved from the model reading ~10% "high" next
to the books to within 4% - most of what looked like a model bias was this
bug. QB passing stays a separate, unresolved problem: passing_attempts
correlation with the market is still weak (pearson 0.566, C.J. Stroud
41.9 model vs 32.5 market attempts) - that's the game-script gap item 5 is
for, not a skew artifact.

**Item 2b — props archive (`data/odds_weekly.py`).** `save_snapshot` now
also writes a permanent, never-overwritten copy to
`external_data/props_archive/{season}_wk{week:02d}_{fetched_at}.json`
(`.gitignore`'d, same as the live snapshot) alongside the one-file cache it
already wrote - the cache is overwritten every week, so 2026 weeks 1-2's
market lines are already gone for good; this stops that happening again
from this week forward. `(season, week)` is a best-effort read off the real
schedule as of the fetch time (naming only - never raises, never affects
the live pull it rides along with).

**Item 2c — prediction ledger (`data/prediction_ledger.py`,
`scripts/score_ledger.py`).** `record_board` writes one row per player -
every model stat, market de-vigged stats + Market Pts, FantasyPros stats +
points, a feature-set hash, and the git SHA - to
`data/ledger/{year}_wk{week:02d}_{build_ts}.parquet` on every explicit
"Build board" click in Weekly Rankings (throttled to one file per
(year, week, feature hash) per hour, so a click-heavy session doesn't spam
the directory). `scripts/score_ledger.py --year Y` scores every ledger
week that has real actuals against model/market/FP on the same paired pool,
per position and per stat. The model side of a ledger row can always be
rebuilt after the fact (`as_of_week` has no leakage); the market/FP side
cannot, which is the entire reason this exists.

**Backfilled the 2026 ledger for weeks 1-3** (model side only - market/FP
lines for weeks 1-2 are unrecoverable, per 2b above): `data/ledger/2026_wk01_*.parquet`
through `wk03`. `scripts/score_ledger.py --year 2026 --weeks 1-2` scores
model-only pairwise accuracy of 0.43-0.78 by position/scope against real
results - a real baseline to compare against once market/FP data starts
accumulating in the ledger from Week 3 forward.

**Not done in this pass:** porting `sweep_model_constant.py`/
`eval_weekly_model.py` to harness v2 (needed for the three CONSTANT sweeps
in the re-ablation below - `WEEKLY_CALIBRATION_ONE_SIDED`,
`DEFENSE_PRIOR_GAMES`, `MATCHUP_CLIP`); items 3-7 of the plan (historical
injury replay, per-position early-season `STAT_K`, script-neutral QB
volume, an opportunity/red-zone TD model, a model+market blend).

## 2026-09-23/24 — harness v2 re-ablation of every priority shipped/rejected flag

Item 1's real payoff, run overnight per the plan: `backtest_component.py
--harness v2` re-scored the 7 priority `DEFAULT_FEATURES` flags (ablated)
plus the 2 previously-rejected TD flags (`--add`, re-scored under the new
metrics) on **2023-2025, weeks 3-17** (45 week-instances, ~14,000 paired
player-weeks per flag). Full output: `.sweeps/reablation_2026-09-23.log`,
outlier ledger `.sweeps/reablation_2026-09-23_outliers.csv`.

**Bug found and fixed mid-run:** the first `print_flag_report_v2` version
printed a bare `VERDICT (ablate): SHIP-ELIGIBLE`/`REJECT` label without
translating what that means for an ABLATION - `decide()`'s "ship the
variant" always refers to the thing being tested (here, DEFAULT_FEATURES
**minus** the flag), so `SHIP-ELIGIBLE` on an ablation actually means "the
flag looks like it's HURTING, remove it" - the opposite of how the label
reads at a glance. Added a `RECOMMENDATION:` line that spells the actual
action out in plain English for both ablate and add mode; every result
below is stated in the corrected, plain-English direction.

**Results (START-ALL is primary; §1 rule):**

| flag | mode | START-ALL RMSE Δ (CI) | verdict | recommendation |
|---|---|---|---|---|
| `v2_pff_alignment_matchup` | ablate | -0.011 [-0.019,-0.002] | SHIP-ELIGIBLE | **looks like it's hurting - candidate to remove** |
| `v2_pass_capacity_matchup_flex` | ablate | +0.027 [+0.009,+0.043] | REJECT | confirmed helping - keep shipped |
| `v2_defense_blowout_discount` | ablate | +0.001 [-0.000,+0.002] | INCONCLUSIVE | keep shipped, no significant effect at this pooled scope |
| `v2_offense_prior_blend` | ablate | -0.000 [-0.001,+0.001] | INCONCLUSIVE | keep shipped (see note below - shipped RB-only for weeks 2-4 specifically) |
| `v2_vacancy_bump_cap` | ablate | ~0.000 (1 week scored) | INCONCLUSIVE | unmeasurable here - lives in the injury/vacancy path, inert under `apply_injury=False` (see item 3) |
| `v2_receiver_cold_start_vacancy` | ablate | ~0.000 (1 week scored) | INCONCLUSIVE | unmeasurable here - cold-start (Week 1) only, needs the separate Week-1 run |
| `v2_td_prior_credibility` | ablate | ~0.000 (1 week scored) | INCONCLUSIVE | unmeasurable here - cold-start only, needs the separate Week-1 run |
| `v2_td_volume_shrink` | add | ~0.000 (1 week scored) | INCONCLUSIVE | rejection stands; points RMSE isn't the right metric for a TD-only change anyway (item 6's `td_metrics` is) |
| `v2_td_career_regress` | add | ~0.000 (1 week scored) | INCONCLUSIVE | rejection stands; same note |

**The one real finding: `v2_pff_alignment_matchup` may be net negative.**
Removing it improved START-ALL RMSE (7.980 -> 7.969) and pairwise accuracy
(0.630 -> 0.631) with a bootstrap CI that excludes 0 on RMSE, no
START-position scope significantly worse (Holm-adjusted p = 1.0 at all
four), and bias moved slightly toward 0. The effect is small in absolute
terms (~0.14% RMSE) but consistent across 45 week-instances and 3 seasons -
this is exactly the kind of small, real, previously invisible effect
harness v2 was built to catch. **USER DECISION**: whether to remove
`v2_pff_alignment_matchup` from `DEFAULT_FEATURES`. Not reverted yet.

**Five flags came back unmeasurable, not "no effect."** `v2_vacancy_bump_cap`,
`v2_receiver_cold_start_vacancy`, and `v2_td_prior_credibility` are gated to
either cold start (Week 1) or the injury/vacancy path (`apply_injury=False`
in every backtest, per item 3's own rationale) - neither condition ever
fires across weeks 3-17, so an identical-zero delta here means "this run
couldn't see it," not "it doesn't matter." `v2_td_volume_shrink`/
`v2_td_career_regress` likewise showed no points-RMSE signal, consistent
with their original MAE-based rejection but not a stronger confirmation -
item 6's Poisson deviance/Brier metrics are the right tool for a TD-only
mechanism, not aggregate points RMSE, which dilutes a small per-player
effect across an entire position's pool.

**`v2_offense_prior_blend` note.** Shipped RB-only in 2026-09-16 specifically
for weeks 2-4 (the early-season regime it targets); pooling it across weeks
3-17 here dilutes that window 4x over (only weeks 3-4 of the 15 tested
actually exercise the credibility blend's intended effect). Flat here is
expected, not a reversal of the earlier ship decision.

**Not run this pass:** the Week-1-only confirm (2022-2025, with
`v2_historical_ourlads`) the plan calls for to properly score the
cold-start-gated flags above; the three CONSTANT sweeps
(`WEEKLY_CALIBRATION_ONE_SIDED`, `DEFENSE_PRIOR_GAMES`, `MATCHUP_CLIP`),
which need `sweep_model_constant.py` ported to `--harness v2` first; the
calibration re-fit that follows once the flag set is settled.

## 2026-09-24 — item 4 fit-window sweep: three of four early-season K seeds were wrong, one confirmed

`scripts/sweep_stat_k_groups.py`, fit years 2019-2022, weeks 2-6 (the actual
early-season regime item 4 targets - never swept before), all four groups
from the plan's protocol, each holding every other `STAT_K_BY_POS` leaf at
seed. Full output: `.sweeps/stat_k_by_pos_fit_2019-2022_wk2-6.log`.

**RB volume (rushing_attempts/rushing_yards/targets/receptions) - seed was
WRONG, reject the faster-blend direction.** The audit's implied K (~1.2-2.2,
i.e. scale ~0.4-0.7 vs the shared default of 3) predicted a FASTER blend
would help. Measured: scale 0.33 makes START-RB RMSE significantly WORSE
(8.131->8.200, CI[+0.030,+0.109]) and `rushing_yards` stat RMSE worse by
+0.718; scale 0.5 and 0.75 show the same direction at smaller, still-mostly-
significant magnitude. Scale 1.5 (SLOWER, the opposite direction) trends
slightly better (RB RMSE -0.006, `rushing_yards` stat -0.142) but the CI
still includes 0. **Do not ship a faster RB volume blend.** Slower is the
more promising remaining direction if this is revisited (untested past 1.5;
the plan's own swept range stopped there).

**WR/TE yardage - inconclusive, no seed change justified.** Every CI at
every tested scale (0.75, 1.5, 2.0) includes 0 on both RMSE and pairwise
accuracy, `ALL` and every position/START scope. No measurable effect either
direction at this sample - leave `receiving_yards`/`receiving_yards` K at
the shared default.

**WR/TE TDs - seed CONFIRMED, the one real finding.** The audit's largest
single implied gap (WR `receiving_tds` K~15, i.e. scale ~2.5 vs the shared
default of 6) holds up: scale 1.5 gives ALL RMSE 6.752->6.750
(CI[-0.003,-0.000]), START-WR 8.683->8.675 (CI[-0.014,-0.002]), START-ALL
8.238->8.234 (CI[-0.007,-0.001]) - all excluding 0 in the improving
direction. Scale 2.0 is similar or slightly better (START-ALL
CI[-0.012,-0.002]); scale 3.0 keeps the direction but the `ALL` CI
loosens back to touching 0. **Scale 2.0 (K=30 for WR, K=16 for TE - scale
is relative to the SEED of 15/8, not the shared default of 6) is the
best candidate** - real, small (~0.05-0.1% RMSE), but a genuine dose-
response across three tested values, unlike the other three groups.
Confirm run on 2023-2025 queued (see below).

**QB rushing - seed was WRONG, reject.** The audit predicted a SLOWER blend
would help (K~5 vs default 3, i.e. scale ~1.67). Measured the opposite:
scale 1.5 makes QB RMSE significantly worse (8.016->8.023,
CI[+0.001,+0.013]), scale 2.0 worse again and more so (8.016->8.032,
CI[+0.006,+0.028], `rushing_attempts`/`rushing_yards` stat RMSE both up).
**Do not ship a slower QB rushing blend.** The plan's own swept range didn't
test faster (this group's seed pointed the wrong way from the start), so
whether QB rushing should shrink faster than default remains untested.

**Why three of four seeds failed.** E4's seed values came from fitting the
empirically "optimal" blend weight against REALIZED outcomes in the fit
sample itself (2020-2025 games) - a fit that can chase noise, especially at
G=1-3 for a volatile per-game stat like RB/QB rushing volume, without
accounting for what the model's OWN recency-weighting and role_confidence
machinery already does. WR/TE TDs held up because touchdown rate has a much
larger true-shrinkage gap (a rate stat pulled from a handful of scores) that
survives being re-measured out of sample; volume stats did not have that
same margin.

**Queued, not yet run:** the confirm of `STAT_K_BY_POS` scale 2.0 on
WR/TE `receiving_tds` against `DEFAULT_FEATURES`, on 2023-2025 weeks 2-6
(fit-window confirm) and weeks 7-17 (mid-season check, per the plan's
"make sure it doesn't hurt mid-season" instruction) - queued behind item 3's
injury-replay backtest (one heavy job at a time on this box).

## 2026-09-24 — item 3, experiment 1: historical injury replay confirmed real (RECIPIENT + ALL both improve)

`scripts/backtest_injury_replay.py`, `default` vs
`default + v2_historical_injury_replay`, harness v2, 2022-2025 weeks 3-17
(60 week-instances). Full output:
`.sweeps/injury_replay_2022-2025_wk3-17.log`. Per the plan's own
pre-registered check ("should improve RECIPIENT a lot, ALL a little; if it
doesn't, stop and debug before going further") - it did, on both counts:

| scope | n | RMSE Δ (CI) | bias before -> after | pairwiseAcc Δ (CI) |
|---|---|---|---|---|
| RECIPIENT | 12,695 | -0.038 [-0.076,-0.001] | -0.816 -> -0.257 | +0.001 [-0.000,+0.002] |
| ALL | 18,577 | -0.030 [-0.056,-0.005] | -0.732 -> -0.312 | +0.001 [-0.000,+0.002] |
| RB | 4,910 | -0.052 [-0.097,-0.008] | -0.447 -> -0.122 | +0.002 [+0.000,+0.004] |
| START-RB | 2,187 | -0.082 [-0.159,-0.009] | -0.781 -> -0.187 | +0.006 [-0.000,+0.012] |

RMSE improves with a CI that excludes 0 for RECIPIENT, ALL, RB and
START-RB. The bias swing is the real story: teammates of a significant-out
player were underprojected by nearly a full point on average
(RECIPIENT bias -0.816) with the whole layer switched off in every
backtest to date - that's now down to -0.257. 20,203 recipient
player-weeks contributed across 60 of the 60 tested weeks - a significantly-
out player (>=0.5 own recent snap share) is the norm, not the exception,
most weeks.

**One caveat, not a blocker.** START-WR pairwise accuracy got measurably
WORSE (0.612->0.603, CI[-0.015,-0.001], excludes 0 in the wrong direction) -
RMSE there is flat, so this reads as the redistribution occasionally
reshuffling which of two similar receivers ranks higher without fixing the
level error. START-TE trends the same way but doesn't clear significance
(CI[-0.025,+0.001]). Worth watching once the finer ablations below are run,
not a reason to hold this back - QB/WR/TE/START-QB/START-WR/START-TE/
START-ALL RMSE all point the same (improving) direction even where the CI
doesn't yet clear 0 at this sample.

**Ship status: infrastructure only, per the plan's own rule** ("replay
itself is backtest-only and 'ships' as harness infrastructure... the
constants ship on their own results"). `v2_historical_injury_replay` stays
a backtest-only flag - it has no live effect and isn't a candidate for
`DEFAULT_FEATURES` on its own. What this result licenses is running the
plan's remaining item-3 experiments with confidence the base mechanism is
sound: ablating `v2_vacancy`/`v2_receiver_vacancy_pecking_order`/the RB
allocator vacancy path with replay on in both arms, sweeping
`VACANCY_ABSORB`/`VACANCY_MAX_GROWTH`/`RECEIVER_VACANCY_RANK_DECAY`, and
re-testing the in-season returning-player restoration's `alpha` - none of
which have been run yet. `sweep_model_constant.py` also still needs a
`--module` argument before `RECEIVER_VACANCY_RANK_DECAY` (lives in
`data.rb_role_allocator`, not `data.weekly_projections`) can be swept.

## 2026-09-24 — WR/TE receiving_tds confirm: directionally consistent, does NOT clear the ship bar

`sweep_model_constant.py --target STAT_K_BY_POS --mode scale_keys --keys WR:receiving_tds,TE:receiving_tds --values 2.0`,
2023-2025 (the confirm years, held out from the fit). Full output:
`.sweeps/stat_k_wr_te_tds_confirm_2023-2025_wk2-6.log` and `..._wk7-17.log`.

**Fit-window confirm (weeks 2-6, n=4602):** every scope moved the SAME
direction as the fit-years result (ALL -0.002, WR -0.002, TE -0.007,
START-WR -0.007, START-TE -0.010, START-ALL -0.004) - but none clear the
§1 bar this time; every CI straddles 0 (e.g. ALL CI[-0.005,+0.001], TE
CI[-0.021,+0.006]). Smaller confirm sample (3 years vs. 4 fit years) widens
the CI, so this is consistent with a real but smaller/noisier effect - not
a contradiction, but not an independent confirmation either.

**Mid-season check (weeks 7-17, n=10334):** the direction PARTLY REVERSES -
ALL +0.002, WR +0.005, START-WR +0.004, START-ALL +0.002 (all tiny, all CI
straddling 0); only TE stays improved (-0.002). This is the exact check
the plan's protocol calls for ("make sure it doesn't hurt mid-season"), and
it did its job: K matters less by mid-season regardless (more games have
accumulated), so a flat-to-slightly-worse mid-season read on top of a
weakened confirm-window read is not a "ship it" result.

**Verdict: do not ship.** The fit-years finding (2019-2022) was real by its
own bootstrap CI, but does not independently replicate on held-out years at
the same statistical bar - the honest read is that receiving_tds shrinkage
speed is directionally worth a slower blend, but the effect size is smaller
and noisier than the initial fit suggested, likely inflated by the same
kind of small-sample variation across NFL eras that sank the other three
groups' seeds. `v2_stat_k_by_pos` stays out of `DEFAULT_FEATURES`.
**USER DECISION** if this is worth pursuing further: a wider combined
window (all of 2019-2025, weeks 2-6) would settle whether the fit-window
result was itself the noisy read, but that reruns work already done rather
than adding new evidence at a different design point.

## 2026-09-24 — WR/TE receiving_tds: combined 7-season re-check clears the bar, but a real gap in every prior test found and fixed first

Per the user's own read of the two prior results (fit years pointed one way,
confirm years pointed the same way just short of significance, mid-season
flat as expected since K matters less there) - re-ran the same test on all
seven seasons combined (2019-2025, weeks 2-6) in one pool instead of two
smaller separate ones. Full output:
`.sweeps/stat_k_wr_te_tds_combined_2019-2025_wk2-6.log`.

| scope | n=10,704 | RMSE Δ (CI) |
|---|---|---|
| ALL | | -0.002 [-0.004,-0.001] |
| WR | | -0.004 [-0.007,-0.000] |
| START-WR | | -0.010 [-0.017,-0.004] |
| START-ALL | | -0.005 [-0.009,-0.002] |

Every one of those excludes 0 in the improving direction; bias growth
+0.002 (essentially flat); no position significantly worse. **This clears
the §1 ship bar.**

**But finding this cleanly forced a real correction first.** Every sweep in
this item (fit, confirm, and this combined run) compared `STAT_K_BY_POS`'s
SEED values (`v2_stat_k_by_pos` forced on for BOTH arms via
`--add-features`) against that same seed SCALED - never against the actual
live model (`v2_stat_k_by_pos` off, the shared `STAT_K` of 6 for
`receiving_tds` on every position). Reading the "shipped" value the sweep
itself printed - `{'WR': {..., 'receiving_tds': 15}, 'TE': {...,
'receiving_tds': 8}}` - makes this obvious in hindsight: "scale 2.0" is 2x
**15/8** (K=30/16), not 2x the shared default of 6 (which would be 12).
Nothing in the four fit-window/confirm results above is wrong on its own
terms (seed vs. 2x-seed is exactly what was measured, correctly), but none
of them had actually validated shipping the change against what the model
does TODAY.

**Fixed:** `STAT_K_BY_POS` in `data/weekly_projections.py` now holds only
the one confirmed entry - `{'WR': {'receiving_tds': 30}, 'TE':
{'receiving_tds': 16}}` - the three rejected groups' seed values are
deleted rather than left as inert clutter. `tests/test_weekly_projections.py`
updated to match (an RB `pos` argument now correctly falls back to shared
`STAT_K` - there is no RB override left to test against).

**Queued:** the test that actually answers "should this ship" -
`backtest_component.py --add v2_stat_k_by_pos` (true `DEFAULT_FEATURES`
baseline vs. `DEFAULT_FEATURES + v2_stat_k_by_pos` with the corrected
table), 2022-2025, weeks 2-6 and 7-17 - behind the vacancy sub-component
ablation already running (one heavy job at a time).

## 2026-09-24 — item 3, next experiments: vacancy sub-component ablation (one confirmed helping, one confirmed neutral, one genuinely mixed)

Per the plan's item-3 protocol, once the injury-replay mechanism itself was
confirmed real (see the experiment-1 entry above), the next step is to
ablate each of its three sub-components individually — same discipline as
every other flag: does removing THIS ONE PIECE, with the others held fixed,
measurably help or hurt. `v2_historical_injury_replay` was forced on for
both arms of all three (that's the precondition that makes any of this
machinery run at all in a backtest — `scripts/backtest_component.py
--add-features`). 2022-2025, weeks 3-17, harness v2, n≈18,577 (ALL) /
7,856 (START-ALL).

**`v2_vacancy`** (the general "a healthy teammate absorbs a sidelined
player's volume" mechanism) — **VERDICT: INCONCLUSIVE.** Point estimates
lean toward removing it helping RMSE at WR (Δ-0.028, CI[-0.053,-0.003],
excludes 0) and START-WR (Δ-0.063, CI[-0.113,-0.013]), with ALL and
START-ALL flat-to-slightly-better (CI includes 0). But bias got
substantially worse without it — START-ALL bias magnitude nearly
quadrupled (-0.173 → -0.578, growth +0.405) — which trips harness v2's
0.3 bias-growth safety cap regardless of the RMSE signal. Read plainly:
there's a real, interesting WR-specific signal here, but the mechanism's
job is explicitly to fix bias (a vacancy that goes un-reallocated
understates the healthy teammates left standing), so a result that
improves RMSE by making bias much worse is not a green light — it's a sign
the two are trading off in a way this test can't cleanly arbitrate.
**No change** — stays shipped as-is; a position-specific follow-up (WR-only
ablation, or a version that keeps the bias correction but tempers the
absorbed share) could resolve this later but isn't queued now.

**`v2_preseason_rb_allocator`** — **VERDICT: REJECT (i.e. confirmed
helping).** ALL RMSE 6.302→6.313 removed (Δ+0.011, CI[+0.002,+0.021],
excludes 0 — worse without it), START-ALL 7.822→7.840 (Δ+0.018,
CI[+0.000,+0.037]), bias essentially unchanged (growth -0.015, well under
cap). Removing it measurably hurts. **No change** — keep shipped.

**`v2_receiver_vacancy_pecking_order`** (the WR/TE "next man up" reshape —
rank-decay-weighted allocation instead of a flat vacancy split) —
**VERDICT: SHIP-ELIGIBLE (i.e. candidate to remove), but the two primary
metrics disagree.** RMSE says keep it: ALL 6.302→6.311 removed (Δ+0.009,
CI[-0.000,+0.019] — removing it trends worse, i.e. it's trending helpful),
START-ALL 7.824→7.839 (Δ+0.014, CI[-0.003,+0.033], includes 0). Pairwise
accuracy says cut it: START-ALL 0.637→0.638 removed (Δ+0.002,
CI[+0.000,+0.003], barely excludes 0 — removing it trends better). Bias
barely moves either way (growth -0.023). This is a genuine split-decision
result, not a clear win or loss in either direction, and both CIs sit right
at the zero boundary — reading it as a confident verdict either way would
be overclaiming. **No change to `DEFAULT_FEATURES` from this ablation
alone.** Instead of ripping out a shipped mechanism on a boundary result,
queued the more targeted follow-up the plan already called for: a
dose-response sweep of the pecking order's own shipped constant,
`RECEIVER_VACANCY_RANK_DECAY` (0.62, in `data.rb_role_allocator` — governs
how sharply the reshape favors the top backup over the rest of the bench).
`scripts/sweep_model_constant.py` gained a `--module` flag for this (the
constant lives entirely in `rb_role_allocator`, never imported into
`weekly_projections`'s own namespace, so the existing sweep tool would have
silently patched nothing); values 0.40/0.50/0.75/0.85 vs. shipped 0.62,
2022-2025 weeks 3-17, queued behind the `v2_stat_k_by_pos` real validation
(one heavy job at a time).

## 2026-09-24 — three live-model bug reports: a rookie's own role capped by a same-team share rank, target volume double-counted between capacity conservation and vacancy, and an ultra-low-probability Questionable playing at full strength

Three issues reported from a real live board (2026 week 3/4). Fixed the
first and third directly (real, low-risk bugs); built the second as a
backtestable flag rather than shipping it outright, since the fix is a
genuine tradeoff against the reason the current order was chosen, not a
straightforward correction.

**Antonio Williams (WAS WR) projected under 10% expected snap share despite
a real, growing 37%/49% role across his first two career games.** NOT a
depth-chart pulldown (his `ourlads_role_available_rank` was `None` - no
chart entry to pull from at all). The real chain: Treylon Burks (an
established WAS WR) had an apparent in-game injury exit in week 2 (30%
snaps against an ~83-91% established reference), which correctly excludes
BURKS' own week-2 line from his rate stats - but the same "partial
replacement after teammate exit" screen also excluded Williams' week-2
game from HIS OWN role evidence, leaving only his week-1 number (37%) as
his sole eligible sample. That 37% then hit `WR_DEPTH_RANK_SMALL_ROLE`
(`data/weekly_projections.py`): ranked 5th on WAS's own share list, capped
to exactly 5% regardless of the fact that number came from two real played
games, not a stale guess. The cutoff's own documented purpose (killing a
should-be-negligible WR6+/TE4+ tail's stale, thin-evidence noise, added
2026-08-25) never applied to Williams - he'd actually played.

**Fixed:** the WR/TE depth-rank share cap (`data/weekly_projections.py`,
the `pos in ('WR', 'TE')` block) now fades out as the player's own ELIGIBLE
current-season game count grows, via new `RECEIVER_DEPTH_RANK_CUTOFF_
EVIDENCE_GAMES = 2` - 0 eligible games gets the full cap (preseason/cold-
start behavior is completely unchanged, since nobody has eligible games
yet), 1 gets it half-relaxed, 2+ exempts the player from the cap entirely.
Verified on the real case: Antonio Williams' Expected Snap Share moved
0.05 -> 0.183 (his `Games This Season` is currently 1; it will reach the
full exemption once a second clean game is eligible). `tests/test_
weekly_projections.py` and the full suite (626 tests) still pass.

**Target volume double-counted between pass-capacity conservation and
vacancy redistribution when a player is ruled OUT.** Real case: Rico
Dowdle (PIT RB) marked OUT zeroed his own row via the ordinary per-player
injury discount BEFORE `apply_pass_capacity_conservation` runs. That
function reads PIT's RB room as now under its own pass-attempt-derived
budget (since Dowdle's own claim vanished) and scales Jaylen Warren UP to
refill it (+2 targets) - then vacancy redistribution runs SEPARATELY right
after and ALSO reassigns Dowdle's specific vacated targets to Warren
(+2.2) - the same missing volume credited twice under two different
mechanism names. The current capacity-then-vacancy order has its own real
justification (a comment in `build_weekly_projections` explains it:
vacancy should redistribute a departing player's share of an ALREADY-
REALISTIC team total, not add on top of one that still needs fitting) -
reversing it protects against the double-count found here but reopens the
door to the problem the current order exists to prevent (vacancy
redistributing off a team total that hasn't been fitted to reality yet for
some OTHER reason). Neither order is a free lunch.

**Built, not shipped:** a new `v2_vacancy_before_capacity` flag (not in
`DEFAULT_FEATURES`) reorders the two passes - `build_weekly_projections`
now has `_run_pass_capacity()`/`_run_vacancy()` as swappable steps with a
mid-pipeline snapshot for the popup's per-mechanism delta attribution
(`pass_capacity_delta`/`vacancy_delta`), which now correctly follows
whichever mechanism actually ran first instead of assuming the shipped
order. Full suite (626 tests) passes with the flag off (the default path
is unchanged code-for-code in effect, just restructured into named
functions). **Queued as the next thing to backtest** once compute frees up
(`scripts/backtest_component.py --add v2_vacancy_before_capacity`) -
this is a real tradeoff, not an obvious win, and should ship or not on
real numbers the same as everything else in this doc.

**A "Questionable" listing with a reported plays-probability under 10% was
projected at full strength.** The standing rule (2026-08-29, user's
explicit request) is that a FantasyPros-reported probability is DISPLAY
ONLY - only the Out/Doubtful designation itself changes the projection,
specifically because a probability-scaled haircut was worse than trusting
the binary designation. That rule is still right for an ordinary
Questionable (a genuine game-time call), but a "Questionable (7%)" is
functionally an Out in practice (often a team's procedural reason for not
listing him Out outright), and was still getting a full, undiscounted
projection.

**Fixed:** `data/availability_overrides.py`'s `resolve_target_week_
availability` now treats a FantasyPros-sourced Questionable with a
reported probability below `LOW_QUESTIONABLE_PLAYS_PROBABILITY = 0.10` as
an Out for the projection (`plays_probability = 0.0`) - the displayed
status and percentage ("Questionable (7%)") are untouched, only the model
input changes. Every Questionable at or above 10% keeps the existing
display-only rule exactly as before. New tests in `tests/test_
availability_overrides.py` cover both sides of the threshold.

## 2026-09-25 — `v2_stat_k_by_pos` SHIPPED: the real, corrected validation clears the bar early-season, comes back null (not negative) mid/late-season

The test queued at the end of the previous entry (the corrected
seed-vs-shared-default comparison, `backtest_component.py --add
v2_stat_k_by_pos`, true `DEFAULT_FEATURES` baseline vs. `DEFAULT_FEATURES +
v2_stat_k_by_pos`, 2022-2025, harness v2) has finished, and it's a clean
answer:

**Weeks 2-6 (the early-season window this is meant for) — SHIP-ELIGIBLE.**
n=6126 (ALL) / 2557 (START-ALL). ALL RMSE 6.498→6.486 (Δ-0.012,
CI[-0.019,-0.005]), WR -0.024 CI[-0.038,-0.010], TE -0.008 CI[-0.024,+0.008]
(directionally consistent, not itself CI-significant), START-WR -0.049
CI[-0.076,-0.021], START-ALL -0.021 CI[-0.034,-0.008]. Bias growth +0.005 -
essentially nothing, nowhere near the 0.3 cap. This is a real, board-level
win, not just a stat-level one: pairwise accuracy also improves at every
scope it moves (ALL +0.001, WR +0.001, TE +0.002, START-WR +0.005).

**Weeks 7-17 — INCONCLUSIVE, exactly as predicted.** n=13674 (ALL) / 5352
(START-ALL). ALL RMSE flat (Δ+0.001, CI[-0.004,+0.006] spans 0), no scope
moved in either direction with any real signal. This is precisely what the
user called before seeing this result: "not in week 7 to 17, where the
effect would be much smaller." A null result here isn't a wash against the
early-season win - it means the mechanism correctly stops mattering once
there's enough current-season data that the blend weight barely depends on
`STAT_K` at all regardless of its value, which is exactly the behavior the
formula (`w_current = games/(games+k_eff)`) predicts on its own terms.

**Shipped:** `'v2_stat_k_by_pos'` added to `DEFAULT_FEATURES`
unconditionally (not week-gated) - a genuine early-season win with a
measured NULL result later doesn't need a gate, since the mechanism's own
math already fades its influence on the same schedule the mid-season
result confirms. `MODEL_FEATURES`' own comment on this flag updated to
point here instead of the old "not yet backtested" note. Full suite (633
tests) passes with the flag now live by default.

This closes out item 4 of `docs/model_improvement_plan_2026-09-23.md`: of
the four original seed hypotheses (RB volume faster blend, QB rushing
slower blend, WR/TE yardage either direction, WR/TE receiving_tds slower
blend), three were tested and rejected on real data, and the fourth is now
shipped on a real, corrected, two-window validation - after finding and
fixing a genuine methodological bug in every earlier version of this test
(see the two entries above this one).

## 2026-09-25 — `RECEIVER_VACANCY_RANK_DECAY` dose-response sweep: the shipped 0.62 is measurably under-decayed, a clean monotonic trend not yet peaked

The follow-up queued after the vacancy sub-component ablation (that
ablation found `v2_receiver_vacancy_pecking_order` genuinely mixed - RMSE
said keep, pairwise accuracy said cut, both at the significance boundary).
Rather than a binary keep/cut call on the whole mechanism, this sweeps its
own shipped constant - how sharply the WR/TE "next man up" reshape favors
the top backup over the rest of the bench - across 0.40/0.50/0.75/0.85
against the shipped 0.62, 2022-2025 weeks 3-17, `v2_historical_injury_
replay` forced on (same precondition as the ablation), n=18,577 (ALL).

**A clean, monotonic dose-response, not noise:**

| value | ALL RMSE Δ | CI | START-ALL RMSE Δ | CI | START-ALL bias growth |
|---|---|---|---|---|---|
| 0.40 | +0.007 | [+0.003,+0.012] | +0.015 | [+0.006,+0.024] | -0.074 |
| 0.50 | +0.004 | [+0.002,+0.007] | +0.008 | [+0.003,+0.013] | -0.044 |
| 0.62 (shipped) | — | — | — | — | — |
| 0.75 | -0.004 | [-0.006,-0.001] | -0.007 | [-0.012,-0.002] | +0.051 |
| 0.85 | -0.005 | [-0.010,-0.001] | -0.010 | [-0.019,-0.002] | +0.090 |

Every one of these four CIs excludes 0. Below the shipped value, RMSE gets
measurably WORSE the further down you go (0.40 worse than 0.50). Above it,
RMSE gets measurably BETTER the further up you go, and the improvement is
still GROWING at 0.85 (the largest value tested), not flattening out - the
sweep hasn't found where this actually peaks yet. WR and START-WR move the
same direction as ALL/START-ALL at every value; QB/RB are exactly flat
throughout (expected - this constant only touches the WR/TE pecking-order
branch). The real cost, also monotonic: bias magnitude grows as decay
increases (+0.051 at 0.75, +0.090 at 0.85) - still nowhere near the 0.3
cap, but a genuine, worsening tradeoff, not free.

**Read on the earlier mixed ablation result:** this explains it. The
ablation's conflicting RMSE-says-keep/pairwise-says-cut signal wasn't the
mechanism being genuinely uncertain - it was the shipped TUNING (0.62)
sitting in a worse spot than either a full removal (implicitly a decay of
1.0 - completely flat, no rank preference at all) or the better-tuned
values found here. 0.85 already beats the ablation's implicit "remove it
entirely" comparison on every metric that showed significance there.

**Not shipped yet.** No value has been confirmed as a peak - the sweep
needs to extend further right (0.90/0.95/1.0) to find where RMSE stops
improving or bias growth becomes the binding constraint, and per this
file's own standing discipline (see the STAT_K_BY_POS entries above), a
value found on one combined sweep should get a genuine held-out confirm
before shipping, not just the fit window it was found on. **Queued**:
`scripts/sweep_model_constant.py --module rb_role_allocator --target
RECEIVER_VACANCY_RANK_DECAY --values 0.80,0.90,0.95,1.0`, same window,
behind the `v2_vacancy_before_capacity` backtest.

## 2026-09-25 — `v2_vacancy_before_capacity` backtested: the double-count is real, but this fix trades it for a worse bias problem

The backtest queued after building the flag (`--add v2_vacancy_before_
capacity`, `v2_historical_injury_replay` forced on, 2022-2025 weeks 3-17,
harness v2, n=18,577) is in, and it's a genuinely mixed result that the
harness correctly refuses to call a win.

**Real, CI-confirmed improvements at the scopes most exposed to the
double-count:** WR RMSE 6.311→6.285 (Δ-0.026, CI[-0.047,-0.006]), START-WR
RMSE 8.113→8.069 (Δ-0.045, CI[-0.084,-0.005]), plus pairwise accuracy gains
at START-ALL (+0.003, CI[+0.002,+0.005]), START-WR (+0.006,
CI[+0.003,+0.010]) and START-TE (+0.010, CI[+0.003,+0.018]). ALL/START-ALL
RMSE also point the right direction (-0.008 / -0.015) but their own CIs
still span 0.

**But bias blew well past the safety cap:** START-ALL bias -0.337 →
-0.696, a growth of +0.359 against the 0.3 cap - the whole board got
substantially MORE under-projecting with this flag on (ALL -0.321 → -0.521,
WR -0.238 → -0.531, TE -0.415 → -0.627, every position moved the same
direction). **VERDICT: INCONCLUSIVE** on the bias-growth rule alone,
regardless of the real RMSE wins above.

**Why:** `data/pass_capacity_allocator.py`'s own docstring already says the
fit is SYMMETRIC - a team's pass-catcher group whose claim falls UNDER
budget gets scaled UP, not just OVER-budget groups scaled down. That
symmetric top-up runs on every board (not just an injury week) and is
apparently doing real, load-bearing work correcting this model's
well-documented general under-projection tendency (see this file's own
"TOP 25 LARGEST MISSES" tables, above and in every backtest log - boom
weeks are systematically under-called leaguewide). Capacity conservation
running LAST (the shipped order) lets it apply that correction to the
FINAL board. Running vacancy first removes that: capacity conservation now
corrects an already-vacancy-adjusted board instead of the model's raw
output, and whatever it was compensating for elsewhere goes uncorrected.

**Conclusion: the double-count this flag targets is real and was
confirmed on a live case (Rico Dowdle/Jaylen Warren, PIT, see the entry
above) - but this specific fix (a wholesale pass reorder) trades a
localized double-count for a much larger, board-wide bias regression. Not
shipped.** The flag stays in the codebase as a documented, tested, and
explicitly rejected option (not deleted - the underlying bug and the
reasoning for why THIS fix doesn't work are both worth keeping visible). A
better fix, if one is worth pursuing later, would need to preserve capacity
conservation's general budget-correction role while still avoiding
double-crediting the SPECIFIC player vacancy already reassigned - e.g.
excluding an OUT player's own pre-injury claim from capacity conservation's
"current claim" computation for his team, rather than reordering the two
passes wholesale.

## 2026-09-25 — `RECEIVER_VACANCY_RANK_DECAY` extended sweep: the RMSE gain plateaus around 0.85-0.90, bias keeps climbing past it

The extension queued after the first sweep (0.40/0.50/0.75/0.85 vs. shipped
0.62), now adding 0.80/0.90/0.95/1.0 on the same window (2022-2025 weeks
3-17, `v2_historical_injury_replay` forced on, n=18,577 ALL). This finds
where the curve actually goes, and it stops improving well before the
tested range runs out:

| value | ALL RMSE Δ | CI | START-ALL RMSE Δ | CI | START-ALL bias growth |
|---|---|---|---|---|---|
| 0.75 | -0.004 | [-0.006,-0.001] | -0.007 | [-0.012,-0.002] | +0.051 |
| 0.80 | -0.004 | [-0.008,-0.001] | -0.008 | [-0.016,-0.002] | +0.070 |
| 0.85 | -0.005 | [-0.010,-0.001] | -0.010 | [-0.019,-0.002] | +0.090 |
| 0.90 | -0.006 | [-0.011,-0.001] | -0.012 | [-0.022,-0.002] | +0.106 |
| 0.95 | -0.006 | [-0.012,+0.000] | -0.013 | [-0.024,-0.001] | +0.123 |
| 1.00 | -0.006 | [-0.013,+0.001] | -0.013 | [-0.026,-0.000] | +0.138 |

**The RMSE gain is flat from 0.85 through 1.0** - ALL moves from -0.005 to
only -0.006 across that whole range, and by 0.95-1.0 the ALL-scope CI
starts touching (0.95) or including (1.0) zero, i.e. no longer
distinguishable from the shipped 0.62 at this sample size on that scope.
START-ALL stays significant through 1.0, but its own improvement is also
basically flat past 0.90 (-0.012 to -0.013). **Bias growth keeps climbing
the whole way, with no plateau of its own** - +0.070 at 0.80 up to +0.138
at 1.00, a steady, undiminished cost for a return that stopped growing
around 0.85-0.90. Nothing here breaches the 0.3 bias-growth cap even at
1.0, but the trade past ~0.90 is strictly worse: more bias cost for
statistically the same RMSE.

**Read: the practical optimum in this combined sample sits around
0.85-0.90**, not at the naive "keep pushing until it stops helping"
endpoint of 1.0. 0.85 is the more conservative pick of the two (bias growth
+0.090 vs. +0.106 at 0.90) for a nearly identical RMSE gain.

**Still not shipped.** This is one combined multi-season sweep, not a
fit/confirm pair - per this file's own standing discipline (see the
STAT_K_BY_POS entries), a specific tuned value should clear a genuine
held-out confirm, not just the window it was found on, before going into
DEFAULT_FEATURES. Queued: a fit/confirm split for the 0.85 candidate (fit
2022-2023, confirm 2024-2025), behind the currently-running
`v2_pass_capacity_injury_neutral_claim` backtest.

## 2026-09-25 — `v2_pass_capacity_injury_neutral_claim` backtested: the narrower fix hits the SAME wall as the reorder

The backtest for the narrower fix (`--add v2_pass_capacity_injury_neutral_
claim`, `v2_historical_injury_replay` forced on, 2022-2025 weeks 3-17,
harness v2, n=18,577) is in, and it is a striking near-repeat of the
`v2_vacancy_before_capacity` result two entries above - which is itself the
useful finding here.

**Same shape of real, CI-confirmed local wins:** WR RMSE 6.311→6.284
(Δ-0.027, CI[-0.048,-0.005]), START-WR RMSE 8.148→8.103 (Δ-0.045,
CI[-0.087,-0.003]), pairwise accuracy gains at START-ALL (+0.003), START-WR
(+0.006) and START-TE (+0.010, CI[+0.002,+0.018]).

**Same size bias blowout:** START-ALL bias -0.342 → -0.695, growth +0.354 -
statistically indistinguishable from the reorder flag's own +0.359. VERDICT:
INCONCLUSIVE on the bias-growth rule, same as before.

**Why this result matters more than a second rejection would suggest:**
these two fixes work through COMPLETELY DIFFERENT mechanisms.
`v2_vacancy_before_capacity` reorders which pass runs last. `v2_pass_
capacity_injury_neutral_claim` changes nothing about ordering - it only
changes what capacity conservation measures as a team's "current claim,"
still running in the exact same shipped position. If the reorder's bias
growth were really caused by "capacity conservation's symmetric top-up no
longer running last" (the theory in that entry), this fix - which leaves
capacity conservation running last, unchanged - should NOT have reproduced
nearly the identical bias number. It did. That rules the ordering theory
out as the real explanation and points somewhere more fundamental: **the
double-count's extra volume was apparently doing real, accidental work
offsetting this model's separate, well-documented general under-projection
tendency** (every backtest log's own "TOP 25 LARGEST MISSES" table in this
file is almost entirely UNDERPROJECTED booms), and that offsetting effect
is concentrated specifically in vacancy-affected team situations - exactly
where an opportunity for a boom game (someone stepping into a larger role)
is most likely. Fix the double-count by any mechanism, and that accidental
correction goes with it, surfacing the model's pre-existing under-
projection bias more starkly in precisely the cases this correction had
been masking.

**Not shipped**, same as `v2_vacancy_before_capacity` - kept in the
codebase as a second, independently-tested, explicitly-rejected attempt at
the same real bug. **The double-count itself remains real and confirmed**
(Dowdle/Warren, live board and both backtests agree on the direction and
rough magnitude), but two independent fix mechanisms both trading it for
the same size bias regression is strong evidence that patching THIS
interaction isn't the actual fix. A real fix likely has to address the
under-projection bias directly - a dedicated boom/upside correction, or a
WEEKLY_CALIBRATION refit specifically scoped to vacancy-affected player-
weeks - rather than anything touching how capacity conservation and
vacancy talk to each other.

## 2026-09-25 — `RECEIVER_VACANCY_RANK_DECAY` 0.85 fit/confirm: wins the fit window, does NOT confirm held-out - 0.62 stays

The fit/confirm split queued above, same setup (`v2_historical_injury_
replay` forced on, weeks 3-17, harness v2), 0.85 vs. shipped 0.62:

| window | START-ALL RMSE Δ | CI | START-WR RMSE Δ | CI | weeks better | START-ALL bias growth |
|---|---|---|---|---|---|---|
| FIT 2022-2023 | -0.023 | [-0.036,-0.012] | -0.047 | [-0.076,-0.021] | 20-10 | +0.089 |
| CONFIRM 2024-2025 | +0.002 | [-0.008,+0.012] | -0.002 | [-0.025,+0.020] | 12-18 | +0.090 |

The fit window is a clean, CI-confirmed win (WR, TE and every START scope
improve). The held-out window is null at every scope - START-ALL RMSE a hair
WORSE, losing 18 of 30 weeks, pairwise accuracy flat - while the bias cost
arrives in full (+0.090, identical to the fit window). A gain that lives
only in the seasons it was found on, paired with a cost that shows up
everywhere, is the overfit signature this file's fit/confirm discipline
exists to catch. The combined 2022-2025 sweep's modest -0.010 at 0.85 was
the 2022-2023 win averaged with a 2024-2025 nothing.

**Not shipped. `RECEIVER_VACANCY_RANK_DECAY` stays at 0.62.** Logs:
`.sweeps/rank_decay_085_fit_2022-2023_wk3-17.log`,
`.sweeps/rank_decay_085_confirm_2024-2025_wk3-17.log`.

## 2026-09-25 — double-count FIXED: `v2_pass_capacity_injury_neutral_claim` shipped, the bias veto was two errors cancelling

The user's direction after the two rejections above: the double-count "is a
pretty obvious error in our model and it needs to be removed", accepting
some under-projection of players stepping into a bigger role. Before
choosing a fix, `scripts/diag_vacancy_double_count.py` measured where the
volume actually belongs - the harness's aggregate bias cannot. Same window
and arms as the harness run (2022-2025 wk3-17, replay on; base = shipped,
fix = + the flag), log `.sweeps/diag_vacancy_double_count_2022-2025_wk3-17.log`.

**Team-room target totals, projected minus actual, per team-week:**

| room | season | nobody out | OUT room, shipped | OUT room, fix |
|---|---|---|---|---|
| WR/TE | 2022 | -0.40 | **+5.18** | +1.59 |
| WR/TE | 2023 | -0.57 | **+2.66** | -0.55 |
| WR/TE | 2024 | -0.37 | **+3.05** | -0.52 |
| WR/TE | 2025 | +0.15 | **+4.19** | +0.75 |
| RB | 2022-2025 | -0.12 to +0.12 | **+0.81 to +1.82** | -0.91 to -0.02 |

(Actual = targets to the board's own players; a player who didn't play
counts 0.) Every season, the shipped board threw 2.7-5.2 phantom targets
into each WR/TE room with an OUT player - volume no team ever threw. The
fix puts those rooms back within ~1 target of reality, the same accuracy
as rooms with nobody out. The capacity budget itself is close to right
(clean rooms 1-4% under actual).

**Player level (whole pool, players who played):**

| group | shipped bias | fix bias | shipped RMSE | fix RMSE |
|---|---|---|---|---|
| OUT room, top vacancy recipient, WR/TE (n=667) | +1.06 | -0.15 | 7.665 | 7.515 |
| OUT room, top vacancy recipient, RB (n=191) | +0.85 | -0.89 | 8.519 | 8.412 |
| OUT room, other teammate, WR/TE (n=3566) | +0.19 | -0.46 | 5.641 | 5.631 |
| clean room, WR/TE (n=7564) | -0.65 | -0.65 | 5.947 | 5.947 |

RMSE improves in every OUT-room group. The Warren-type recipient was
genuinely over-projected at scale, which confirms the user's read of the
live case.

**Why the harness said "bias growth":** clean rooms were already
under-projected, and the OUT rooms' surplus was cancelling that out in the
START-ALL average. Removing the surplus leaves OUT rooms at about the same
bias as clean rooms (startable WR/TE: clean -1.20, OUT-room other
teammates -1.01 with the fix, top recipient +0.02). The |bias| gets bigger
because two errors stop offsetting each other, not because the fix adds a
new one. The underlying under-projection is real and separate. In clean
rooms the room TOTAL is nearly right, but it's split too flat: ranks 1-3
are -1.2 targets combined, ranks 6-8 +0.7. That's the uniform capacity
factor spreading a correct total evenly over a tail that over-claims (the
top-protecting alternatives were reverted at the user's request
2026-08-30, see `_fit_group`). It's left as a known, separate issue.

**Shipped** into DEFAULT_FEATURES, overriding the harness's bias-growth
rule at the user's direction, on this decomposition. Refinement for live
use: the neutral claim applies to SIDELINED rows only (Availability <=
0.01, the line vacancy uses to pick a source). A live Questionable player
at, say, 0.6 is never redistributed by vacancy, so capacity still tops up
his room for the missing 0.4. The replay feed is binary 0/1, so the
backtest numbers above apply unchanged. No calibration refit:
CALIBRATION_INPUT_FEATURES boards have no injury replay, nobody is
sidelined, and the flag is a strict no-op there. Live 2026 wk3: Jaylen
Warren 7.92 → 5.59 targets, 23.25 → 19.80 pts.

**Found while verifying live: every Out player projected the calibration
INTERCEPT, not 0.** The calibration line is `intercept + slope*raw`, and a
sidelined player's raw is 0, so every Out QB showed 4.15, WR 1.29 (cold
line) and RB 1.03 - including the <10% Questionables resolved to Out by
the 2026-09-24 rule (Zay Flowers Q 4% at 1.29). Fixed by
`_uncalibrate_sidelined`, applied at both calibration sites: a sidelined
row shows its raw total. Live wk3: all 25 sidelined rows now 0.0.
Backtests are unaffected, since a sidelined player has no game and never
enters a scored pool.

## Known limitations

- **Week 1 is a cold start, not a blank** — it falls back entirely to
  prior-season rates and a prior-season defensive matchup matrix (see
  `build_weekly_projections`'s COLD START section). It is a real projection
  and a deliberately weak one: a whole offseason has happened since the
  numbers behind it. FantasyPros' own weekly projection
  (`data.draft_sources.fetch_fantasypros_weekly_projections`, wired into the
  Weekly Rankings tab) has season-opener-specific analyst input this app
  does not and remains the better source for the opener where it's available.
- **Residual calibration error at QB and TE.** The calibration line is
  fitted on 2021-2023 and transfers imperfectly: on 2024-2025 it takes the
  startable-QB bias from +0.80 to **-0.81** and startable TE from -0.05 to
  **-0.87** — i.e. it now under-projects the top of those two positions by
  about as much as it used to over-project them. RB (-0.09) and WR (-0.38)
  land close to centred. Not tuned away, because tuning it against
  2024-2025 is exactly the thing the out-of-sample fit exists to avoid;
  re-fitting on a wider window is the honest fix when more seasons are
  available.
- **Startable rank correlation is barely moved by any of this.** Whole-pool
  rank correlation is up meaningfully (0.654 -> 0.689), but inside the
  startable tier it is roughly flat and slightly down at QB (-0.021), WR
  (-0.011) and TE (-0.053). Everything shipped in this pass fixes LEVEL
  errors — who is a starter at all, how big the top of a position should
  read. None of it is new information about which of two comparable
  starters will out-score the other, which remains the hardest and least
  solved part of the problem.
- **The historical/backtest pace proxy (`as_of_team_pace`) doesn't correct
  for overtime the way the live source (`load_team_pace`) does as of
  2026-09-15** — see that entry above for why this is deliberate rather
  than an oversight (retroactively correcting a source only ever read
  against an already-complete, already-measured-against season would shift
  past backtest numbers, not just improve new ones). A minor, accepted
  leak: OT games are a small, historically-fixed share of any backtest
  population already baked into every existing measurement against it.
- **Injury status has no historical week granularity** — see above. Live
  use is correct; backtesting needs `apply_injury=False`.
- **Vegas lines aren't posted for every future week** — `data/odds_market.py`
  only carries lines as far out as books have posted them. A missing line
  for the target week just means the game-script read sits out for that
  player (multiplier 1.0), same degrade-gracefully convention as every
  other best-effort signal in this app.

## 2026-09-28 — three live bug reports: NE backfield share > 100%, CJ Stroud's pass-volume outlier, a blind spot in the backtest harness itself

Three issues reported off the live 2026 week-3 board: (1) TreVeyon Henderson
(out wk1, returned wk2) + Rhamondre Stevenson (workhorse wk1, more even
wk2) projected a combined 1.45 "Expected Snap Share" for a two-man
backfield; (2) CJ Stroud projected 41.61 pass attempts off a wk2 55-attempt
game in a 6-20 blowout loss to CIN, and HOU's whole team read ~68 plays;
(3) in chasing (2), the harness itself turned out to be blind to the whole
mechanism responsible.

### (1) RB share > 100%: `v2_rb_in_season_share_conservation`

Root cause: `allocate_preseason_rb_roles`'s own team-capacity conservation
(`RB_TEAM_SNAP_SHARE_MAX` = 1.05) is "deliberately not reapplied after
games have been observed" (see the comment at `build_weekly_projections`'s
non-cold-start RB branch). Past week 1, each RB's share instead comes from
`season_snap_share`'s "mean share across games HE appeared in", independently
per player - fine for a stable backfield (same game-set for both backs),
broken the moment an absence splits that game-set apart:
`annotate_player_history_participation` correctly excludes Stevenson's
wk1 replacement game from HIS OWN rate evidence, while Henderson's
evidence is only his post-return game - two non-overlapping denominators
that no longer have to sum to 1. Confirmed live: Henderson 0.60 +
Stevenson 0.85 + Kiner 0.09 = 1.54.

Fix: rescale a team's core-RB shares proportionally back to
`RB_TEAM_SNAP_SHARE_MAX` when their sum exceeds it - preserves the room's
relative split, only corrects the total. Confirmed live: 1.54 -> 1.05 (+
Larison's 0.04, correctly untouched, below the 5% core threshold).

**This is not a pure display fix.** A same-week live check showed
`rushing_attempts`/`targets` byte-identical with the flag on/off for the NE
case specifically - `role_scale` (which reads this same share against a
player's PRIOR-season share to rescale his prior-rate contribution) is
computed earlier in the per-position loop than this correction runs, and
for that one case its `ROLE_VOLUME_CLIP` bound was already saturated on
both sides of the fix. A wider diff across real 2023 weeks (script at
`.sweeps`-adjacent scratch, not committed) found the correction DOES move
`Model Proj Pts` for many other real absence/return pairs the same shape
(Jahmyr Gibbs/David Montgomery DET, Bijan Robinson ATL, 8-20 RB rows per
week in 2023 wks 2-7) - the NE case just happened to sit at a clip
boundary.

**Backtest** (`--add v2_rb_in_season_share_conservation --add-features
v2_historical_injury_replay`, 2023-2025 wks 2-17, harness v2):

| scope | RMSE before -> after | bias before -> after | Holm p |
|---|---|---|---|
| RB (whole pool) | 6.862 -> 6.862 (Δ+0.000, CI incl. 0) | -0.478 -> -0.478 | 1.0 |
| TE | 5.003 -> 5.002 (Δ-0.001, CI incl. 0) | -0.623 -> -0.618 | - |
| START-RB | 7.858 -> 7.872 (**Δ+0.014, CI[+0.004,+0.024]**) | -0.418 -> **-0.464** | **0.019** |

VERDICT: INCONCLUSIVE, bias growth +0.007 - harness recommendation is "stays
unshipped". The real, CI-excludes-zero cost is concentrated on START-RB and
is a bias DEEPENING (more under-projection), the same shape as the
2026-09-25 capacity/vacancy double-count fix: removing a real, confirmed
double-count (two RBs' shares independently reading as their own accurate
role, jointly impossible) costs some under-projection on a role-expansion
week where the OLD, unconserved share happened to already be closer to
what actually developed. Not yet shipped - this is the same
under-project-to-remove-a-confirmed-error tradeoff the user explicitly
accepted for the double-count fix; ship/hold decision pending the same
explicit call for this one. See [[bias-veto-error-cancellation]].

### (2)/(3) CJ Stroud / team-plays: a harness blind spot, then a real (if modest, unconfirmed) fix

First finding: `_vectorized_game_script_multiplier`'s personal-curve
read-off (a) excludes `passing_attempts` from `SCRIPT_ELIGIBLE_STATS`
entirely (grouped with rate/quality stats it was never really about - a
raw attempt COUNT is exactly the kind of volume stat `rushing_attempts`
already covers), and (b) requires >= 4 of the player's own games before it
activates ANY stat, at all - a floor that cannot help in September no
matter which stats are eligible. Stroud (wk1 38 att, wk2 55 att in a 6-20
loss to CIN) had 2 games; nothing corrected his recency-weighted average
for the wk2 game's score-state distortion. Model projected 41.61 wk3
attempts; the real wk3 game (now known) came in at 27.

First attempt (`v2_offense_blowout_discount`, mirroring the shipped
DEFENSE_BLOWOUT_MARGIN/DISCOUNT onto a player's own team's blowout games):
built, live-tested, measured EXACTLY INERT - Stroud's wk2 margin was only
14 points, under the 28-point bar that constant was tuned for on the
defense side. Kept (harmless, flagged off) but insufficient for this class
of everyday script effect.

Real fix (`v2_offense_script_pool_blend`): extends `SCRIPT_ELIGIBLE_STATS`
to `passing_attempts`, and replaces the 4-game hard floor with a continuous
evidence blend (`SCRIPT_POOL_BLEND_K` = 4, same reference point as the old
floor) toward a POSITION-POOLED version of the identical bucket/margin
curve - built as a "pool of ratios" (each pool player's own bucket value /
his own season average, averaged across players), not a "ratio of pools",
specifically to avoid conflating "does volume move with script" with
"which players happen to sit in which margin buckets" (a good offense is
both more often favored and simply produces more at every margin - pooling
raw values first measured that confound on the initial pass: 1.006x,
essentially a no-op, before the redesign). Pool membership requires >=
`SCRIPT_POOL_MIN_PLAYERS` (5) players who already have a real 2-bucket
personal curve of their own - excludes the very thin player being solved
for from contaminating his own fallback.

**While validating this, found the backtest harness itself could not see
ANY version of this mechanism.** `target_margins` is unconditionally `{}`
for every historical/backtest target
(`if not (use_v2_guard and historical_target) else {}`) - the SAME guard
that correctly disables the live-only injury feed for a backtest was also
applied to market odds, which are NOT live-only: `fetch_game_lines`'s
nflverse archive carries real closing lines for a played week
(confirmed live: 272/272 2023 games, every week posted), and
`game_environment` a few hundred lines below already reads the identical
archive for a played week with NO such guard. First backtest of
`v2_offense_script_pool_blend` (2022-2025 wks 2-6) came back at **exactly
0.000 on every scope** - not because the mechanism doesn't work (a live
check the same day moved Stroud 41.61 -> 40.03), but because it had never
actually run inside a backtest, ever, including the already-shipped,
unflagged `SCRIPT_ELIGIBLE_STATS` stats that predate this whole
investigation.

Fixed: `_historical_target_margins(schedule_df, week, opponents)` computes
the same margin `_target_margins_by_team` would (each team's own
`game_environment` implied points minus its opponent's), read straight off
the already-loaded schedule instead of the separate live-odds-API call -
no new network dependency, and LIVE (non-historical) behavior is untouched
(only the historical branch changes). `source_contract['market_script']`
relabeled from `'disabled_historical'` to
`'historical_schedule_closing_line'` to match. This is a permanent harness
fidelity fix, not itself a candidate flag - it changes what
`DEFAULT_FEATURES` (baseline) itself does in every backtest from now on,
since the already-shipped script-curve stats now actually fire historically
for the first time.

**Re-backtested with the harness fixed** (2022-2025 wks 2-6, harness v2):

| scope | RMSE before -> after | bias before -> after |
|---|---|---|
| ALL | 6.506 -> 6.506 (Δ-0.000, CI[-0.015,+0.014]) | -0.698 -> -0.647 |
| QB | 7.768 -> 7.767 (Δ-0.000) | -0.595 -> -0.580 |
| RB | 6.874 -> 6.881 (Δ+0.007, CI[-0.020,+0.032]) | -0.464 -> -0.466 |
| WR | 6.524 -> 6.522 (Δ-0.002) | -0.865 -> -0.777 |
| TE | 4.976 -> 4.967 (Δ-0.009) | -0.704 -> -0.641 |
| START-WR | 8.417 -> 8.409 (Δ-0.008) | -1.362 -> -1.203 |
| START-TE | 6.633 -> 6.610 (Δ-0.023) | -1.196 -> -1.101 |
| START-ALL | 7.933 -> 7.930 (Δ-0.003) | -0.754 -> -0.674 |

VERDICT: INCONCLUSIVE (no Holm-adjusted scope excludes 0 at this window
size), harness recommendation "stays unshipped". Every point estimate
trends the theoretically-expected direction (bias moving toward zero on
QB/WR/TE/START-WR/START-TE/START-ALL; RMSE improving, not just bias, on
WR/TE/START-WR/START-TE) except RB, which wobbles the other way inside a
CI that includes 0. Not a confirmed win by this project's own bar
(CI must exclude 0), but not a rejection either - directionally consistent
across five weeks x four years, with the live Stroud case as a concrete,
hand-verified, hindsight-correct example of the mechanism working as
designed. Initially kept as an available, unshipped candidate flag pending
either a larger backtest window (this one is deliberately narrow - wks 2-6
is the exact window the fix is designed to matter in, before real
per-player history accumulates) or an explicit call to ship on the live
evidence and sound design alone.

**Moved to DEFAULT_FEATURES (always-on) the same day**, on that explicit
call - the user's own words: "it's not quite a win, but it's important for
this case that we saw." Ships without a CI-excludes-zero confirmation, on
the strength of (a) the live, hindsight-verified Stroud case, (b) every
scope but RB trending the right direction, and (c) no scope regressing
outside a CI that includes 0. One open item, not yet checked: `CALIBRATION_
INPUT_FEATURES` boards (`scripts/fit_weekly_calibration.py`) are historical-
target boards built with `as_of_week=week`, so - now that the harness's own
historical-market blind spot is fixed - this flag (and the already-shipped
SCRIPT_ELIGIBLE_STATS stats generally) will actually fire during
calibration FITTING for the first time, mildly shifting the raw `Model
Proj Pts` distribution the current WEEKLY_CALIBRATION intercept/slope was
fit against. Unlike the double-count fix (verified a strict no-op for
calibration fitting, since that one is injury-replay-gated only), this one
has no such guarantee. Likely small given the correction itself is a few
percent on early-season volume only, but not verified - re-run
`fit_weekly_calibration.py` and compare against the current fitted line if
calibration drift is ever suspected.

**Unrelated bug found in passing**: `stat_trace[stat]['script_status']` is
a single scalar string, but `_trace_value` indexes it like a per-player
array (`values[index]`) - Python string indexing then silently returns one
CHARACTER (`'modeled'[4] == 'e'`) instead of the real status, in the Deep
Dive panel only. No projected stat is affected. Flagged as a separate task
rather than mixed into this fix (task_bd2ba3ef).

## 2026-09-29 — item 5 (Steps B/C) SHIPPED: `v2_script_neutral_volume` confirmed on a real train/test split

Built per the user's explicit direction: "build the steps B and C of 5 for
the more complex build. Set it off with a backtest if needed."

**What it is**, in one line: `scripts/fit_script_curves.py` fits, on
2016-2021 play-by-play, how much a player's own volume (relative to his own
season average) moves with REALIZED in-game script (`f_real`, piecewise
around 0 - leading/trailing get separate slopes) and with the PREGAME
spread (`f_exp`, a single flatter slope) - 6 (position, stat) pairs: QB
passing_attempts/passing_yards, RB rushing_attempts/targets, WR/TE targets.
`v2_script_neutral_volume` divides every one of a player's PAST games by
`f_real` for that game's own realized script (`data.loaders.
realized_script_by_team_week`, both current- and prior-season history)
BEFORE it enters any average, then multiplies the blended rate by `f_exp`
for the UPCOMING week's own market margin. Receptions/receiving_yards
inherit their targets curve; passing_completions inherits passing_attempts'
- only the 6 fitted pairs get their own curve. Skips
`_vectorized_game_script_multiplier`/`v2_offense_script_pool_blend` for
exactly the stats it covers, so nothing double-counts.

**Fitted curves** (2016-2021, n=2855-11953 per row):

| pos | stat | beta_lead | beta_trail | beta_exp |
|---|---|---|---|---|
| QB | passing_attempts | -0.0182 | -0.0002 | +0.0014 |
| QB | passing_yards | -0.0102 | +0.0095 | -0.0016 |
| RB | rushing_attempts | -0.0087 | +0.0379 | -0.0025 |
| RB | targets | -0.0504 | +0.0204 | +0.0023 |
| WR | targets | -0.0353 | +0.0113 | +0.0014 |
| TE | targets | -0.0300 | +0.0136 | +0.0008 |

Some trailing slopes are smaller than intuition predicts (QB
passing_attempts' beta_trail is nearly 0) - a real, expected property of
this exact method, not a bug: normalizing each game to the PLAYER'S OWN
season mean dilutes the within-player script signal whenever that mean
itself already carries some of his team's habitual script (a team that
trails a lot all year has a QB whose season average is already somewhat
inflated by garbage time). Noted as a known characteristic of the
specified method, not redesigned without evidence a redesign would help -
the backtest is the real arbiter here, not an intuition check on the
coefficients alone.

**First implementation bug, found before backtesting**: the pool-of-values
version of the pool curve (an EARLIER, unrelated flag,
`v2_offense_script_pool_blend`) had already taught the same lesson once
this session; this build got the normalization right from the start
because of that.

**Backtest** (harness v2, 2022-2025 weeks 2-8 - the exact early-season
window this mechanism targets, held OUT from the 2016-2021 fit window, a
real train/test split):

| scope | RMSE before -> after | pairwise before -> after | bias before -> after |
|---|---|---|---|
| ALL | 6.451 -> 6.448 (Δ-0.004, CI incl. 0) | 0.745 -> 0.745 | -0.686 -> -0.714 |
| QB | 7.898 -> 7.906 (Δ+0.008, CI incl. 0) | 0.614 -> 0.614 | -0.808 -> **-0.640** |
| RB | 6.731 -> 6.717 (Δ-0.014, CI[-0.029,+0.002]) | 0.756 -> 0.756 | -0.542 -> -0.458 |
| START-RB | 8.112 -> 8.084 (Δ-0.027, CI[-0.058,+0.003]) | 0.631 -> 0.632 | -0.630 -> -0.483 |
| START-WR | 8.227 -> 8.221 (Δ-0.005) | **0.579 -> 0.586 (Δ+0.007, CI[+0.001,+0.013])** | -1.168 -> -1.377 |
| START-ALL | 7.905 -> 7.893 (Δ-0.012, CI incl. 0) | **0.626 -> 0.629 (Δ+0.003, CI[+0.001,+0.005])** | -0.823 -> -0.842 |

VERDICT: **SHIP-ELIGIBLE**. START-ALL pairwise accuracy CI excludes 0 (the
§1 primary-metric bar), bias growth +0.019 (well under the 0.3 cap),
Holm-adjusted per-position p all 1.0 (no scope significantly worse).
START-WR pairwise also independently clears the bar. QB's own bias moved
meaningfully toward zero (-0.808 -> -0.640) even though QB's RMSE ticked
up slightly (not significant). **SHIPPED into DEFAULT_FEATURES** on this
result.

**Test-suite fallout, fixed before shipping**: `realized_script_by_team_week`
is a REAL network-backed function (nflverse play-by-play), and shipping it
into `DEFAULT_FEATURES` meant every existing test that builds a board
without explicitly mocking it now calls it for real. One test
(`test_cold_start_manual_qb1_receives_full_prior_per_game_workload`) failed
outright - its synthetic KC/DEN fixture happened to coincide with a REAL
2025 KC-DEN game, so the test's expected number silently depended on what
actually happened in a real NFL game. Fixed by adding
`wp.realized_script_by_team_week = lambda year: {}` (this function's own
documented degrade-gracefully default) alongside every existing
`wp._target_margins_by_team` mock, in all 6 tests that use that pattern -
not just the one that happened to fail, since the other 5 had the same
latent fragility and simply hadn't hit a real-game coincidence yet.

**Confirmed on the second window** (2026-09-29, same day): ran the plan's
remaining weeks 5-17 protocol window as an ablation (the flag is already
shipped, so `--flags` not `--add`) on 2022-2025. Removing it measurably
HURT: START-ALL RMSE 8.623 -> 8.663 with it ablated (Δ+0.040,
CI[+0.025,+0.055], excludes 0), pairwise 0.599 -> 0.594 (Δ-0.005,
CI[-0.007,-0.004], excludes 0). RMSE got worse in every whole-pool position
except QB (which stayed flat, Δ-0.001, not significant - consistent with
this flag helping QB mostly through bias, not RMSE, on the earlier window
too). RECOMMENDATION: "CONFIRMED HELPING - keep it shipped." This is not
just an early-season effect - it holds across the full season. No further
action needed on item 5.

## 2026-09-29 — item 6 built: `v2_xtd` backtested INCONCLUSIVE, kept as an unshipped candidate

Built the full pipeline per the plan's spec: `data.transforms.
build_redzone_usage` extended with zone splits (rush: inside-5/6-10/11-20;
targets: inside-10/11-20/outside-20) and an `as_of_week` filter (backward-
compatible - the existing whole-season display caller is unaffected), a new
`team_zone_opportunities` for the team-level denominator, `scripts/
fit_xtd_rates.py` (league TD-rate-per-zone/position + team zone-volume
elasticity vs. implied total, both fit 2016-2021), and `xtd_blended_rate`
(`v2_xtd`): `c*own_rate + (1-c)*xTD`, replacing the standard blend for
`receiving_tds`/`rushing_tds` only.

**A real implementation bug found before backtesting**: this nflfastR
play-by-play export carries NO `rusher_position`/`receiver_position`
column at all (confirmed empty on a real pull) - the first version of
`fit_xtd_rates.py` silently produced an EMPTY league TD-rate table (every
play fell through to position 'UNK', filtered out entirely) rather than
erroring. Fixed by sourcing position from the app's own weekly stats table
(`player_id`, the same gsis-id format `build_redzone_usage`'s own
docstring already documents matching pbp's rusher/receiver id columns)
instead of a pbp column that was never there. A completely silent all-zero
result is exactly the kind of failure worth a second look before trusting
a fit - re-ran and got sane, monotonically-decaying-by-distance rates
(rush inside-5 ~0.40-0.48, inside-20 ~0.04-0.07; target inside-10
~0.30-0.39, outside-20 ~0.01-0.02).

**Backtest** (`scripts/backtest_xtd.py`, built for this - `backtest_
component.py`'s shared harness only scores fantasy points, and the plan is
explicit that MAE/points reward a mostly-zero TD count for staying low, so
this needed its own script scoring Poisson deviance/Brier directly against
per-player weekly TD counts). 2022-2025 weeks 2-6:

| stat | Poisson deviance/obs | Brier | exact-zero rate |
|---|---|---|---|
| receiving_tds (n=6126) | 0.5688 -> 0.5608 (Δ-0.0081, CI[-0.0272,+0.0121]) | 0.1000 -> 0.0999 | 0.309 -> 0.225 |
| rushing_tds (n=2223) | 0.7807 -> 0.7913 (Δ+0.0107, CI[-0.0397,+0.0646]) | 0.1366 -> 0.1365 | 0.174 -> 0.183 |

Points RMSE (secondary only, per the plan): 6.507 -> 6.501 (Δ-0.007).

VERDICT: **INCONCLUSIVE**. receiving_tds trends the right direction on
deviance but the CI includes 0; rushing_tds trends slightly the wrong way,
also not significant (a wide CI on a smaller n). Brier is a wash for both.
The exact-zero rate fell as designed for receiving_tds (point 7's own
intent) but rose slightly for rushing_tds. Not shipped - kept as an
available, off-by-default candidate rather than either promoted or
deleted, on the same "harmless, real design, not yet confirmed" basis
`v2_offense_script_pool_blend` sat on before ITS confirmation.

**Not yet tried, worth doing before a final call**: the weeks 7-17 window
(mid/late season - not yet run); a `K_td` sweep ({4, 8, 12, 20} per the
plan - 6/8 are untuned seed guesses, not fitted); and checking whether
rushing_tds' weaker number specifically traces to QB scrambles (a QB's
own rushing zone opportunities are a much less zone-concentrated, less
as-of-predictable quantity than a true RB carry, and `XTD_ZONE_STATS`
currently treats them identically to RB rushing_tds).

## 2026-09-29 (follow-up) — weeks 7-17 window: `v2_xtd` reverses to a clear, significant win

Ran the second protocol window (`scripts/backtest_xtd.py --years 2022-2025
--weeks 7-17`), the one piece of item 6's protocol left open above. Result
is a sharp reversal from weeks 2-6 - both stats now clear a real ship bar:

| stat | Poisson deviance/obs | Brier | exact-zero rate |
|---|---|---|---|
| receiving_tds (n=13719) | 0.6205 -> 0.5372 (d-0.0833, CI[-0.1238,-0.0491]) | 0.1012 -> 0.0984 (d-0.0028, CI[-0.0043,-0.0015]) | 0.322 -> 0.210 |
| rushing_tds (n=5050) | 0.9077 -> 0.8644 (d-0.0432, CI[-0.0785,-0.0128]) | 0.1400 -> 0.1372 (d-0.0027, CI[-0.0042,-0.0013]) | 0.269 -> 0.233 |

Points RMSE (secondary only): 6.597 -> 6.567 (d-0.030). Both stats now have
CIs that exclude 0 on BOTH primary metrics, on roughly double the sample
size of the weeks 2-6 window, and the exact-zero rate falls for rushing_tds
here too (unlike weeks 2-6, where it ticked up).

**Why weeks 2-6 read differently.** The player zone-share blend is
`G/(G+K)` with `K=4` current-season team-games against the prior season
(plan step 3) - in weeks 2-6 that blend is still leaning heavily on prior-
season zone shares (at most 5 games of current signal, often fewer once
`as_of_week` filtering is applied), which is a noisier estimate of a role
that can shift game-to-game early in a season (injuries, depth-chart
churn). By weeks 7-17 the current-season zone-share estimate has enough
games to dominate the blend, and the mechanism's real edge - a
zone/opportunity-weighted rate instead of a raw own-rate that can be
exactly zero - shows up cleanly. This is a plausible, mechanism-consistent
explanation, not just "noise happened to flip sign," but it hasn't been
directly tested (e.g. by looking at the blend weight `c` player-by-player
across the two windows).

**Not done from the plan's full protocol**: the weeks-1-with-
`v2_historical_ourlads` cold-start window, and scoring
`v2_td_volume_shrink`/`v2_td_career_regress` as comparators under the same
`td_metrics`. Neither is expected to overturn the weeks 7-17 result (that
window alone is a strong, high-n, both-metric win), but both remain
useful confirmatory follow-ups if pursued later.

**VERDICT**: combined across both windows, `v2_xtd` looks like a real
improvement that needs a few weeks of current-season data to engage -
harmless-to-neutral early, clearly better from week 7 on. Three options
were put to the user: ship as-is now, ship gated to `as_of_week >= 7`
only, or hold until the remaining protocol items are run. **The user chose
to ship as-is**: `v2_xtd` is in DEFAULT_FEATURES, ungated. Full suite
647/647 green after the ship (no test-hermeticity regression from its
`load_pbp`-backed zone context).

## 2026-09-29 — clean-room WR/TE target flatness root-caused: depth receivers projected as if they always play (`v2_wrte_participation`, candidate)

The known issue from the 2026-09-25 entry: in a WR/TE room with nobody OUT
the room's target TOTAL is about right, but ranks 1-3 come in short and
ranks 6-8 long. That entry put it on "the uniform capacity factor
spreading a correct total evenly over a tail that over-claims". The
tail over-claim part is right. But the uniform factor can't be the thing
that flattens: one proportional factor per room leaves every player's
SHARE of the room exactly where it was. The flattening is upstream.

**Diagnosis** (`scripts/diag_target_flatness.py`, DEFAULT_FEATURES +
injury replay, 2022-2025 wk3-17, log
`.sweeps/diag_target_flatness_2022-2025_wk3-17.log`). Share slope = OLS
slope of actual room share on projected room share; 1.0 is correct
spread, above 1 is too flat.

| stage | share slope (replay-clean, 1125 team-weeks) | strict-clean (414) |
|---|---|---|
| blended rate | 1.090 | 1.074 |
| after matchup/script/pace/env | 1.087 | 1.070 |
| final (after vacancy + capacity) | 1.087 | 1.070 |

All of it is already there at the blend. The blend weights aren't the
cause: the model's current-vs-prior weight sits within noise of the
least-squares weight in every games-played bucket, with no consistent
direction. Neither is the position-average fallback on its own (it's
steeper, 1.22, but only 20% of rows). What is:

| projected room rank | share of rows with no box score that week | proj − actual, players who played |
|---|---|---|
| 1 | 9% | −0.96 |
| 4-5 | 22% | −0.59 |
| 6-8 | **44%** | −0.39 |
| 9+ | **66%** | −0.49 |

Among players who actually played, every rank is UNDER-projected,
including the tail. The tail only reads as over-projected because it
often doesn't play at all - a healthy scratch, or active with no offensive
snap - and still gets its full ~1 target. `expected_snap_share` is
deliberately a share-WHEN-ACTIVE, leaving "is he playing" to the injury
feed (its docstring explains why: a returning starter must not be read at
a third of his role). A depth receiver's non-appearance never reaches the
injury feed. So every one of them projects as if he'll suit up, the room
over-claims its budget, and the uniform capacity trim (about ×0.74 on
average) takes that phantom volume out of the starters too.

**Side finding, not fixed here:** the historical injury replay misses
IR/PUP/suspension absences (2024 wk8: Higgins, Collins, Hockenson and
Jameson Williams all at Availability 1.0). Their rooms count as "clean"
though a real contributor was gone. The diagnostic's strict-clean view
drops any room where a player projected ≥1.5 targets didn't play
(hindsight, diagnosis only). The same gap sits under every replay-on
backtest.

**The fix: `v2_wrte_participation`** (in-season WR/TE only). Scale the
player's whole stat line by `1 − α·(1 − g(s))`, where `g(s)` is P(box-score
row | active snap share s) relative to an established starter (s ≥ 0.70),
so a starter is exactly 1.0 and the injury-miss rate everyone shares
cancels out. Applied before vacancy and capacity, so the freed volume goes
back through the normal uniform refit. Cold start excluded: its share is
already a whole-season share with missed weeks counted as zero.

- **Curve** fit on 2019-2021 raw weekly stats (`scripts/fit_participation_curve.py`
  → `data/participation_curve.json`, n=13,302), isotonic-smoothed. Relative
  participation ~0.54 at s≈0, 0.58 at 0.25, 0.68 at 0.35-0.45, 0.81 at 0.55,
  0.89 at 0.65, 1.0 at 0.70+. The same curve measured on the model's own
  boards (2022-2023) has the same shape.
- **Strength α = 0.5**, tuned offline on 2022-2023 (targets, room refit to
  the same budget). Full strength overshoots (share slope 0.93, top-3 +0.35)
  because the model's depth rates already sit below what those players get
  when they play. Target RMSE was best at α 0.4-0.5 over all rooms and 0.6
  over clean rooms.
- **Confirmed on 2024-2025**, outside both the curve's fit years and the
  α-tuning years.

**Harness v2, 2024-2025 wk3-17, add mode, injury replay in both arms**
(log `.sweeps/harness_wrte_participation_2024-2025_wk3-17.log`). Verdict
**SHIP-ELIGIBLE**, bias growth −0.189 (bias shrinks), Holm p all ≥ 0.40:

| scope | RMSE Δ (95% CI) | pairwise Δ (95% CI) | bias |
|---|---|---|---|
| START-ALL | **−0.031** [−0.045, −0.017] | +0.002 [+0.001, +0.003] | −0.779 → −0.590 |
| START-WR | **−0.062** [−0.090, −0.034] | +0.003 [−0.000, +0.007] | −1.132 → −0.837 |
| START-TE | **−0.042** [−0.071, −0.013] | **+0.010** [+0.003, +0.017] | −1.572 → −1.406 |
| WR (all) | −0.033 [−0.049, −0.018] | +0.001 [+0.000, +0.002] | |
| TE (all) | −0.020 [−0.034, −0.005] | +0.003 [+0.001, +0.004] | |
| START-RB | +0.004 [−0.013, +0.020] | +0.000 | −0.316 → −0.144 |
| QB | 0.000 | 0.000 | |

**Flatness on real boards, same window, flag on** (log
`.sweeps/diag_target_flatness_participation_2024-2025_wk3-17.log`, both
arms scored on the same team-weeks):

| | replay-clean base → flag | strict-clean base → flag |
|---|---|---|
| share slope | 1.080 → **1.020** | 1.062 → **1.007** |
| ranks 1-3, room-sum error | −0.63 → −0.23 | −1.79 → −1.40 |
| ranks 6-8, room-sum error | +0.79 → +0.35 | +0.40 → +0.05 |
| target RMSE | 2.246 → 2.231 | 1.968 → 1.952 |

The top-3 shortfall left in strict-clean rooms is mostly a low room total
(−1.5 to −1.7 targets). That's a selection effect of keeping only rooms
where every contributor played, not a split problem.

**Side effects.** (1) RB: with `v2_pass_capacity_matchup_flex` the RB vs
WR/TE budget split follows this week's projected mix within ±0.08 of the
prior share. A smaller WR/TE claim moves a little budget to the RBs: START-RB
bias −0.316 → −0.144, RMSE +0.004 (CI includes 0), RB weeks-better 9-21.
Net neutral, but it's a real interaction. (2) In rooms with an OUT player,
freed depth volume also flows to the top vacancy recipient. The offline
check had OUT-room ranks 1-3 moving further over. The START pools still
improve overall.

**Not done:** a harness run on 2022-2023 (α was tuned there, so it's
partly in-sample) and a WR/TE calibration re-fit, which would follow a
ship per the "re-fit whenever DEFAULT_FEATURES changes" rule.

**Status: candidate, NOT in DEFAULT_FEATURES** pending the user's sign-off.

## 2026-09-29 — injury replay was missing reserve-list players; completing it exposes a long-absence double count in vacancy (`v2_vacancy_absence_decay`, candidate)

**The gap.** `v2_historical_injury_replay` reads the weekly injury REPORT.
A player on IR, PUP, NFI or a suspension is off the 53 and never appears
on it, so the replay left him at full availability. Example, 2024 wk8:
Nico Collins (IR), T.J. Hockenson (PUP), Jameson Williams (suspended) all
projected in full. Measured on the board parquet, 2022-2025 wk3-17: the
replay zeroed 1,208 player-weeks; another 1,992 board rows carried a
reserve-list status (nflverse weekly rosters: RES/EXE/RET) and every one
of them recorded no stat line that week. 690 of those were projected >= 5
points, 252 >= 10 (Justin Jefferson at 21.6 while on IR).

**Fix (backtest-only): `v2_historical_reserve_replay`.** Adds every
RES/EXE/RET player from that week's weekly roster as OUT, matched by
gsis_id, riding on the existing replay flag. Reserve status wins over a
same-week report entry. Gameday inactives (INA) are deliberately NOT
replayed: they are announced ~90 minutes before kickoff, later than the
live feed, so using them would leak. The live feed already treats
IR/PUP/SUS/NFI as out (`_ASSUME_OUT_STATUSES`), so this makes the
backtest match live, not the reverse.

Effect on how much of the injury layer earlier experiments could see, WR/TE
rooms with an OUT source, 2024-2025 wk3-17: 344 (report only) -> 606.
RB rooms: 144 -> 359. The vacancy sub-component ablation, the
`RECEIVER_VACANCY_RANK_DECAY` sweeps and the double-count fix all ran on
the smaller set, weighted toward fresh absences.

**What the complete replay shows** (`scripts/diag_vacancy_absence_length.py`,
2024-2025 wk3-17, log `.sweeps/diag_vacancy_absence_length_2024-2025_wk3-17.log`).
Room volume projected minus actual per team-week, split by how many team
games the OUT player had already missed:

| games source already missed | WR/TE targets | RB carries | RB targets |
|---|---|---|---|
| 0 (fresh) | -0.13 | +1.97 | -1.04 |
| 1 | +0.12 | +5.77 | -0.34 |
| 2-3 | **+1.60** | **+7.00** | -0.09 |
| 4+ | **+1.60** | **+10.04** | +0.62 |

Vacancy hands out the OUT player's FULL projected volume, taken from his
last appearances. For a fresh absence that is the right amount. Once he
has missed games, his teammates' recency-weighted in-season rates already
contain them, with his volume spread over whoever played, so the handout
counts it a second time. The injury-neutral capacity claim
(`v2_pass_capacity_injury_neutral_claim`) reads the same stashed volume and
double-counts the same way.

**Fix: `v2_vacancy_absence_decay`, no fitted parameters.** A sidelined
player's stashed `_full_` volume is scaled by
`1 - A * G/(G+K)`. `A` is the recency weight (`RECENCY_DECAY`^weeks-ago)
of his team's games since his last appearance over all its games so far,
`G` is team games played, and `K` is `STAT_K['targets']` (3). That is
the share of teammates' blended rate that already reflects the absence.
Healthy rows never read `_full_`, so only sidelined players are touched;
cold start is excluded (no in-season sample). Because vacancy and the
capacity claim both read that one stash, a single change fixes both.
Nico Collins, 2024 wk8 (out since wk5): 10.23 -> 6.16 targets handed out.

**Harness v2, 2022-2025 wk3-17, add mode, both arms on injury replay +
reserve replay** (log
`.sweeps/harness_vacancy_absence_decay_2022-2025_wk3-17.log`). Verdict
**SHIP-ELIGIBLE**, bias growth +0.111 (cap 0.3), Holm p all 1.0. Nothing
is fitted, so all four seasons are out-of-sample for it.

| scope | RMSE Δ (95% CI) | pairwise Δ (95% CI) | bias |
|---|---|---|---|
| START-ALL | **-0.031** [-0.043, -0.017] | **+0.003** [+0.002, +0.005] | -0.213 -> -0.324 |
| START-WR | **-0.052** [-0.071, -0.031] | **+0.008** [+0.005, +0.011] | -0.415 -> -0.541 |
| START-RB | **-0.028** [-0.054, -0.003] | +0.002 [-0.001, +0.004] | +0.115 -> -0.079 |
| START-TE | -0.019 [-0.038, +0.002] | +0.002 [-0.003, +0.007] | -0.756 -> -0.789 |
| ALL | **-0.019** [-0.026, -0.011] | +0.001 [+0.001, +0.001] | -0.199 -> -0.268 |
| QB | 0.000 | 0.000 | unchanged |

Weeks better (START-ALL RMSE): 43-17. The bias moves the same way the
2026-09-25 double-count fix did: removing surplus volume from OUT rooms
uncovers a separate general under-projection in WR/TE, while RB moves
toward zero.

**Not done.**
- Calibration re-fit, which follows any ship per the house rule.
- Interaction with `v2_wrte_participation` (both candidates; neither is
  shipped, and both act on the same rooms).
- RB rooms carry a large projected-minus-actual gap in carries even when
  nobody is out: clean rooms were +5.7 per team-week (27.6 projected vs
  21.9 actual, arm B). Unexamined. It may be the same mechanism as the
  WR/TE participation problem (depth backs projected as if they always
  play), or a missing in-season carry-conservation pass. Worth its own
  diagnostic.

**Status: `v2_vacancy_absence_decay` SHIPPED into DEFAULT_FEATURES** at the
user's direction ("looks like an overall win"). No calibration refit: it
only touches sidelined rows, and the calibration fit boards have no injury
feed (nobody sidelined), so it is a strict no-op there. Same reasoning as
`v2_pass_capacity_injury_neutral_claim`. `v2_historical_reserve_replay`
stays backtest-only by design (it only acts under the replay flag). The
sibling candidate `v2_wrte_participation` remains on hold.

**Update 2026-09-29: `v2_wrte_participation` SHIPPED into DEFAULT_FEATURES**
at the user's direction, on the 2024-2025 harness result and the
clean-room flatness check above (share slope 1.080 -> 1.020). Two things
still owed: (1) the WR/TE calibration re-fit, because unlike the
absence-decay flag this one acts on every in-season WR/TE, so the
calibration fit boards change; (2) a joint check with
`v2_vacancy_absence_decay`, which the two harness runs did not do (each was
measured with the other off).

## 2026-09-30 — RB carries over-projected ~28%: traced to `v2_script_neutral_volume`'s fitted curves (level and shape); `v2_script_neutral_level_fix` (candidate)

**Symptom.** In RB rooms with nobody OUT, 2024-2025 wk3-17, the board projected
27.6 carries per team-week against 21.4 actual (ratio 1.29). Shares inside the
room were close to right (RB1 63% projected vs 66% actual), so it was a level
problem. `scripts/diag_rb_carry_overprojection.py`, log
`.sweeps/diag_rb_carry_overprojection_2024-2025_wk3-17.log`.

**Where it starts.** Not the multipliers (matchup/script/pace/env net to x0.98)
and not injury allocation (these are clean rooms). The blended per-player rates
alone summed to 28.0 carries per room, more than the team's whole 26.7 rush
attempts. A player's own in-season rate was 9.73/game against 8.21 for a plain
trailing mean of the same games (+18%, uniform across tiers). In-season there is
no RB carry budget: `apply_pass_capacity_conservation` trims WR/TE/RB targets to
a team budget, but nothing does that for carries (the RB allocator's team
capacities only run at cold start).

**Ablation.** Same 7 weeks (4,6,...,16) x 2024-2025, 283 clean rooms:

| arm | room carries projected | actual | gap | ratio | yards/carry (proj / actual 4.57) |
|---|---|---|---|---|---|
| as shipped | 27.56 | 21.48 | +6.07 | 1.28 | 3.76 |
| `v2_script_neutral_volume` OFF | 23.41 | 21.48 | +1.92 | 1.09 | 4.42 |
| + `v2_script_neutral_level_fix` | 24.10 | 21.48 | +2.62 | 1.12 | 4.30 |

**Cause: the flag's curves, two defects.**
1. LEVEL. `scripts/fit_script_curves.py` fit log(volume / player season mean)
   through the origin. That ratio's log averages -0.15 to -0.35 (skewed weekly
   volume), and forcing the line through zero pushed the offset into the two
   slopes. Every fitted factor came out <= 1 in every game, so dividing a past
   game by it inflated volume. Volume-weighted mean of 1/f, 2022-2025, out of
   sample: RB carries x1.18, RB targets x1.24, WR targets x1.14, TE x1.14, QB
   attempts x1.04, QB yards x1.06. The forward multiplier is a near-flat slope
   with no level term, so nothing put it back. WR/TE/RB targets were re-trimmed
   by pass capacity; RB carries have no such trim, which is why RBs showed it.
2. SHAPE. The offset in the slopes also flipped the RB carries LEAD slope
   slightly negative (-0.0087) when carries in fact rise ~30% for a team leading
   big (mean ratio 1.32 at script +10..+30). The shipped factor there was 0.90.

**Second-order effect: yards per carry.** Efficiency ratios (yards/carry,
TDs/target, ...) divide RAW dependent stats by the DE-SCRIPTED volume, so an
inflated denominator deflated the ratio by the same ~1.18. Projected yards/carry
was 3.75 against 4.43-4.57 actual. The two errors cancelled almost exactly, which
is why RB rushing yards looked right (33.3 vs 33.0) and why RB points bias was
~0 despite carries +19%. Flag OFF and the fix both restore yards/carry (4.42,
4.30). An earlier note that carries and yards/carry would need separate fixes
was wrong: it is one bug.

**Fix (`v2_script_neutral_level_fix`, rides on `v2_script_neutral_volume`).**
`fit_v2` in the fit script: same piecewise form fit WITH an intercept, applied
without it, divided by `level` = volume-weighted mean of exp(slopes . script)
over the 2016-2021 fit window (nothing from 2022-2025 is used). Stored as
`curves_v2` in `data/script_curves.json`; the shipped `curves` section is
byte-identical. Out-of-sample level after the fix: RB carries 1.019, RB targets
1.012, WR 1.008, TE 0.999, QB attempts 1.002, QB yards 0.998. Script effect left
after de-scripting (max-min of mean de-scripted ratio across 5 script bins):
RB carries 0.44 -> 0.18, RB targets 0.81 -> 0.20, WR 0.50 -> 0.15, TE 0.31 -> 0.08.

**Harness v2, 2022-2025 wk3-17, add mode, both arms on the complete injury
replay** (log `.sweeps/harness_script_neutral_level_fix_2022-2025_wk3-17.log`).
Verdict **INCONCLUSIVE** (no significant effect), bias growth +0.166 (cap 0.3):

| scope | RMSE delta (95% CI) | pairwise delta | bias |
|---|---|---|---|
| START-ALL | -0.002 [-0.009, +0.005] | 0.000 [-0.001, +0.001] | -0.153 -> -0.319 |
| ALL | -0.001 [-0.005, +0.003] | 0.000 | -0.247 -> -0.334 |
| START-RB | -0.008 [-0.024, +0.009] | -0.001 | +0.084 -> -0.176 |
| START-QB | -0.002 [-0.018, +0.014] | -0.001 | +0.179 -> -0.146 |
| START-WR / START-TE | -0.002 / -0.002 | 0.000 / +0.002 | -0.270 -> -0.332 / -0.687 -> -0.766 |

Reading it. Points are essentially unchanged, because the inflation was already
cancelled inside RB rushing yards (above), so this is a volume-correctness fix,
not an accuracy gain. It also means the original 9/29 ship's accuracy win is NOT
a level artifact: the win survives with the level removed. The bias moving
negative is the general under-projection the inflation had been partly masking
(QB start bias +0.18 -> -0.15), which the owed calibration re-fit is the right
place to address.

**What is left in RB rooms** (level-fix arm, per clean room): RB1 +1.29 carries
(ratio 1.09; part is selection - the RB1 slot is chosen by projected carries),
RB2 +0.11, RB3 +0.90 (ratio 1.78, 35% had no box score), RB4+ +0.31 (ratio 1.86).
RB3 and below are the same phantom-depth mechanism as the WR/TE participation
fix; an RB participation discount is the next step and would bring the room to
roughly 1.06x (estimate, untested). There is still no in-season RB carry budget.

**Status: SHIPPED into DEFAULT_FEATURES 2026-09-30** at the user's direction, as an
obvious-error removal (accuracy-neutral, bias growth +0.166 under the 0.3 cap).
The calibration re-fit now owed covers this flag and `v2_wrte_participation`
together. RB3/RB4 phantom depth and the missing in-season carry budget are the
next items, in that order.

## 2026-09-30 - `v2_rb_participation` (CANDIDATE): RB3/RB4 phantom depth

**Problem.** After the level fix, clean RB rooms (2024-2025, 7 weeks, 283
team-weeks) still projected 24.10 carries against 21.48 actual (1.122x). By
rank: RB1 +1.29, RB2 +0.11, RB3 +0.90, RB4+ +0.31 carries per room. RB3 is
projected about right WHEN HE PLAYS (2.08 vs 2.00), but only 58% of RB3s and
39% of RB4+ have a box-score row. Healthy scratches and active-but-unused backs
never reach the injury feed, so the model claims their carries every week.

**Mechanism.** A logistic P(box-score row) from four features known entering the
week: expected snap share, season appearance rate (games / team games), appeared
in the team's last game, and fraction of the last 3 team games appeared. It is
fit on 2022-2023 boards as deployed (injured/reserve players already removed by
the replay, so the injury feed is not double counted); `scripts/fit_rb_participation.py`,
parameters in `data/rb_participation.json` (n=3216). Out-of-sample log loss on
2024-2025: 0.307 (snap share alone 0.421, constant 0.542). The factor is
g = min(1, P / ref) with ref = 0.966 (actual rate of the P >= 0.9 group), applied
only to the 3rd-and-lower healthy RB of a room by snap share, in-season only.
Discounting every RB was rejected: it reaches 1.05x but pushes RB2 to -0.35 and
worsens played-row error, because season appearance rate carries past injuries.

**Real boards (same 7 weeks, level-fix arm vs flag on):**

| | level fix | + rb participation |
|---|---|---|
| room carries (actual 21.48) | 24.10 (1.122x) | 23.12 (1.076x) |
| gap RB1 / RB2 | +1.29 / +0.11 | +1.29 / +0.01 |
| gap RB3 / RB4+ | +0.90 / +0.31 | +0.22 / +0.12 |
| points RMSE, all rows (DNP = 0) | 5.615 | 5.573 |
| points RMSE, played rows | 6.343 | 6.332 |
| carry RMSE, all rows | 4.210 | 4.148 |

The team rush-attempt budget now closes (projected 26.66 vs 26.82 actual; RB
+1.15, QB -0.40, WR/TE -0.85). What remains is RB1 (+1.29, ratio 1.09), which
is not a participation problem (RB1s play 96-100%); it is selection plus the
missing in-season carry budget.

**Harness v2** (2022-2025 wk3-17, `--add v2_rb_participation`, replay flags on
both arms): **SHIP-ELIGIBLE**, bias growth -0.045 (bias moves toward 0).

| scope | RMSE | bias |
|---|---|---|
| START-ALL | 7.695 -> 7.691 (-0.003, CI [-0.006, -0.001]) | -0.331 -> -0.286 |
| START-RB | 7.729 -> 7.725 (-0.004, CI [-0.009, +0.001]) | -0.185 -> -0.156 |
| START-WR | 7.945 -> 7.941 (-0.004, n.s.) | -0.350 -> -0.279 |
| START-TE | 6.704 -> 6.702 (-0.003, n.s.) | -0.779 -> -0.718 |
| START-QB | unchanged | unchanged |
| ALL | 6.232 -> 6.230 (-0.002, n.s.) | unchanged |

Pairwise accuracy unchanged everywhere. The harness scores only players with
actuals, so it cannot see the main benefit (carries no longer claimed by backs
who do not play); the small WR/TE gain is a knock-on through pass capacity's
RB/(WR/TE) share band (a smaller RB target claim leaves more of the team
budget to the receivers).

## 2026-09-30 - `v2_rb_carry_budget` (CANDIDATE): in-season team RB carry budget

**Why.** With the level fix and `v2_rb_participation`, clean RB rooms still ran
1.076x actual carries, almost all at RB1 (+1.29). More important, the board's
room SUM was a poor predictor of what a team actually gives its backs: on 408
team-weeks (2024-2025, 7 weeks) it averaged 22.98 vs 21.87 actual with RMSE
7.62 and correlation 0.135. Nothing in the model ever checked it.

**What predicts team RB carries** (`scripts/diag_rb_carry_budget.py`, fit
2019-2022, scored out of sample on 2023-2025 team-games, weeks 3-17):

| budget form | OOS RMSE | corr |
|---|---|---|
| raw season-to-date RB carries/game | 7.044 | - |
| shrunk RB carries/game (K=4 prior games) | 6.753 | 0.228 |
| + spread | 6.691 | 0.263 |
| + spread + opponent pace | 6.707 | 0.255 |
| + spread + opp pace + opp RB carries allowed | 6.644 | 0.287 |
| + total | 6.652 | 0.283 |
| plays/game + RB rate + spread (clip 7) + opp RB allowed | **6.622** | **0.298** |

Team plays/game has no RB-carry signal once the RB rate (RB carries per
offensive play) is in (coefficient ~0). Opponent pace adds nothing once
opponent RB carries allowed is in. The game total adds nothing. Raw carries
by spread: underdogs of 3.5+ ~1 carry below their own rate, favorites of 3.5+
~1.1 above, inside a field goal ~0 (no close-game effect either way); most of
that is team quality, which rate and opponent-allowed already carry, leaving
~0.07 carries per point of spread, flat past a touchdown. Symmetric beat a
down-only cap (6.15 vs 6.65 on the boards) because the board under-claims some
rooms too. Deadband 0.5 vs 1.0 carries: 6.11 vs 6.15 (1.0 kept per the user).

**Mechanism** (`data/rb_carry_budget.py`, fit by `scripts/fit_rb_carry_budget.py`
on 2018-2021 so the 2022-2025 backtest is out of sample; OOS level within
+-0.6 carries each year and below a flat league mean every year):

    budget = lg_rb + 0.092 + 42.86*(rate - lg_rate) + 0.071*clip(spread, +-7)
                   + 0.483*(opp RB carries allowed - lg_rb)

Runs on the assembled board before vacancy; a sidelined back counts at his
stashed pre-injury volume (injury-neutral claim), and that stash is scaled by
the same factor so vacancy hands out budget-consistent carries. A room within
+-1 carry of its budget is not touched; outside, it is pulled to the nearest
band edge (no jump at the edge). Yards and TDs move with carries. In-season only.

**Real boards (2024-2025, 7 weeks), both arms with `v2_rb_participation`:**

| | participation only | + budget (uniform) | + budget (lead-weighted) |
|---|---|---|---|
| clean room carries (actual 21.48) | 23.12 (1.076x) | **22.29 (1.037x)** | 22.29 (1.037x) |
| all rooms, mean vs 21.87 actual | 22.98 | 21.75 | 21.73 |
| team RB carries RMSE / corr | 7.615 / 0.135 | **6.250 / 0.256** | 6.277 / 0.249 |
| gap RB1 / RB2 | +1.29 / +0.01 | +0.87 / -0.29 | +0.74 / -0.25 |
| gap RB3 / RB4+ | +0.22 / +0.12 | +0.13 / +0.10 | +0.19 / +0.12 |
| player carry RMSE (all rows) | 4.148 | **4.035** | 4.070 |
| points RMSE all rows / played | 5.573 / 6.332 | **5.559 / 6.313** | 5.571 / 6.323 |
| calibrated points bias, played | -0.34 | -0.58 | -0.59 |

Uniform beats lead-weighted on every player measure, so only uniform went to
the harness (`v2_rb_carry_budget_lead` stays as an unshipped modifier).

**Known cost: RB points bias goes more negative** (-0.34 -> -0.58 on played
backs). Carries are now about right (-0.22), so the remaining RB shortfall is
EFFICIENCY: projected yards/carry 4.30 vs 4.57 actual (rush yards -2.97 per
played back) and rush TDs -0.05. The old carry inflation had been hiding it.
That is the calibration re-fit (owed) and a yards-per-carry audit, not a
reason to keep the inflated volume.

**Harness v2** (2022-2025 wk3-17, `--add v2_rb_carry_budget`, replay flags and
`v2_rb_participation` on both arms): **INCONCLUSIVE**, bias growth +0.158 (cap 0.3).

| scope | RMSE | pairwise | MAE | bias |
|---|---|---|---|---|
| START-RB | 7.723 -> 7.706 (-0.017, CI [-0.066, +0.030]) | 0.646 -> 0.650 (+0.004, CI [-0.001, +0.009]) | 6.035 -> 5.970 | -0.175 -> -0.712 |
| START-ALL | 7.692 -> 7.689 (-0.003, n.s.) | +0.001 | 5.973 -> 5.954 | -0.289 -> -0.447 |
| ALL | 6.230 -> 6.229 (-0.001, n.s.) | 0.000 | 4.417 -> 4.406 | -0.334 -> -0.417 |
| START-QB / WR / TE | unchanged | unchanged | unchanged | unchanged |

Reading it. Every RB accuracy measure points the right way (RMSE, MAE -0.065,
pairwise +0.004 just short of significance) while start-RB bias grows by 0.54
points. RMSE^2 = error variance + bias^2, so with the level taken out of both
arms the start-RB comparison is ~7.721 -> ~7.673 (-0.048; arithmetic estimate,
not a harness result): the budget improves the SHAPE of RB projections and the
remaining penalty is level. That level is the yards-per-carry / rush-TD
shortfall described above, which the carry inflation used to offset (error
cancellation being removed, not a new error). The RB calibration line was fit on the inflated boards and is the
place to restore the level.

**Status 2026-09-30 (later): both `v2_rb_participation` and `v2_rb_carry_budget`
SHIPPED into DEFAULT_FEATURES** at the user's direction ("commit both then
calibrate"). `v2_rb_carry_budget_lead` stays an unshipped modifier. The
calibration re-fit now covers every flag shipped since the last one:
`v2_wrte_participation`, `v2_script_neutral_level_fix`, `v2_rb_participation`
and `v2_rb_carry_budget`. A yards-per-carry audit (projected 4.30 vs 4.57
actual) is still owed, and the calibration should be read against it: a RB line
that absorbs a fixable efficiency error would hide it.

## 2026-09-30 - Calibration re-fit after the four 09-29/30 ships (NOT APPLIED, decision pending)

`scripts/fit_seasonal_calibration.py --mode dump` (2021-2025, weeks 1-18, new
CALIBRATION_INPUT_FEATURES = DEFAULT_FEATURES minus calibration, i.e. with
`v2_wrte_participation`, `v2_script_neutral_level_fix`, `v2_rb_participation`,
`v2_rb_carry_budget`) then `--mode emit`. 27,918 player-weeks; logs in
`.sweeps/calibration_refit_2026-09-30_*.log`.

**Held-out 2025 startable MAE / signed bias** (fit 2021-2024, half-strength, two-sided):

| pos | shipped lines | refit single | WR/TE 2-bucket |
|---|---|---|---|
| QB | 6.396 / -0.017 | 6.398 / +0.067 | same |
| RB | 5.904 / -1.095 | 5.938 / -0.673 | same |
| WR | 5.833 / -0.711 | 5.848 / -0.499 | 5.826 / -0.490 |
| TE | 5.170 / -1.253 | 5.186 / -1.013 | 5.120 / -0.983 |

RB on a second hold-out (fit 2021-2023, test 2024-2025): shipped 5.793 / -0.960,
half-refit 5.832 / -0.498, full-strength refit (0.856, 2.493) 5.890 / -0.095.
Refit lines if applied: QB (0.752, 4.007), RB (0.938, 1.111), WR (0.965, 0.960),
TE (0.964, 0.843); WR cold (0.908, 1.187) rest (0.991, 0.862); TE cold (0.856,
0.927) rest (1.015, 0.764).

**Reading it.** The four flags moved the needed lines very little (RB 0.907/1.030
-> 0.938/1.111). By the START-MAE criterion the v4 lines were shipped on, the
refit does NOT beat the shipped lines for QB or RB (+0.002 / +0.03-0.04) and
barely does for WR (-0.007) and TE bucketed (-0.05); it buys bias, not accuracy.
Startable RBs who played are under-projected on every channel (2021-2025 wk5+:
rush yards -5.0, rush TDs -0.07, targets -0.40, receptions -0.29, receiving
yards -1.87, points -1.43; every year -0.8 to -1.9), so the RB level gap is not
only the carry-side yards/carry shortfall and a calibration line would be
papering over it. Played-only pools also carry a survivorship effect for any
participation-discounted back (projection is x P(play), the actual exists only
if he played). The RB level needs a cause-level audit before its line moves.

## 2026-09-30 - RB level audit (why startable RBs who played read -1.4 pts)

`scripts/diag_rb_level_audit.py` (collect: 2022-2025, weeks 4,6,...,16, current
DEFAULT_FEATURES + replay; boards in `.sweeps/rb_level_audit/`, output in
`.sweeps/rb_level_audit_analysis.log`). 3,207 live RB rows; every row kept
(DNP = 0) beside the played-only view.

**1. About half the calibration-dump "bias" is selection, not model error.**
Top-36 RBs per week by projected points, raw points bias: -0.35 with the pool
chosen among all live rows (DNP = 0); -0.68 played-only; -0.82 when the pool is
chosen among played rows only, which is what `fit_seasonal_calibration.py --mode
dump` does (it drops no-actual rows BEFORE taking the top-N, so participation-
discounted depth backs who happened to play enter the pool and read low).
The dump's -1.43 (no replay, weeks 1-18) is that effect plus more. A
calibration fit on it would push every RB up to undo the participation discount.
Any re-fit must keep no-box-score rows (actual 0, Availability > 0.01) and take
the pool by projection over all rows.

**2. Volume is fine.** All rows, bias by room rank (RB1/RB2/RB3/RB4+):
carries +0.14/+0.07/-0.02/-0.04, targets -0.06/-0.04/-0.06/-0.03, receptions,
receiving yards ~0. Clean played RB1/RB2 (no OUT back in the room): carries
-0.23, targets -0.10, receiving yards -0.46, catch rate 78.4% vs 78.4%. The
carry budget and participation fixes did their job; the level gap is not volume.

**3. The gap is rushing efficiency, mostly rushing TDs.** Points bias by
channel, top-36 by projection, all rows (total -0.35): rush TDs -0.30, rush
yards -0.07, receiving TDs -0.05, reception/receiving yards ~0, unprojected
fumbles/2-pt +0.07. All live rows (total -0.36): rush TDs -0.19, rush yards
-0.11, receptions/receiving -0.09.
  * Rush TDs: clean played RB1/RB2 TD/carry projected vs actual 2022 .0281/.0301,
    2023 .0256/.0282, 2024 .0299/.0346, 2025 .0323/.0392 (-7%, -9%, -14%, -18%).
    RB1 0.402 vs 0.469 TD/game (-14%), RB2 0.140 vs 0.186 (-25%) over all rows.
    The blended rate itself is already 9% short (0.318 vs 0.351) and the carry
    budget's uniform trim takes another 5% (0.318 -> 0.301).
  * Rush yards: played RB YPC 4.235 projected vs 4.430 actual (-4.4%; RB1 4.274 vs
    4.447). Blended YPC is 4.330 (-2.6%; 2022-2024 within 0.5-1.8%, 2025 -7% on
    this subset - a subset effect, NOT a league shift: whole-league RB YPC is
    4.416/4.167/4.357/4.371 in 2022-25), then RB
    rushing_yards carries a script multiplier that carries/targets do not.
  * Stage trace (played clean RB1/RB2, rush yards): blended 47.9 -> pre-vacancy
    46.5 (script 0.978, pace 0.991, matchup 1.003) -> final 44.1 (carry budget
    -2.4) vs 47.2 actual.

**4. A specific defect: RB rushing yards still use the OLD personal script curve.**
`v2_script_neutral_volume` de-scripts RB rushing_attempts and targets (and
receptions/receiving yards through targets) but has no driver for ('RB',
'rushing_yards') or ('RB','rushing_tds'), so RB rush yards still multiply raw
history by the per-player backward bucket curve (`_vectorized_game_script_
multiplier`). That multiplier averages 0.971 (p10 0.85, p90 1.10) and carries no
signal: clean played RB1/RB2 binned by it, actual yards are flat (45.4, 48.2,
47.6, 43.6, 49.3) and actual carries are flat (10.5-10.7) while projected yards
swing 36.1 -> 51.1 (actual/projected 1.26 at multiplier <=0.9, 0.965 at >1.04).
Removing it (arithmetic on the saved boards): RB1/RB2 yards bias -1.59 -> -0.77,
RMSE 33.145 -> 32.865, MAE 24.244 -> 24.320.

**Status: diagnosis only, nothing changed.** Candidate fixes, in order of size:
(a) drive RB rushing_yards from the rushing_attempts de-scripted factor (or drop
its old curve) behind a named flag; (b) the rush-TD level (-9% to -25%, worst in
2024-25 on the clean-starter subset): K_td / role-based TD prior, plus not
trimming TDs with the carry budget's uniform factor on the lead back; (c) then
re-fit calibration on a pool built over ALL rows. RB TD/YPC levels vary by
season on the clean-starter subset, but the LEAGUE is stable (RB TD/carry
.0300/.0285/.0321/.0330, YPC 4.42/4.17/4.36/4.37 in 2022-25; .0257-.0346 over
2016-2025), so the TD shortfall is not a league-rate drift: projected RB1/RB2
TD/carry (.028-.032) sits at the league average while the lead backs who play
actually score above it (.030-.039).

## 2026-09-30 - `v2_rb_rush_yards_script_neutral` (CANDIDATE): RB rushing yards on the carries' de-scripted curve

**Why.** The RB level audit (entry above) found RB rushing_yards still carried the
old per-player backward script multiplier (mean 0.971, no signal), while carries,
targets and receiving yards were already de-scripted by `v2_script_neutral_volume`.

**Change.** `_script_neutral_driver_stat(pos, stat, rb_rush_yards=True)` makes
('RB','rushing_yards') a dependent of rushing_attempts (`RB_RUSH_YARDS_DRIVER`):
history is divided by the carries' f_real, the forward multiplier is the carries'
f_exp, and the old multiplier is skipped. Carries, TDs, receiving untouched.
Needs `v2_script_neutral_volume` (shipped). Tests: driver map, history
de-scripting (yards and carries share one divisor, YPC preserved), in-season build
(script multiplier 1.0, forward factor equals the carries').

**Real boards** (`.sweeps/rb_level_audit_rushyds/`, 28 weeks 2022-2025, played RBs):
YPC 4.235 -> 4.371 (actual 4.430); RB1 yards gap per game -2.60 -> -0.61, RB2
-3.66 -> -2.83; clean RB1/RB2 rush yards bias -3.11 -> -1.68; top-24 points
bias (all rows) -0.37 -> -0.16.

**Harness v2** (2022-2025 wk3-17, replay flags, current defaults): **INCONCLUSIVE**,
bias growth -0.035 (bias moves toward zero).

| scope | RMSE | pairwise | bias |
|---|---|---|---|
| START-RB | 7.705 -> 7.689 (-0.016, CI [-0.044, +0.011]) | +0.001 | -0.695 -> -0.577 |
| START-ALL | 7.686 -> 7.683 (-0.004, n.s.) | 0.000 | -0.441 -> -0.406 |
| ALL | 6.229 -> 6.227 (-0.002, n.s.) | 0.000 | -0.417 -> -0.396 |
| START-WR / TE / QB | +0.002 / +0.001 / 0 (n.s.) | 0 | unchanged |

Reading it. No accuracy loss anywhere, RB RMSE trends right, RB bias recovers a
fifth of the gap the carry budget opened (-0.71 -> -0.58 in the harness arms).
It is a correctness fix (an anti-predictive multiplier removed), not an
accuracy gain. Status: awaiting ship decision.

**Status 2026-09-30 (later): `v2_rb_rush_yards_script_neutral` SHIPPED into
DEFAULT_FEATURES** at the user's direction, as an obvious-error removal
(accuracy-neutral, bias growth -0.035). Sequencing from here, at the user's
standing instruction (unattended until 6 AM): `v2_xtd_rush_outside_zone` is
tested next against these defaults; a win leads straight to the calibration
re-fit on the final default set, a non-win is iterated on before anything is
pushed. Win bar fixed in advance: harness bias growth under the 0.3 cap, START-ALL
RMSE not worse, START-RB and START-QB bias moving toward zero or RMSE improving,
and the board audit showing the RB rush-TD shortfall materially smaller.

## 2026-09-30 - RB rushing TDs: `v2_xtd_rush_outside_zone` and `v2_rb_carry_budget_keep_tds` (CANDIDATES)

**Where the RB rush-TD shortfall comes from** (28 weeks 2022-2025, all live RB rows,
actual 0.1827 TD/row; team RB room 0.704 TD/game):

| stage | RB-room TD/team-game |
|---|---|
| actual | 0.704 |
| expected from actual zone opportunities x fit rates (RB share only, incl. outside 20) | 0.661 / 0.676 / 0.795 / 0.694 by year (mean 0.706) |
| expected from PRIOR-season zone opportunities x fit rates | 0.691 / 0.650 / 0.683 / 0.727 (mean 0.688) |
| with `v2_xtd_rush_outside_zone`: blended rate (pre-multiplier) | 0.661 (0.1715 per live row; 0.1603 without the zone) |
| ... after matchup/pace/participation (pre-vacancy) | 0.638 |
| ... final board (after the carry budget) | 0.622 |

1. **Outside-20 zone missing.** 12.4% of rushing TDs (RB 13.5%, QB 6.2%; 2016-2025
   pbp) come from carries outside the 20; the xTD half of the blend had no zone for
   them. The team-level zone model WITH it matches actual RB TDs (ratio ~1.0-1.03 over
   2022-2025), so the zone rates themselves are not stale (RB zone TD rates 2022-25
   vs the 2016-21 fit: rz5 0.37 vs 0.40, rz10 0.098 vs 0.110, rz20 0.038 vs 0.042,
   oz20 0.0054 vs 0.0047 - if anything slightly LOW, not high). Flag
   `v2_xtd_rush_outside_zone` adds the zone (RB and QB; rates from
   `data/xtd_rates.json`, refit 2016-2021, only oz20 entries added).
   Real boards: RB TD/row 0.1511 -> 0.1613 (x0.83 -> x0.88 of actual), top-36 raw
   points bias -0.352 -> -0.239, RB TD channel points bias -0.380 -> -0.188.
2. **The carry budget trims TDs it should not.** The budget's uniform factor scales
   rushing TDs along with carries, taking 7.3% of RB rush TDs (RB1 -6%, RB2 -8%) from
   a total already ~12% short. A TD projection is goal-line opportunity, not the
   between-the-20s carry volume a carry budget constrains. What-if on the zone-flag
   boards: leaving TDs at their pre-budget value moves RB TD x0.883 -> x0.947 and the
   top-36 RB TD points bias -0.188 -> -0.025. `v2_rb_carry_budget_keep_tds` (budget
   scales carries and yards only) implements it; participation, by contrast, is not
   the problem (undoing it leaves the top-36 TD bias at -0.187).
3. Bins by projected TD show the remaining under-projection in the mid octiles
   (0.19 -> 0.25) with the top octile now slightly over (0.618 -> 0.594); that shape
   is partly regression-to-the-mean from sorting on a noisy projection, not bias.

**Harness:** `v2_xtd_rush_outside_zone` alone: `.sweeps/harness_xtd_rush_outside_2022-2025_wk3-17.log`;
the pair: `.sweeps/harness_xtd_zone_keep_tds_2022-2025_wk3-17.log`. Results below.

**Harness v2, `v2_xtd_rush_outside_zone` alone** (2022-2025 wk3-17, replay flags,
defaults incl. the rush-yards flag): **SHIP-ELIGIBLE**, bias growth -0.037.

| scope | RMSE | pairwise | bias |
|---|---|---|---|
| START-ALL | 7.683 -> 7.681 (-0.003, CI [-0.005, -0.001]) | 0.000 | -0.403 -> -0.366 |
| START-RB | 7.711 -> 7.705 (-0.006, CI [-0.011, -0.001]) | 0.000 | -0.584 -> -0.473 |
| START-QB | 7.467 -> 7.467 (0.000) | -0.001 | -0.160 -> -0.132 |
| START-WR / TE | -0.001 / -0.001 (n.s.) | 0 | unchanged |
| ALL | 6.227 -> 6.225 (-0.001, CI [-0.003, -0.001]) | 0.000 | -0.396 -> -0.376 |

Both RB and all-starter RMSE improvements are significant (CI excludes 0), bias moves
toward zero at every scope that moves, QB TDs included (the shared rush zone covers
QBs). **Status: SHIPPED into DEFAULT_FEATURES 2026-10-01** under the win bar fixed in
advance (the user is away until 6 AM and asked for no permission requests). The pair
test with `v2_rb_carry_budget_keep_tds` is running against the pre-ship defaults
(`.sweeps/harness_xtd_zone_keep_tds_2022-2025_wk3-17.log`); its result relative to
this run says whether keep_tds adds anything.

## 2026-10-01 - Calibration v5: all-rows re-fit (QB, RB, WR applied; TE kept)

Dump: `fit_seasonal_calibration.py --mode dump --all-rows --extra-features
v2_rb_carry_budget_keep_tds` (2021-2025 wk1-18; DEFAULT_FEATURES minus calibration, replay
ON, 38,717 live player-weeks, 72.1% with a box score, no-box-score rows scored 0, top-N over
all live rows), then `--mode emit`. Logs: `.sweeps/calibration_allrows_*.log`.

Held-out startable MAE / signed bias (pred - actual), v4 lines (shipped) vs the v5 refit
(fit on the first years, scored on the last; WR/TE use the shipped 2-bucket scheme):

| pos | fit 21-23 / test 24-25 | fit 21-24 / test 25 | fit 22-25 / test 21 |
|---|---|---|---|
| QB shipped -> refit | 6.616/+0.52 -> 6.597/+0.11 | 6.723/+0.70 -> 6.711/+0.37 | 6.612/+1.67 -> 6.569/+1.60 |
| RB shipped -> refit | 5.993/+0.30 -> 5.955/+0.06 | 5.977/+0.18 -> 5.931/-0.07 | 6.569/+0.81 -> 6.553/+0.68 |
| WR shipped -> refit | 6.308/+0.30 -> 6.259/-0.23 | 6.115/+0.70 -> 6.043/+0.24 | 6.602/+0.90 -> 6.523/+0.52 |
| TE shipped -> refit | 5.277/-0.40 -> 5.298/-0.77 | 5.188/-0.45 -> 5.183/-0.72 | 5.418/+0.01 -> 5.408/-0.14 |

Rule (same START-MAE criterion v4 shipped on): apply a position only if it improves in every
split. QB, RB, WR improve in all three; TE is a wash (one split worse, bias more negative)
and keeps its v4 lines. Applied: QB (0.873, 1.543), RB (0.951, 0.269), WR single (0.974,
0.219), WR cold (0.927, 0.583), WR rest (0.989, 0.120). The v4 lines OVER-project on the
corrected pool (2025: QB +0.70, RB +0.18, WR +0.64); the earlier played-only refit
(entry 2026-09-30) would have gone the other way (RB intercept up) because of the pool
artifact. The big intercept drop (RB 1.030 -> 0.269) is the old lift on low projections
no longer being needed once phantom depth, carry inflation and the RB level errors are fixed.

**Harness v2, `v2_rb_carry_budget_keep_tds`** (2022-2025 wk3-17, replay flags; run in the
same invocation as the zone flag, so both were scored against the defaults BEFORE the zone
flag shipped; the zone block reproduced the earlier standalone run to the digit):
**INCONCLUSIVE**, bias growth -0.043.

| scope | RMSE | pairwise | bias |
|---|---|---|---|
| START-ALL | 7.685 -> 7.681 (-0.004, CI [-0.008, +0.000]) | 0.000 | -0.401 -> -0.358 |
| START-RB | 7.718 -> 7.707 (-0.012, CI [-0.026, +0.003]) | 0.000 | -0.588 -> -0.440 |
| ALL | 6.227 -> 6.225 (-0.002, CI [-0.004, +0.000]) | 0.000 | -0.396 -> -0.374 |
| START-QB / WR / TE | unchanged (RB-only change) | | |

It meets the win bar fixed in advance (START-ALL RMSE not worse, START-RB RMSE improving,
bias toward zero, growth under the cap, board TD shortfall materially smaller: top-36 RB TD
points bias -0.19 -> -0.03). The RB RMSE gain is twice the zone flag's; the two act on
different things (zone raises the expected TD level, keep_tds stops the budget removing it)
and the what-if on real boards leaves RB TDs at x0.95 of actual after both, so no
overshoot. **Status: SHIPPED into DEFAULT_FEATURES 2026-10-01.** The stacked effect of the
two (zone already in the defaults, keep_tds added on top) is not yet measured end-to-end:
a harness run on the final defaults is the follow-up (`--add v2_rb_carry_budget_keep_tds`
against defaults that already include the zone).

## 2026-10-01 - Stacked check on the final defaults; calibration v5 vs the harness (OPEN)

`--flags v2_rb_carry_budget_keep_tds` (ablate it from the final defaults: zone, keep_tds
and calibration v5 all on), 2022-2025 wk3-17, replay flags: **removing keep_tds hurts**,
so it stays: START-ALL RMSE 7.700 -> 7.705 (+0.005, CI [+0.001, +0.010]), START-RB
7.724 -> 7.740 (+0.016, CI [0.000, +0.032]), ALL 6.306 -> 6.309 (+0.003, CI [+0.001,
+0.005]); START-RB bias -0.528 -> -0.689. keep_tds is confirmed on top of the zone flag.

**Open problem: calibration v5 worsens the harness's played-only metrics.** The base arm
of that run (v5 lines) against the base arms of the earlier runs (v4 lines, same
flags otherwise) is:

| | v4 lines (zone harness base) | v5 lines (this run, base) |
|---|---|---|
| ALL RMSE / bias | 6.227 / -0.396 | 6.306 / -0.835 |
| START-ALL RMSE / bias | 7.683 / -0.403 | 7.700 / -0.643 |
| START-QB RMSE / bias | 7.467 / -0.160 | 7.492 / -0.446 |
| START-RB RMSE / bias | 7.711 / -0.584 | 7.724 / -0.528 |
| START-WR RMSE / bias | 7.932 / -0.273 | 7.955 / -0.798 |
| START-TE (lines unchanged) | 6.685 / -0.680 | 6.670 / -0.684 |

(Pairwise accuracy unchanged everywhere; the earlier base arm did not yet have keep_tds,
which only helps the RB row.) So v5 costs about +0.02 START RMSE at QB/WR and +0.08 on ALL
in the metric this project gates changes on.

Why the two analyses disagree: the harness scores only players who have a box score
(E[actual | played]); the all-rows dump scores a listed live player who did not play as 0
(E[actual including an unforeseen scratch]). On the startable pool about 3% do not play,
which is worth about +0.4 signed bias, so the v4 lines look high on all rows (+0.18 to
+0.70) and low on played rows (-0.37). v5 targets the second quantity, and the
participation flags (which discount by P(play)) are themselves not E[. | played] flags,
so the harness cannot see their benefit either. Neither is wrong; they answer different
questions, and v5 was applied under a criterion (all-rows START-MAE) I chose on my own
authority while the user was away. The harness is the project's standing gate and it says
v5 is worse. **Recommendation: revert the QB/RB/WR lines to v4 until this is decided**,
keeping the all-rows dump tooling; a defensible alternative is lines fit to E[actual |
played] on the corrected pool (played rows only, pool defined over all rows).

**Decision 2026-10-01 (user): keep calibration v4.** The QB/RB/WR lines are back to the v4
values (QB 0.738/4.154, RB 0.907/1.030, WR 0.933/1.105, WR cold 0.863/1.292, rest
0.969/0.990; TE was never changed). The v5 values and write-up stay in the source comment
and the 2026-10-01 entries above as a record, and `fit_seasonal_calibration.py --all-rows`
stays as tooling. Not done: a played-only re-fit on the corrected pool (lines fit to E[actual |
played], pool defined over all rows), which would be the version consistent with the harness.

## 2026-10-05 - `v2_qb1_returning_starter` SHIPPED; QB1 overrides are now dated

**The defect.** The in-season QB1 rule reads the most recent full-snap starter, so a regular
starter who missed games and is back stays behind the fill-in who played last (2026 wk3: SEA
Darnold, MIN, ATL). The live review (`scripts/review_live_season.py`, 2026 wk1-4) had QB1 wrong
in 9 of 124 team-weeks.

**Rule.** A team's established starter (>=65% of last year's team QB snaps, or a full-snap
starter of week 1) whose most recent missed game was a listed-out one (injury report or reserve
list, any completed week; FantasyPros file included) and who is not listed out for the target
week is QB1 again. Healthy-but-benched starters are not restored, a fill-in who got hurt is not
restored over the current starter, and a QB1 override naming a player listed out this week is
skipped for that week (a fill-in override set during the starter's injury gives way when he
returns; both cases raise a warning). `_returning_qb_starters`, `qb1_returning_inputs`.

**Resolver check** (`scripts/diag_qb1_resolution.py`, 2022-2025 wk3-17, no overrides): correct
starter picked 1476 (82.5%) -> 1487 (83.1%), wrong 126 -> 125, unresolved 188 -> 178. 38 picks
changed: 23 fixed, 12 broken, 3 wrong either way. Remaining losses are mostly the starter's
first healthy week where the team waited (Dak 2022 wk6, Mac Jones wk6, Tannehill wk10).

**Harness v2** (2022-2025 wk3-17, replay flags, add mode): **INCONCLUSIVE, no harm anywhere**,
bias growth -0.021.

| scope | RMSE | pairwise | bias |
|---|---|---|---|
| START-QB | 7.575 -> 7.500 (-0.076, CI [-0.177, +0.030]) | 0.609 -> 0.609 | -0.263 -> -0.141 |
| START-ALL | 7.697 -> 7.683 (-0.014, CI [-0.033, +0.004]) | 0.645 -> 0.645 | -0.342 -> -0.321 |
| ALL | 6.223 -> 6.216 (-0.007, CI [-0.017, +0.005]) | 0.754 -> 0.754 | -0.353 -> -0.342 |
| START-RB / WR / TE | -0.004 / 0.000 / -0.002 (n.s.) | unchanged | unchanged |

**Shipped into DEFAULT_FEATURES** on the bar fixed in advance (bias growth under the 0.3 cap,
START-QB and START-ALL not worse), at the user's request to do the QB fix. One line removes it.

**A live-only trap, fixed before shipping.** The rule reads "out last week, not listed out
now" as "back". On a week-5 board built before that week's report was pulled, nobody is listed
out, and the flag restored five injured starters over the user's overrides (CHI Williams, WAS
Daniels - "likely to miss multiple weeks", NYG Dart, TB Mayfield, ATL Rush). A replay always has a
report, so the backtest could not see it. `qb1_returning_gate` runs the rule only when the target
week's availability profiles are non-empty, and otherwise adds a warning saying why. Live
week-5 board after the gate: no QB1 changes. Expect flips once the report is pulled; each carries
a warning.

**Dated overrides.** `data/qb1_overrides.csv` gained optional `from_week` / `through_week`
(blank = open), so a mid-season change no longer rewrites weeks already played; the Depth Charts
save/clear writes the upcoming week. The legacy three-column file still reads as season-long.
The shipped file was rewritten from git history with the windows. Tests:
`tests/test_qb1_overrides_and_returning.py` (13).

## 2026-10-05 - TE room audit: yards per target is fine, the target split is not a cheap fix, TDs are short; `v2_pass_capacity_keep_tds` (SHIPPED 2026-10-06)

**Trigger.** Live 2026 wk1-4 review: TE yards/target 8.13 projected vs 7.33, TD/target 0.055 vs
0.069, v4 calibration lowering startable TEs by 0.95. Four weeks is noise-sized, so this was
re-run on 28 boards, 2022-2025 wk 4,6,...,16 (`scripts/diag_receiver_audit.py`,
`scripts/analyze_te_room.py`, DEFAULT_FEATURES + injury and reserve replay, 8,670 live WR/TE
rows, no-box-score rows kept at 0). Logs `.sweeps/te_room_analysis.log`.

1. **Yards per target is not over-projected.** Played TEs 7.46 projected vs 7.67 actual (TE1
   7.64 vs 7.94, catch rate 71.3% vs 71.3%). The live 8.13 vs 7.33 does not repeat.
2. **Targets: room total right (7.02 vs 6.94), split slightly flat.** Clean rooms TE1 4.19 vs
   4.55 (-0.35), TE2 1.78 vs 1.55 (+0.23), TE3+ 0.66 vs 0.53 (+0.13). Pre-capacity claims run
   +4% / +32% / +43% over actual for TE1/2/3+; the uniform capacity trim (x0.88) fixes the room
   total and leaves TE1 short, depth long. Tried on board arithmetic (WR/TE slice re-fit to the
   same budget, baseline reproduces the boards to 0.009): TE participation strength 0.75 / 1.0
   (TE2/3 over-projection goes to +0.05 / 0.00, but the freed volume lands on WRs, TE1 gets
   -0.35 -> -0.40 and START-TE RMSE rises 0.02-0.06), WR+TE strength up together, and a
   within-room tilt (shares^1.1-1.3; TE RMSE -0.009, START-TE RMSE +0.01, year-inconsistent).
   None improves RMSE consistently, so alpha stays 0.5 and nothing was built.
3. **Receiving TDs are the real miss, for WR as well.** Projected vs actual receiving TDs on
   these boards: TE 247 vs 300 (z +3.0, short in all four years), WR 669 vs 749 (z +2.9, short in
   all four). TD/target projected 0.041-0.044 against league 0.051 (TE) and 0.048 (WR) over
   2022-2025. The 2021-2025 all-rows calibration dump agrees: receiving TD projected/actual TE
   0.92 / 0.85 / 0.90 / 0.79 / 0.70, WR 0.93 / 1.03 / 0.90 / 0.82 / 0.94. By channel TE1's
   -0.83 points bias is receptions -0.21, receiving yards -0.31, TDs -0.29 (WR1 -0.79: -0.21 /
   -0.30 / -0.28).
4. **Where they go.** TE1 TD rate: blended 0.227 (already 7% under actual 0.245) -> 0.216 after
   participation/pace/matchup -> capacity trim -0.029 (-13.6%) -> 0.197. The capacity pass scales
   receiving TDs by the same factor as targets - the defect already fixed for RB rush TDs
   (2026-09-30, `v2_rb_carry_budget_keep_tds`): a TD projection is red-zone opportunity, the trim
   removes depth-tail phantom targets, and the TDs it takes back come mostly from the top of the room.

**Candidate: `v2_pass_capacity_keep_tds`** (modifier of `v2_pass_capacity`): the pass-capacity fit
scales targets, receptions and receiving yards, and leaves receiving TDs at their pre-budget value.
Board arithmetic over all 28 boards: TE TD ratio 0.82 -> 0.95, WR 0.89 -> 1.02; START-TE (top 12
by projection, all rows) bias -0.51 -> -0.17, RMSE 6.765 -> 6.685; START-WR bias -0.50 -> -0.18,
RMSE 8.633 -> 8.583; consistent in all four years (TE 0.78/0.93/0.82/0.78 -> 0.91/1.06/0.94/0.90).
Real pipeline, 4 boards (2022 w4, 2023-2025 w12): targets, receptions and yards bit-identical, TE
TDs 36.4 -> 41.6 (offline prediction 41.5; actual 39), WR 94.9 -> 108.7 (prediction 107.6; actual 92 -
a small sample that happened to start near actual), no TD above receptions. Tests: allocator
(`keep_tds` leaves TDs in over- and under-budget rooms) and a build-level test
(`test_pass_capacity_keep_tds_...`).

**Harness v2** (2022-2025 wk3-17, replay flags, add mode, defaults without the QB flag; log
`.sweeps/harness_pass_capacity_keep_tds_2022-2025_wk3-17.log`): **SHIP-ELIGIBLE**, bias growth -0.153,
no scope worse, 45 of 60 weeks better.

| scope | RMSE | pairwise | bias |
|---|---|---|---|
| START-ALL | 7.667 -> 7.652 (-0.015, CI [-0.023, -0.007]) | 0.646 -> 0.647 (+0.001) | -0.324 -> -0.171 |
| START-TE | 6.681 -> 6.659 (-0.022, CI [-0.039, -0.005]) | 0.600 -> 0.604 (+0.004, CI [+0.001, +0.008]) | -0.720 -> -0.509 |
| START-WR | 7.914 -> 7.897 (-0.018, CI [-0.034, +0.001]) | 0.612 -> 0.614 (+0.002) | -0.272 -> -0.004 |
| START-RB | 7.699 -> 7.686 (-0.013, CI [-0.020, -0.006]) | 0.649 -> 0.650 (+0.001) | -0.319 -> -0.265 |
| ALL | 6.223 -> 6.213 (-0.011, CI [-0.015, -0.006]) | 0.754 -> 0.754 | -0.353 -> -0.259 |
| START-QB | unchanged | | |

WR/TE MAE (secondary) is flat to +0.017 on WR: the same mean-consistent-not-median pattern as the other TD
fixes. **SHIPPED into DEFAULT_FEATURES 2026-10-06** on the win bar fixed in advance (bias growth under 0.3,
START-ALL RMSE not worse, START-TE / START-WR RMSE or bias improving, no position worse). It moves TE/WR
TDs, so it is a calibration input: the lines are re-checked on a fresh dump built on the final defaults.

**Calibration tooling.** `fit_seasonal_calibration.py --mode emit --played-only` fits and scores on
rows with a box score only while the startable pool is still taken over all live rows (the harness's
definition). On the existing all-rows dump (2021-2025, built 2026-10-01) the shipped v4 lines are
already close to unbiased played-only on the 2025 hold-out (QB +0.08, RB -0.01, WR +0.19) and a
refit changes RMSE by <=0.01 (QB 8.013 -> 8.020, RB 7.685 -> 7.686, WR 7.508 -> 7.507); only TE's
two-bucket refit moves anything (RMSE 6.909 -> 6.851, bias -0.74 unchanged). The refit decision
waits for the final default set (keep_tds moves TE/WR TDs).

## 2026-10-05 - Def Rank column (and the dialog's "toughest matchup" line) now blend last season in

Display only; no projection reads `defense_matchup`, so no model flag and no backtest.

**What it was.** For each (position, opponent), `defense_stat_rank` took the defense's mean
fantasy points allowed per game to that position from THIS season's completed games and ranked
the 32 teams; last season was used only as a fallback while zero current games existed. A
four-game sample therefore read as the whole truth (2026 wk5 WR: HOU "softest" at 44.6 pts/game).
Raw points allowed - not adjusted for the quality of the offenses faced.

**What it is now (user request: full scope, blended with the previous season).**
`blended_defense_stat_table`: value = a * this season + (1 - a) * last season, a = games /
(games + `DEFENSE_PRIOR_GAMES`) = games / (games + 12), the weighting the model's own defense
matchup multiplier uses (`blend_defense_prior`). About 25% this season after four games, 50% after
twelve; a defense with no games yet reads as last season alone, one with no prior season as this
season alone. One groupby per position instead of one per opponent. The dialog's source line now
reads e.g. "2026 through Week 4 (4 games, 25%) blended with 2025 full season (75%)", the header
tooltip and the table caption say the same.

**Effect, 2026 wk5 WR:** HOU 44.6 current / 26.1 prior -> 30.7 blended, rank 1 -> 18 (of 32); CHI
28 -> 12; CLE 7 -> 22; BUF 4 -> 19; PHI 10 -> 23; PIT 21 -> 8. Not changed: opponent adjustment
(raw points allowed), the weight constant, the coaching-change shortened prior the backtest uses.
Tests: `test_blended_defense_table_*` (2), `test_v2_defense_matchup_blends_this_season_with_last_...`
(the cold-start test still passes unchanged).

## 2026-10-05 - Pace multiplier audit (ATL players vs NO, x0.997): working as built, and the signal is weak

`scripts/diag_pace_signal.py`, log `.sweeps/diag_pace_signal.log`. No change made.

**How it is built.** `pace_mult` for a player = the OPPOSING DEFENSE's plays-faced per game
(`load_team_pace` `def_pace`: plays the offenses that played it ran) over the league mean, clipped to
0.85-1.15, then shrunk toward 1 by `games / (games + PACE_PRIOR_GAMES=12)` of that defense's games.

**ATL @ NO, week 5 board (3 games each).** NO's OFFENSE runs 69.9 plays a game, #2 in the league
(league mean 61.4). But the multiplier reads NO's DEFENSE: 60.5 plays faced, rank 20, below the 61.3 mean
-> 0.987 -> shrink 3/(3+12) = 0.20 -> x0.997. A team that runs a lot of plays holds the ball, so the
opponent gets no more; and even a +15% defense would give only x1.03 now, x1.075 after twelve games, x1.088
after a full season.

**Does the signal predict plays?** 4,956 team-games, 2016-2025: the opposing defense's plays-faced
explains 0.4% of a game's play count (sd 8.7); the opponent's OWN tempo has a coefficient of +0.02-0.15
(n.s.); the team's own to-date tempo carries only ~0.37 into the next game. Out of sample (fit 2016-21,
test 2022-25, n=1,918), RMSE of plays per team-game: own to-date mean 8.499, the model's pace multiplier
8.561 (slightly worse; worse early and late), a flat 0.16 coefficient on the opposing defense 8.108 (mostly
from regressing own pace toward the league mean). The fitted coefficient on the opposing defense is
0.13-0.23 at every point in the season while the model's shrink weight rises 0.20 -> 0.56, so it
over-reacts late and is about right early - on a signal worth under 0.3 points at one standard deviation.

**Open question tested next.** Own tempo regresses to the mean (0.37 persistence) but the model's per-game
volume rates carry it in full: on 187 clean-room board team-games the fast quintile is over-projected by
1.9 WR/TE targets (act/proj 0.93, slope -0.195 targets per play of tempo, se 0.114, early-season -0.34,
se 0.16): suggestive, under-powered. The overnight calibration dump now records team, opponent and
pass/rush attempts so `scripts/analyze_team_tempo.py` can test this on 5 seasons of team-games.


## 2026-10-06 - Calibration re-check on the final defaults (QB1 returning starter + pass-capacity keep_tds): v4 lines KEPT

Both flags shipped since the last fit (`v2_qb1_returning_starter` is not a calibration input in effect;
`v2_pass_capacity_keep_tds` moves WR/TE TDs). Fresh dump on the final defaults:
`fit_seasonal_calibration.py --mode dump --all-rows` -> `.sweeps/seasonal_calibration_allrows_v6.csv`
(2021-2025 wk1-18, 38,719 live player-weeks, 27,914 with a box score; it now also records team, opponent
and pass/rush attempts).

The harness-consistent criterion, as the 2026-10-01 entry asked for: lines fit and scored on rows with a
box score only, the startable pool still taken over ALL live rows (`--played-only`;
`scripts/eval_calibration_lines.py` scores lines exactly the way harness v2 does from the dump, which is
the harness base-arm board, so no two-hour rerun is needed to compare lines).

| split (shipped v4 vs refit, START pools, played rows) | QB dRMSE | RB | WR | TE |
|---|---|---|---|---|
| fit 21-23 / test 24-25 | +0.007 | +0.002 | +0.024 | +0.063 |
| fit 21-24 / test 25 | +0.008 | +0.001 | -0.003 | +0.027 |
| fit 22-25 / test 21 | +0.019 | +0.013 | -0.026 | 0.000 |

No position improves in every split (rule: apply only if it does), and TE is worse in two. On the
harness window itself (2022-2025 wk3-17, refit on all years, so in-sample for the refit) START-ALL RMSE
is 7.696 shipped vs 7.702 refit, START-WR bias moves +0.015 -> -0.399. The v4 lines are already close to
unbiased on this criterion (2025 held out: QB +0.03, RB +0.05, WR +0.38/+0.13 refit, TE -0.57) - the
v5 all-rows lines were the wrong target and the played-only target says the shipped lines are about
where they should be. **Decision: v4 lines stay. Nothing applied.** The only line with any support is
the TE two-bucket refit on the old dump (RMSE 6.909 -> 6.851) and it does not repeat across splits here.

## 2026-10-06 - Historical pace proxy credited traded players' games to the wrong club (fixed); own-tempo candidate

**Defect (found while checking the tempo candidate; backtest-only).** `_as_of_team_game_plays` -> `as_of_team_pace`
and `as_of_team_weekly_plays`, the historical stand-ins for `load_team_pace` / `load_team_weekly_plays`, grouped
player box scores by the merged team column, which holds a player's LATEST team. A traded player's earlier
games therefore landed under his new club with his old club's opponent: phantom games (ARI "vs CIN" in a week ARI
played WAS), games per team up to 25, and the team he left missing his plays (2024 NYG lost Daniel Jones's
attempts). 2024 week 6: league mean 27.8 plays/game (real 61.0), NYG 8.1, LAC 9.6, TEN 11.0. Every historical
`pace_mult` and the defense-matchup ratio's per-game play normalisation in every backtest read this. Live boards use
the nflreadpy source and were never affected. Fix: credit each game to `_historical_game_team` (the offense that
played it). 2024 wk6 after: league mean 58.9 (real 61.0, the gap being sacks), correlation with the real source 0.93
(off) / 0.95 (def), 4-5 games per team. This is the same class as the open "traded-player end-of-season team" item.
**Consequence: harness base arms are not comparable across this date** (earlier logs: ALL RMSE 6.223, START-ALL
7.667 before; the first log after is the tempo run below). Paired A/B deltas run before it stay valid as deltas -
both arms read the same proxy - but their size could differ slightly. 710 tests pass.

**Own-tempo regression (`v2_own_tempo_regression`, CANDIDATE).** The pace audit above found the multiplier built
as intended; the lead was elsewhere: a team's own plays per game persist only ~0.37 into the next game, but
every player's per-game rate carries it in full. 2021-2025 calibration dump, team-games, actual - projected on the
team's own to-date tempo (plays/game minus league): pass attempts slope -0.209 (t -3.6), targets -0.184 (t -4.3),
rush attempts -0.036 (t -0.8, no effect). Share of the relative tempo deviation to hand back (kappa) by games
played: ~0.7 at cold start and games 2-8 (0.80/0.62 at G 2-3, 0.14/0.44 at 4-5, 0.49/0.69 at 6-8 for pass
attempts/targets), ~0 from game 9 (0.06/0.09, then -0.03/-0.15); the fast quintile is over-projected ~6% on pass
attempts (-2.1 of 34.8), the slow under ~3.6%. Rule: multiplier = 1 - kappa(G) * (own plays/game / league - 1),
kappa = 0.65 * max(0, 1 - G/10), capped at +-10%, on passing and receiving stats only; a team with under 2 games
reads last season's tempo at G = 0; a cold start reads last season's at G = 0. Fit on 2021-2023; on 2024-2025 it
cuts squared team-volume error 1.0-1.4% (pass attempts 0.9%, targets 1.4%). `own_tempo_multiplier`, `TEMPO_*`,
the popup's pace number now includes it. Tests: the multiplier (early/late/cap/no-evidence) and a build-level test
(passing and receiving volume scale, carries and scrambles do not).

**Harness v2** (2022-2025 wk3-17, replay flags, add mode, defaults now incl. the pace-proxy fix, QB1 and keep_tds
flags; log `.sweeps/harness_own_tempo_2022-2025_wk3-17.log`): **INCONCLUSIVE, no effect**, bias growth +0.012.

| scope | RMSE | pairwise | bias |
|---|---|---|---|
| START-ALL | 7.657 -> 7.658 (+0.002, CI [-0.003, +0.006]) | 0.646 -> 0.646 | -0.073 -> -0.085 |
| START-QB | 7.496 -> 7.500 (+0.004, CI [-0.010, +0.017]) | 0.608 -> 0.608 | +0.031 -> +0.016 |
| START-WR | 7.900 -> 7.899 (-0.001) | 0.616 -> 0.616 | +0.106 -> +0.094 |
| START-TE | 6.645 -> 6.650 (+0.005, CI [-0.004, +0.015]) | 0.596 -> 0.595 | -0.488 -> -0.511 |
| START-RB | 7.667 -> 7.668 (+0.001) | 0.652 -> 0.652 | -0.173 -> -0.177 |
| ALL | 6.190 -> 6.191 (+0.001, CI [-0.001, +0.004]) | 0.755 -> 0.755 | -0.179 -> -0.183 |

Weeks better 16 of 36 (START-ALL). The team-level volume error does fall (1.0-1.4% of squared error on 2024-25) but
a team's attempts are shared across several players and the per-player noise dwarfs it, so nothing shows in points.
**Not shipped; stays in MODEL_FEATURES as an unshipped candidate** (a correctness-flavoured fix with no measurable
accuracy gain does not meet the bar the user set, and START-QB / START-TE trend the wrong way). New harness
reference (defaults as of 2026-10-06, pace proxy fixed): ALL RMSE 6.190 / bias -0.179, START-ALL 7.657 / -0.073.
A direct test would score team totals, not player points; not pursued.


## 2026-10-06 - `v2_pace_alpha_cap` SHIPPED: the opponent-pace multiplier was sized about 4x too large late in the season

Follow-up to the pace audit above, at the user's direction ("implement it now" if there is an indication of how
hard to enforce it). The multiplier is 1 + alpha * (opposing defense's plays-faced / league - 1), clipped to
+-15%, alpha = defense games / (games + 12): 0.20 at 3 games, 0.56 at 17.

**Strength.** Plays minus the team's own to-date mean, on the opposing defense's plays-faced deviation
(`scripts/diag_pace_signal.py`; a check against the game total line on 3,714 team-games, 2018-2025): +0.136
(t 3.4), by games played 0.13 / 0.23 / 0.23 / 0.12 (se 0.07-0.11), i.e. no trend with games played, and +0.16
(se 0.14) at cold start on last season's numbers (n=638, 2016-2025). The signal is not the game total in
disguise: correlation with the Vegas total 0.03, and the coefficient is unchanged (+0.135, t 3.4) with the
total in the same fit. Own offense's tempo of the opponent adds nothing (+0.02 to +0.15, n.s.). Opponent
defense pace is therefore real but worth about 0.7 plays per 5 plays of deviation, ~1% of volume.

**Change.** `pace_alpha = min(games/(games+12), PACE_ALPHA_CAP = 0.15)`, in-season and cold start alike (the
cold-start 0.16 is within its se of 0.15; the existing cold-start regression still applies on top). Reached at
game 2, so effectively constant. The defense-matchup ratio stays pace-normalised, so the multiplier remains the
only place opponent pace enters.

**Direct test, plays per team-game, own to-date mean scaled by the multiplier, 4,640 team-games 2016-2025
(nflreadpy team stats, unaffected by the proxy bug):**

| weight | all | 2022-2025 | 9+ games |
|---|---|---|---|
| no multiplier | 8.549 | 8.499 | 8.143 |
| current G/(G+12) | 8.568 | 8.561 | 8.172 |
| capped 0.10 | 8.538 | 8.504 | 8.131 |
| **capped 0.15** | **8.537** | 8.511 | **8.128** |
| capped 0.20 | 8.539 | 8.518 | 8.128 |

So the current weight predicted plays WORSE than no multiplier at all; capped at 0.10-0.20 it beats both overall
and late in the season, and the exact value is not delicate. On 2022-2025 alone no multiplier is still marginally
best (8.499 vs 8.511): the signal is that small.

**Harness v2, shortened** (2025 wk9-17 only: a full four-season run is ~2h15m, about 6 min of any run is startup
and each week ~2.3 min; log `.sweeps/harness_pace_alpha_cap_2025_wk9-17.log`): **INCONCLUSIVE, no harm**,
bias growth -0.005. START-ALL RMSE 7.667 -> 7.666 (-0.001, CI [-0.014, +0.010]); START-RB -0.009, START-WR
-0.006, START-QB +0.013, START-TE +0.010, all CIs span 0; pairwise unchanged. Underpowered by design: it checks
that nothing broke, the mechanism check is the direct test above. **Shipped into DEFAULT_FEATURES.** Volume moves
by at most ~2% (late-season teams at the clip), so calibration is unaffected in practice; the v4 lines stay. The
full-window harness and a pace ablation (is the multiplier worth keeping at all) are not run; both would sit
inside the harness noise.

**Full-window ablation (2022-2025 wk3-17, run afterwards, log `.sweeps/harness_pace_alpha_cap_ablate_2022-2025_wk3-17.log`):
INCONCLUSIVE, neutral.** Removing `v2_pace_alpha_cap` moves START-ALL RMSE 7.660 -> 7.659 (-0.001, CI [-0.005, +0.004]),
bias growth -0.002; START-QB -0.004, RB +0.001, WR +0.001, TE -0.002, every CI spans 0, pairwise identical to three
decimals. So at the harness's scale the cap is neither helping nor hurting, as expected for a ~2% volume change. It stays
shipped on the direct predicted-plays test above (the uncapped multiplier did worse than no multiplier on late-season
plays), not on a harness win.


## 2026-10-06 - Model audit: decomposition vs calculation, data integrity, and where the model is weakest

Requested by the user: walk the weekly model for UI bugs, check that what the projection uses is shown in the
decomposition, and find where the model struggles most. Harness runs queued behind this: the full-window pace-cap
ablation (`.sweeps/harness_pace_alpha_cap_ablate_2022-2025_wk3-17.log`, started 08:04) and `v2_season_anchor`
(`.sweeps/harness_season_anchor_2022-2025_wk3-17.log`, chained after it).

### Decomposition bugs found and fixed (UI/explanations only; no projection changed)

1. **Three shipped multipliers were applied but not shown, so the dialog's chain did not reproduce the projection.**
   The table's "Context multiplier" was script x pace x availability x environment. It omitted the participation
   multiplier (`v2_wrte_participation` / `v2_rb_participation`), the forward script factor of
   `v2_script_neutral_volume`, and weather (`v2_weather_adjustment`, which was not even recorded in the explanation).
   On 2022-2025 WR/TE audit boards the stage after the shown Context multiplier sat a median **-15%** below blended
   rate x defense x shown factors (targets: 67% of rows off by more than 5%, 50% by more than 15%; hidden
   participation x script-neutral averaged 0.88, p10 0.78). A depth receiver read ~1.0 while the real factor was 0.77.
   Fix: `_context_parts` (one helper, used by the primary table, the thin "what it's made of" table, the per-stat deep
   dive and both alignment/scheme worked-calc tables) now includes every factor; `weather_stat_multiplier` is
   recorded per stat; the table adds a Role / participation and a Weather column; captions say what each one is.
   Test: the shown factors reproduce `pre_vacancy_projection` within 1% for a starter and a depth receiver.
2. **RB carry-budget change was invisible.** `v2_rb_carry_budget` (shipped) records `carry_budget_delta` (median
   -1.8% of carries, -2.4% of rushing yards, 41-55% of RBs over 0.25) with `pass_capacity_delta` 0; the dialog never
   read it, so the stages stopped short of the final value for RB rushing. New "Carry budget Δ" column with its own
   stage in the points row.
3. **`script_status` display bug (open since 09-25): fixed.** The status is one string; `_trace_value` indexed it per
   row, so player i's caption showed the i-th CHARACTER ("Game script (s, ...)", "(r, ...)") and 'not modeled' past the
   string's length. Scalar strings are now returned whole. Test added.
4. **Stale text:** the pass-capacity room caption described a "trusted tier keeps its value, tail shares the rest"
   allocator reverted 2026-08-30; the math is one uniform factor. Rewritten (also says receiving TDs are left as
   projected since keep_tds). The capacity bullet in "What these columns mean" likewise.
5. Checked and fine: stage chain `pre_vacancy + capacity + budget + vacancy = final` closes to 0.00 on every row
   (targets and TDs, 2022-2025 boards); no row without a decomposition; every column header and the Def Rank text
   match the code.

### Data / calculation checks (`scripts/scan_board_integrity.py`)

Live 2026 week 5 (448 rows, 30 teams) and 2025 week 9 historical: no duplicates, no player on two teams, no bye-week
rows, no non-finite or negative stats, receptions <= targets, TDs <= opportunities, QB volume 22-40 attempts,
targets/attempt 0.94-0.97, no Out player with projected points. Findings:
- **13 healthy QBs with a raw projection of exactly 0 displayed 4.15 pts** (the QB calibration intercept) - fixed with
  `v2_uncalibrate_zero_rows` (SHIPPED; the existing sidelined guard now also covers zero-volume rows; backtest-invisible
  because a zero row is never in a startable pool).
- **ATL and MIN had no QB resolved in 2025 week 9 (zero pass attempts)**: the in-season resolver leaves ~10% of
  team-weeks unresolved (188 of 1,790 in the 2022-2025 diag). Live, the board surfaces them for a manual pick, so this
  is a lead (a ranked fallback guess might beat zero), not a bug.

### TD projections are over-dispersed, but compressing them does not help points (`scripts/eval_td_calibration.py`)
By projected level, actual/projected TDs, 2021-2025 wk3+, all live rows: QB rush 2.84 / 0.90 / 0.90 / 0.91 / 0.80 from
the lowest to the highest bin; RB rush 1.68 -> 0.81; WR rec 1.53 -> 0.80; TE rec 1.76 -> 0.80. Regressions of actual on
projected TDs: slope 0.70-0.77 (QB pass 0.54). Replacing each TD count with its fitted line and re-running the shipped
points lines: START-ALL RMSE moves -0.022 / -0.013 / -0.006 held out (shipped lines) but TE is worse in every split
(+0.002 to +0.012) and the harness window is -0.001; with lines refit it is +0.016 / -0.005 / -0.020. Not built: the
points lines already compress most of this and TD counts are too noisy for a stat-level line to add accuracy.

### Where the model is weakest (`scripts/analyze_model_weak_spots.py`, 2022-2025 wk3-17 startable pool, played rows)
- **On level it is at the ceiling.** RMSE within 0-2% of an oracle that knows each player's whole-season average
  excluding the game (QB 7.53 vs 7.64, RB 7.82 vs 7.77, WR 7.97 vs 7.82, TE 6.85 vs 6.84). Weekly points are mostly
  noise: sd of actual 7.1-8.5, and the boom/bust tails (actual > 2x or < 0.25x projection, 14% of games) are 51% of
  squared error. Every signed bias here (largest +0.68 top-12 WR, -0.86 TE 11-20) is worth <0.5% RMSE.
- **Skill over naive averages is small**: 3-6% RMSE vs the player's to-date mean, ~10% vs last-3 mean; weakest WR
  ranks 31-55 (0.5%) and WR team #3+ (negative, bias +1.1), WR late season (0.2%), TE rank 1-4 (1.3%). Pairwise accuracy
  inside mid tiers is a coin flip (QB 7-12 0.50, WR 13-30 0.52, TE 0.52-0.53).
- **The one clean inefficiency**: the model's departure from a player's own to-date mean (known pre-game) carries real
  signal (corr 0.27-0.36) but is too large for WR (slope 0.72, se 0.044) and RB (0.76, 0.041), TE 0.83, QB 0.95; right
  at weeks 3-6, 0.5-0.7 from week 7 (WR wk7-11 0.47). The calibration lines shrink toward the pool mean, not the
  player's own. `scripts/eval_season_anchor.py`: final = mean + s*(calibrated - mean), s fit per position (RB 0.75,
  WR 0.69, TE 0.84, QB ~0.98 left alone) improved held-out START RMSE in all six year splits (ALL mean -0.027,
  range -0.004 to -0.054; WR -0.050 and TE -0.007 in every split, pairwise +0.009 for WR; RB 5/6, QB none) and on the
  harness window 7.696 -> 7.657 (in-sample). A phase-by-phase s was unstable across fits (WR wk7-11 0.30-0.48) and
  is not used. Built as `v2_season_anchor` (CANDIDATE; points total only, eligible: RB/WR/TE, 2+ games, not sidelined,
  non-zero; dialog shows "Season anchor: a -> b").

### `v2_season_anchor` SHIPPED 2026-10-06 (pre-set bar met; the harness's own verdict is INCONCLUSIVE)
Harness v2, 2022-2025 wk3-17 (`.sweeps/harness_season_anchor_2022-2025_wk3-17.log`), candidate arm vs shipped
DEFAULT_FEATURES (both arms with injury + reserve replay), played-only START pools:

| scope | RMSE base -> anchor | CI | bias | pairwise |
|---|---|---|---|---|
| START-ALL | 7.642 -> 7.631 (-0.012) | [-0.030, +0.007] | -0.081 -> -0.016 | +0.001 |
| START-WR | 7.862 -> 7.844 (-0.018) | [-0.054, +0.019] | +0.102 -> +0.213 | +0.003 |
| START-RB | 7.618 -> 7.605 (-0.012) | [-0.046, +0.019] | -0.159 -> -0.096 | -0.000 |
| START-TE | 6.635 -> 6.634 (-0.001) | [-0.019, +0.018] | -0.487 -> -0.474 | -0.002 |
| START-QB | unchanged (not anchored) | | | |

Bias growth -0.064 (cap 0.3); weeks better 33-27 START-ALL, 36-24 ALL; no position worse. Holm-adjusted p = 1.0 for
every position, so by the harness's own rule this is "no significant effect"; the effect is ~0.15% of RMSE.
**Why it ships anyway:** the bar written down before the run (bias growth < 0.3, START-ALL RMSE not worse, WR/RB/TE
improving or flat, no position worse) is met; the mechanism is a direct measurement (WR slope 0.72 +/- 0.04, RB 0.76 +/-
0.04 of the model's departure from the player's own to-date mean), and the held-out check beat the shipped lines in all
six year-splits (mean -0.027 ALL) with only three fitted numbers, so over-fit risk is minimal; and the user's standing
instruction is that obvious systematic over-reach gets removed rather than waiting for significance. The harness arm is
in-sample for `s` (fit on 2021-2025), which is why the held-out splits carry the weight. START-WR bias moved +0.10 ->
+0.21 (within the 0.3 cap; the pull toward each WR's own average lifts the low projections more than it lowers the high
ones). Live week-5 2026 board: 315 of 448 rows move (RB 89, WR 147, TE 79; QB none), mean |change| 0.33 / 0.47 / 0.21
pts, largest +2.6 (Nico Collins) / -2.1; every anchored row has availability 1.0, nothing non-finite. **To undo it:
remove `'v2_season_anchor'` from DEFAULT_FEATURES.** Calibration v4 lines are unchanged. Not done: a per-phase `s`
(unstable across fits) and a QB anchor (s ~ 0.98, nothing to gain).
- Leakage trap noted: an "own season level" benchmark built from the model's OWN future projections contains this
  game's result and gave a misleading ~0 week-specific signal; the pre-game to-date mean is the clean comparison.


## 2026-10-06 - Week-5 pre-slate check: model vs the posted lines, bug scan, one fix, one candidate, one reject

Requested by the user before they start using the week-5 board: walk the model, test projections against the early
sportsbook lines, bug-test, and say whether there is an obvious path to improve. Market and FantasyPros are
BENCHMARKS only here (no blend).

**Team scoring vs the game lines** (week-5 spreads/totals posted for all 15 games; `scripts` inline, scratch). Model
team offensive TDs (pass TDs + rush TDs) against the market-implied points: correlation 0.81, slope 0.148 TD per implied
point (7 points per TD would be 0.145) - the board is on the market's scale. Outliers, model implied points minus
market: MIN -6.7, ATL -5.4, NYJ -5.0, MIA -3.7, DEN -3.5 low; BAL +3.9, SF +2.5, PHI +2.5, CLE +2.2 high. The low ones
are teams whose QB has a small current-season TD sample (Murray 2 games at 0.41 TD/game vs a 1.24 prior, Penix 1,
Willis 4).
**Historical check of that gap** (2021-2025 wk3-17, 2,096 team-weeks from `seasonal_calibration_allrows_v6.csv` and the
nflverse closing lines): predicting a team's actual offensive TDs, the model's team TD sum has RMSE 1.360 and slope
0.53 (about 2x over-dispersed, in every phase: wk3-6 0.57, wk7-11 0.45, wk12-17 0.57); the market-implied total has RMSE
1.315, and adding the model to the market improves nothing (1.315). Same for total yards (85.4 vs 81.6) and passing yards.
So the model's team-level scoring read carries no information beyond the market's, and its spread is too wide - it is
the over-dispersion already known from the TD audit, seen at team level. NOT acted on by blending (rejected by the user).

**Player level, week-5 props (posted 2026-10-06, Underdog/PrizePicks/DraftKings/Pinnacle, scored to PPR points).** On the
111 players with coverage >= 0.9: correlation 0.90 (QB 0.81, RB 0.89, WR 0.88, TE 0.90), mean model-minus-market -0.3
points, mean absolute gap 1.75. Largest gaps are role calls, not data errors: Kamara (NO, 2 games after an absence) 5.5 vs
13.3, Love (ARI) 9.8 vs 16.5, Braelon Allen (NYJ) 6.2 vs 11.8, Addison (MIN) 8.4 vs 13.9; above market: Lamb 24.1 vs 17.5,
Coleman (BUF) 10.1 vs 4.8, Kyren Williams 21.1 vs 15.7. Weeks 3-4 live ledger (`.sweeps/live_review_2026.log`): model RMSE
6.30 vs market 6.49 vs FantasyPros 6.84 on the same 572 player-weeks, and when they disagree by 2+ points the model is
closer about half the time (44-55% by gap bin) - no player-level edge for the market to claim.

**Bugs found**
1. **Stale market lines on the new week's board and in the ledger (FIXED).** The week-5 ledger file built Monday evening
   carried week-4's props as its market benchmark: `Mkt Market Pts` identical for 342 of 342 players vs the week-4 file.
   `is_stale` only compares against today's posting anchor, so a Saturday pull stays "fresh" until Tuesday 15:00 UTC.
   New `data.odds_weekly.snapshot_is_for_week(fetched_at, year, week)` (pulled after the Tuesday anchor preceding the
   week's first game); the Market props tab now shows a warning and returns no market for a snapshot from an earlier
   slate, so neither the board nor the ledger gets last week's numbers. Tests added. The existing wk05 ledger file keeps
   its stale market columns (ledger files are never deleted); scoring uses the latest pre-kickoff board, so a rebuild
   after the Tuesday post supersedes it - do not score "market" from `2026_wk05_20261005T234357970352Z`.
2. Display/decomposition items already fixed earlier today (see the audit entry above). Board renders without exceptions
   in the QB/RB/WR/TE/FLEX views; per-position columns, Snap Share / Injury labels and emoji-only Precip confirmed.

**Efficiency over-dispersion: found, but regressing it does NOT help points (REJECTED, `scripts/eval_efficiency_shrink.py`).**
Projected yards per opportunity are too extreme at both ends: WR rows projected above 17 yards per catch project 67 yards
and get 56 (n=233), below 9 project 32 and get 38; QB projections above 8 Y/A are 11 yards high, below 6 are 13 low;
WR/TE under 5 yards per target are 11 yards low; QB TD per attempt above 0.07 is 0.56 TDs high. Shrinking projected
yards toward the position mean (`new = volume * (m + lam * (eff - m))`) with the shipped calibration lines: best lam
WR 0.8 / TE 0.8 / RB 1.0 / QB 1.0 in-sample, START RMSE -0.002 at best; held out by fit-year split the change is
WR -0.004/+0.001/-0.007/-0.005, TE +0.016/+0.007/-0.007/+0.019, ALL +0.001/+0.002/-0.004/+0.002 - not robust. The
points lines and the season anchor already absorb it. Not built.

**Candidate: `v2_qb_passing_td_k` - harness INCONCLUSIVE, left UNSHIPPED (recorded reject).** K=15 (shared 5) for QB
passing_tds: the QB's own current-season TD rate is trusted heavily after 2-4 games (K=5 puts 40-50% weight on it); the
WR/TE receiving_tds K of 30/16 was a CI-excluding-0 win for the same reason and QB passing_tds had never been swept (item 4
covered RB volume, QB RUSHING, WR/TE yardage, WR/TE TDs). Live week-5 effect: QB pass-TD sd 0.444 -> 0.391, points move up to
+-1.2. Harness v2 2022-2025 wk3-17 with injury/reserve replay
(`.sweeps/harness_qb_passing_td_k_2022-2025_wk3-17.log`): bias growth +0.004. START-QB RMSE 7.584 -> 7.574 (-0.010, CI
[-0.035, +0.014], pairwise +0.002), START-ALL 7.657 -> 7.655 (-0.002, CI [-0.006, +0.002]), every other position +-0.000,
Holm-adjusted p 0.49 for QB. It clears the no-worse bar but only just, with nothing to show for it: better in 25 of 60
weeks (worse in more weeks than it helps), QB MAE 6.039 -> 6.051, QB bias unchanged. A change that moves QB points by up to
a point for an effect indistinguishable from zero is not worth shipping; the season anchor, by contrast, improved 33 of 60
weeks and MAE. The TD over-dispersion is evidently already absorbed by the QB calibration line (slope 0.738), as the
earlier TD-compression test found. Stays in MODEL_FEATURES as a documented candidate, off by default.

**Verdict:** no obvious large path to improve the board on projection accuracy. The model is within 0-2% of an oracle
season mean (earlier audit entry), agrees with the posted player lines (r = 0.90), and beats them on the weeks scored
live. What remains is within-tier discrimination, which no variant tested so far moves beyond noise.


## 2026-10-06 (evening) - QB passing-TD blend: how much is there, and the best setting (offline sweep + candidate `v2_qb_td_blend`)

User: the `v2_qb_passing_td_k` result (START-QB -0.010, CI spanning 0) "feels close to helping", QB TDs seem to react to
a few games too quickly - find a better value or another way of using the history.

**Is the over-reaction real? Yes, and it is not only in-season.** Projected QB passing TDs regress on actual with slope
0.52-0.61 in EVERY season phase, weeks 1-2 included (2021-2025, 2,341 played QB-weeks, `scripts/eval_qb_td_shrink.py`),
and after 5 games the blend puts about 59% weight on the QB's own current-season TD rate (K=5). Murray (2 games, 0.41 TD/game
against a 1.24 prior) is at weight 0.36 and projects 0.90 TDs.

**How much is there to gain in points? Very little.** Flattening QB TDs completely (league rate x attempts) costs +0.08
START-QB RMSE; the best compression gains ~0.002-0.016 depending on how the points line is refit. The ceiling for any
change to how QB TDs are estimated is about -0.02 RMSE (0.26% of 7.59). The TD COUNT itself does improve (RMSE 1.143 ->
1.122 at best) and the projected TD spread falls ~23%.

**Method (new, exact):** `scripts/capture_qb_td_traces.py` ran the shipped model's as-of builds (DEFAULT_FEATURES + injury/
reserve replay, weeks 3-17, 2021-2025) and saved every QB's blend inputs and outputs (3,553 QB-weeks, 80 min,
`.sweeps/qb_td_traces.parquet`). Because blended = w*current + (1-w)*prior and the final TD is blended times
multipliers, any other K or prior re-scores exactly (`scripts/eval_qb_td_blend_sweep.py`; reproduces the board to
0.007 pts, and its K=15 result, -0.012, agrees with the harness's -0.010).
START-QB RMSE change vs shipped (negative = better), K down, share of the PRIOR rate regressed to the league rate across:

| K | 0 | 0.25 | 0.50 | 0.75 | 1.00 |
|---|---|---|---|---|---|
| 8 | -0.0089 | -0.0124 | -0.0124 | -0.0088 | -0.0017 |
| 12 | -0.0123 | -0.0175 | -0.0179 | -0.0136 | -0.0046 |
| 15 | -0.0124 | -0.0186 | -0.0194 | -0.0147 | -0.0045 |
| 20 | -0.0110 | -0.0186 | -0.0198 | -0.0146 | -0.0029 |
| 30 | -0.0067 | -0.0162 | -0.0181 | -0.0122 | +0.0014 |
| 70 | +0.0057 | -0.0075 | -0.0105 | -0.0036 | +0.0134 |
| 1000 | +0.0245 | +0.0073 | +0.0028 | +0.0108 | +0.0314 |

A shallow basin at K 12-20 with the prior regressed 25-50%. Both extremes are worse: a QB's own prior-season rate
(regress 1.0) and his current-season rate (K -> infinity) each carry real signal. Weekly-bootstrap CI of the best
cell -0.020 is [-0.050, +0.012]; leave-one-year-out (parameters chosen on the other four years) -0.015 mean, better in 3 of 5
held-out years. Anchoring the final TD to what his own projected passing YARDS imply at the league TD/yard rate
(`lam`) did not help (-0.006 alone, nothing added on top). K=15 with regress 0.25 is better in 4 of 5 years
(-0.0186, worst year +0.012); 0.50 is 3 of 5 for 0.001 more, so 0.25 was taken.

**`v2_qb_td_blend` SHIPPED into DEFAULT_FEATURES (51 flags), pre-set bar met, harness INCONCLUSIVE by CI.** K=15 for QB
passing_tds plus the QB's prior-season rate regressed 25% toward 1.46 TD/game (QB_PASSING_TD_PRIOR_REGRESS /
QB_PASSING_TD_LEAGUE_RATE; the traced prior is the regressed one and the dialog says so). Harness v2 2022-2025 wk3-17,
injury/reserve replay (`.sweeps/harness_qb_td_blend_2022-2025_wk3-17.log`), candidate vs shipped:

| scope | RMSE base -> blend | CI | pairwise | bias |
|---|---|---|---|---|
| START-QB | 7.481 -> 7.466 (-0.015) | [-0.042, +0.009] | +0.003 | +0.029 -> -0.016 |
| START-ALL | 7.640 -> 7.637 (-0.003) | [-0.007, +0.001] | +0.000 | -0.003 -> -0.011 |
| QB (all) | 8.391 -> 8.382 (-0.009) | [-0.026, +0.008] | +0.002 | -1.438 -> -1.446 |
| ALL | 6.258 -> 6.257 (-0.001) | [-0.004, +0.001] | +0.000 | -0.276 -> -0.277 |

RB / WR / TE move by +-0.000 (the flag touches one stat of one position). Bias growth +0.008 (cap 0.3). Better in 31 of 60
weeks on START-ALL and 34 of 60 on ALL, against 25 of 60 for K=15 alone. Holm-adjusted p 1.0, so by the harness's own rule
this is "no significant effect"; it ships because the bar written down beforehand is met, the harness agrees with the
offline sweep (-0.015 vs -0.019) on both direction and size, the mechanism is measured directly (TD slope 0.55 in every
phase; optimum K 12-20; the prior carries signal but not all of it), the TD COUNT is more accurate (RMSE 1.143 -> ~1.12) and
about a quarter less spread, and the user asked for QB TDs to stop reacting to a few games. The effect on points is
about 0.2% of RMSE - do not expect it to be visible; expect fewer wild QB TD projections. Live week 5: QB pass-TD sd 0.435 -> 0.336,
points move at most about +-1. **To undo it: remove `'v2_qb_td_blend'` from DEFAULT_FEATURES.** `v2_qb_passing_td_k` (K alone) stays
an unshipped, documented candidate; calibration lines are unchanged (the QB line barely moves under TD compression).


## 2026-10-07 - Decomposition notes cleanup, dialog scroll bug, neutral-site weather, and `v2_rb_depleted_room_fill` (CANDIDATE)

Five items from one user report (week 5 board). Three are display-only, one is a data-source bug in the weather feed, one
is a model candidate.

**1. Explanation text under the worked-calculation tables is now a dropdown.** The Context-multiplier paragraph and the
"/Game, Allowed×, Combined" paragraphs (alignment table and, for a TE, the scheme table) sit in a collapsed "What these
mean:" expander, the same pattern as the "What these columns mean" one under the main table. The alignment evidence line
("slot / non-slot ... from weekly_archive (weeks 1,2,3,4); defensive residual is neutral pending backtest") moved into
that dropdown, next to the numbers it describes. No number changed.

**2. Switching a Deep dive stat tab scrolled the dialog back to the top.** Reproduced: the frontend empties a lazily
rendered tab panel the instant its tab is clicked (`st.tabs(..., on_change="rerun")`), so the dialog momentarily shrinks
(2,058 px -> 1,287 px at a 760 px window). On a tall window the shrunken dialog fits the screen, the browser clamps the
scroll position to 0, and when the content returns nothing puts it back (1,500 px window: scrollTop 558 -> 0 -> stays 0).
On a short window the browser happens to restore it, which is why it looked intermittent. Fix: a small script
(`_DIALOG_SCROLL_KEEP_JS`, injected with `st.html(..., unsafe_allow_javascript=True)`, registered once per page) remembers
the scroll position when a tab inside the dialog is clicked and restores it once the content is tall enough again; it
stands down on any wheel/touch/key scroll and after 6 s. Verified in the browser at 1,500 px: 558 -> 0 (collapse) -> 558
(restored at ~1 s). Lazy tabs were kept (rendering every stat tab on each interaction was the slowness fixed on 09-15).

**3. The audit tab's stack of one-line notes is trimmed to what bears on the player.** Removed: the partial-game count
(each excluded game already shows "Excluded - reason" in that stat's game log); "Preseason role source: observed
current-season role" (every in-season player; printed only when the role came from elsewhere); the alignment note (moved,
above); the Availability block for a healthy player with no designation ("plays 100%, workload 100%"; the builder's own
"No current designation" is treated as empty); the vacancy lines for a teammate whose absence vacated nothing (a QB the
QB1 gate had already zeroed) or under ~1 target/carry (kept as one short line only if THIS player received some of it).
Replaced: the Point calibration and Season anchor captions by one small table "How the point total is built" (raw ->
calibrated -> season anchor, with the line used and the anchor's basis) and a "What these mean:" dropdown. Tests:
`tests/test_decomposition_notes.py`.

**4. International / neutral-site games used the nominal home team's weather.** `data/weather.py` fetched the forecast
(wind, temperature, precipitation) at `STADIUM_COORDS[home_team]`. Week 5 PHI @ JAX is played at Tottenham Hotspur Stadium
in London, so the model read a Jacksonville forecast (30.3 N). The schedule marks that game `location="Home"` with the JAX
`stadium_id`, so only the stadium NAME identifies the venue: `VENUE_COORDS` (Tottenham, Wembley, Stade de France,
Bernabeu, Munich, Frankfurt, Mexico City, Rio, Sao Paulo, Melbourne, Dublin, Canton) is matched on it first
(`game_venue`), cache keys are per venue, and the schedule's own `roof` column still decides open/closed. Week 5 now
resolves to 8.5 mph / 57.5 F / dry for London. Completed games were never affected (nflverse records their real weather).
Not changed, noted: a retractable-roof stadium whose `roof` is not posted yet (ATL, DAL, ARI for a future week) is treated
as OUTDOOR, so a hot or rainy day there gets a forecast that probably does not apply (see `docs/open_items_2026-10-07.md`).

**5. `v2_rb_depleted_room_fill` (CANDIDATE, off by default): an emptied RB room lost most of its carries and no one else was
projected.** Live case, PHI week 5: Barkley (14.9 carries/game) out on a manual override, Bigsby (1.5) out on the FantasyPros
report, Shipley (2.9) the only healthy back. Board: Shipley 4.6 carries / 4.3 pts, every other back 0. Cause: the RB vacancy
pass hands a vacated back's carries to the surviving backs by allocator share, `VACANCY_SURVIVAL` (0.80) of them, but no back
may grow past `VACANCY_MAX_GROWTH` (2x). With one small survivor the cap binds and what it cannot place is simply dropped:
10.2 of Barkley's 11.9 reusable carries were left "unfilled". (A second gap: the practice-squad backs a team would call up -
Pierce, Steele, Blue - are not on the board at all, deliberately: the 08-31 fix kept every `DEV` roster status off it.)

*What the data says* (all-rows dump, 2021-2025 wk3-17, 2,397 team-weeks; actual = every RB's carries from the weekly
stats, "board" = the backs the model had a row for):

| room carries the board projected | team-weeks | projected | actual, all RBs | actual, backs on the board | board share |
|---|---|---|---|---|---|
| <= 6 | 5 | 2.7 | 15.6 | 9.4 | 60% |
| 6-9 | 5 | 7.6 | 17.8 | 13.6 | 76% |
| 9-12 | 16 | 10.5 | 19.4 | 16.3 | 84% |
| 12-15 | 26 | 13.5 | 21.7 | 20.0 | 92% |
| 21-24 (typical) | 1,007 | 22.4 | 22.0 | 22.1 | ~100% |

A thin projected room is not a thin real room: the team still runs ~16-19 RB carries, and 8-40% of them go to backs nobody
projected (call-ups). Small samples (n = 5, 5, 16, 26), consistent direction.

*The change* (flag only): (1) what the growth cap could not place is no longer dropped - the surviving back(s) take
`DEPLETED_ROOM_SURVIVOR_ABSORB` = 80% of it by their allocator shares (cap lifted for that remainder; the 2x cap still
governs everything it could place, so a room with a real second back is bit-identical); (2) for a team with an OUT back and
at most one healthy back, the practice-squad RBs (`DEV` status, point-in-time roster read, prior-season games NOT required) are
added to the board flagged `_ps_elevation_candidate`, their baseline zeroed so they do not count toward the carry budget or
target capacity, and the remaining 20% is split equally among them as an EXPECTED value (nobody knows who is elevated), at
league per-opportunity rates (4.2 yds and 0.030 TD per carry; 0.80 catches, 6.0 yds, 0.035 TD per target). They show as
"Practice squad" in the Injury column and as recipients in the vacancy table. 80% is read off the table above (76-84% where
there are enough rooms); it is not fitted. Tests: `tests/test_rb_depleted_room_fill.py` (8).

*PHI week 5 live board* (flag off -> on): Shipley 4.6 -> 12.8 carries, 2.6 targets, 4.3 -> 7.2 pts; Pierce / Steele / Blue 0 ->
0.68 carries and 1.5 pts each; Hurts and the receivers unchanged.

*Pre-set ship bar (written before the harness run):* harness v2 (2022-2025 wk3-17, injury + reserve replay, played-only),
`--add v2_rb_depleted_room_fill`: START-ALL RMSE not worse than +0.002, START-RB and ALL not worse than +0.003, bias growth
< 0.3, no position worse. The flag fires in a small share of team-weeks (a smoke build, 2024 wk8, moved 3 players by
<= 0.19 pts and added no practice-squad rows), so the harness is expected to read "no effect"; it is a no-harm gate, and the
case for shipping rests on the mechanism (carries conserved instead of deleted) and the table above.
**Run 1 (11:25, DISCARDED - the flag was not clean).** START-ALL 7.637 -> 7.633, START-RB 7.634 -> 7.620, START-TE +0.002
(CI [+0.000, +0.004], 1 of 7 weeks better), bias growth -0.020, verdict INCONCLUSIVE. A smoke build of 2024 wk3 afterwards showed
why it cannot be used: the flag-on board had 435 rows against 447, and WR/TE projections moved on teams with no depleted room.
The point-in-time roster read for practice-squad candidates (`week <= as_of_week`) had been applied to the WHOLE placeholder
pass, so it also removed placeholder rows the default read takes from a later week's roster (a leak in the base arm, now
visible but not the flag's business). Fixed by splitting the code: `_add_missing_returning_player_rows_core` is the
original, untouched; `_add_practice_squad_candidates` runs after it and only ever ADDS rows (test: the flag-on frame starts
with exactly the flag-off rows). Re-smoked 2024 wk3: 447 -> 447 rows, six RBs moved, no WR/TE. The old log is kept as
`.sweeps/harness_rb_depleted_fill_RUN1_rowsleak_2022-2025_wk3-17.log`. Note for later: the default placeholder read in a
BACKTEST takes each player's later-week roster status; worth a look on its own (it only matters to backtests, live has no
later weeks).
**Run 2 (14:07, the clean run) - SHIPPED 2026-10-07.** Harness v2, 2022-2025 wk3-17, injury + reserve replay, played-only
(`.sweeps/harness_rb_depleted_fill_2022-2025_wk3-17.log`):

| scope | RMSE base -> flag | CI | bias | weeks better |
|---|---|---|---|---|
| START-RB | 7.635 -> 7.616 (-0.019) | [-0.040, +0.000] | -0.109 -> -0.052 | 26-26 |
| START-ALL | 7.639 -> 7.634 (-0.006) | [-0.012, +0.000] | -0.026 -> -0.010 | 26-26 |
| RB (all) | 6.232 -> 6.219 (-0.014) | [-0.028, -0.002] | -0.215 -> -0.179 | 33-22 |
| ALL | 6.257 -> 6.253 (-0.003) | [-0.007, -0.000] | -0.277 -> -0.267 | 33-22 |
| QB / WR / TE, START-QB / WR / TE | +-0.000 (exactly unchanged) | | | 0-0 |

Bias growth -0.016 (cap 0.3); pairwise accuracy unchanged to +0.001 for RB. Every pre-set bar is met (START-ALL, START-RB and
ALL all improve rather than merely "not worse"; no position moves the wrong way; bias moves toward zero). The harness's own
verdict is INCONCLUSIVE (Holm-adjusted p 1.0 everywhere), the same position as `v2_season_anchor` and `v2_qb_td_blend`; it
ships on the user's go-ahead ("if the harness run looks good you can turn shipley fix on") because the bar is met, the effect
is confined to the position the mechanism touches (WR/TE/QB untouched to three decimals), RB all-rows RMSE has a CI that
excludes zero, and the live case is an obvious error (a five-carry backfield with two backs out). Expect it to be invisible on
most weeks: it only changes a room where a back is OUT and the growth cap binds. **DEFAULT_FEATURES is now 52 flags. To undo:
remove `'v2_rb_depleted_room_fill'` from DEFAULT_FEATURES.** It is also a calibration input (RB points move slightly); the v4
lines are unchanged and were not re-checked for this.

**Found while shipping (live only, fixed before commit):** on a live board the practice-squad backs are roster rows with NO
week (no stats row), and the point-in-time filter (`week <= as_of_week`) dropped them, so the first default-on build showed
Shipley's 12.8 carries but no practice-squad rows. `_add_practice_squad_candidates` now takes `current_snapshot` (True only
when the target is not historical): weekless rows count as the current roster and override older weekly rows. A backtest
still drops weekless rows (they carry no date), so the harness-tested path is unchanged. Test:
`test_a_live_board_reads_the_weekless_roster_snapshot_and_a_backtest_does_not`. Live week-5 board on the defaults: Shipley
12.75 carries / 7.21 pts; Pierce, Steele, Blue 0.68 carries / 1.48 pts each, shown as "Practice squad"; integrity scan clean;
747 tests pass.

## 2026-10-08 - Calibration rework: per-stat and segment calibration tested; in season nothing beats the shipped lines, the opening weeks do (`v2_opening_week_stat_calibration`, CANDIDATE), and Questionable players are over-projected

User: "look into calibration ... since we are closer to accuracy now ... we may need to get more specific than previously
... potentially individual stat calibration? ... you decide how this may work best."

**New tooling (one dump, then everything offline).**
- `scripts/calibration_lab.py --mode dump`: builds EXACTLY the harness v2 base arm (DEFAULT_FEATURES + injury/reserve
  replay) for 2021-2025 weeks 1-18 and records every stage of the points pipeline: `raw` (score of the final stat line),
  `final` (what the harness scores), the season anchor's inputs (to-date mean, games, from the build's own `hist`), the
  projected and actual stat line, and context columns (injury tag, availability, role, snap share, ...). Re-applying the
  shipped lines + anchor to `raw` reproduces `final` to 0.01; a flag-off board equals the dump exactly. 43,357
  player-weeks, 27,795 with a box score (`.sweeps/calibration_lab_v7.csv`, ~1h50m). Week 1 needs `--extra-features
  v2_historical_ourlads` (without it a historical opening board has no depth chart and starting QBs project 0; the
  archive covers 2022-2025): `.sweeps/calibration_lab_v7_wk1_ourlads.csv` replaces the main dump's week 1.
- The old `fit_seasonal_calibration.py` dump was quietly wrong since 2026-10-06: CALIBRATION_INPUT_FEATURES contains
  `v2_season_anchor`, so its "raw" column would have been the anchored total. Its FEATS now drops the anchor.
- `scripts/eval_calibration_schemes.py`: every scheme refit leave-one-season-out (each season predicted by a fit on the
  other four) and scored like harness v2 (paired START pools over all rows, played rows, bootstrap CI over weeks)
  against the shipped board, which is in sample everywhere. `scripts/diag_calibration_segments.py`: the shipped final's
  signed error by segment, with per-season sign consistency. `scripts/eval_opening_week_calibration.py`: weeks 1-2 by
  position, and the exact candidate.

**1. Weeks 3-17: no recalibration beats the shipped v4 lines + season anchor** (harness window 2022-2025 wk3-17,
held-out dRMSE vs shipped; shipped START-ALL 7.667, bias -0.01):

| scheme | START-ALL | ALL | seasons better |
|---|---|---|---|
| points line refit, same structure (half / full strength) | +0.006 / +0.004 | +0.007 / -0.000 | 1/5, 2/5 |
| points line fit on the START pool (half / full) | +0.001 / +0.003 | -0.001 / +0.039 | 2/5, 3/5 |
| a line per stat, re-scored (half / full / with cold bucket) | +0.008 / +0.012 / +0.006 | +0.007 / +0.006 / +0.002 | 2/5 each |
| a line per stat fit on the START pool | +0.007 | +0.100 | 3/5 |
| a ratio per stat (no intercept) | +0.026 | +0.042 | 2/5 |
| regression of points on per-stat point components (half / full) | +0.004 / +0.002 | +0.005 / -0.002 | 2/5 |

Per-stat lines fit on the whole played pool over-shrink the starters (they are dominated by bench rows); fit on the
START pool they wreck the bench (ALL +0.10). The component regression's coefficients are collinear (RB rushing-yard
points x1.22, receptions x0.50) and its implied stat lines are nonsense. This dump already contains `v2_qb_td_blend` and
`v2_rb_depleted_room_fill`, so it is also the owed calibration re-check for both: the refit does not beat the shipped
line at any position. **The v4 lines stay.**

**2. The opening weeks are where calibration is wrong.** Shipped board, START pools, played rows:

| | week 1 | week 2 | week 3 | week 4 | week 5 |
|---|---|---|---|---|---|
| START-ALL bias | +1.80 | +0.11 | +0.26 | -0.10 | -0.49 |

Week 1 by position: RB +1.97, WR +1.70, TE +2.36, QB +1.33. Mostly volume and yards on a cold start's last-season
roles: startable RBs 14.97 projected carries for 12.29 actual, rushing yards 65.4 for 51.4; TE targets 6.18 for 4.82,
receiving yards 46.7 for 31.1; WR receiving yards 63.2 for 50.9 (week-1 efficiency is also lower league-wide). Week 2
only RB stays high (+1.28).

Candidate `v2_opening_week_stat_calibration`: in week 1 (RB/WR/TE) and week 2 (RB) each stat gets its own line
(`OPENING_WEEK_STAT_CALIBRATION`, fit on rows with a box score, 0.75 of the way from the identity to the least-squares
line; volume stats calibrated too so yards per carry and catches per target stay coherent), the points are re-scored
from the calibrated line, and the points line is not applied on top. Held out (week 1: four seasons 2022-2025; week 2:
five):

| | dRMSE | 95% CI | seasons better | bias |
|---|---|---|---|---|
| week 1 START-ALL | -0.223 | [-0.336, -0.106] | 4/4 | +1.81 -> +0.57 (QB untouched) |
| week 1 START-RB / TE / WR | -0.405 / -0.443 / -0.154 | | 4/4 / 4/4 / 3/4 | RB +1.97 -> +0.14, TE +2.36 -> +0.88 |
| week 1 ALL | -0.123 | [-0.155, -0.078] | 4/4 | |
| week 2 START-ALL (RB only moves) | -0.058 | [-0.109, -0.020] | 5/5 | RB +1.28 -> -0.01 |

Pairwise accuracy unchanged. Every calibrated stat lands closer to the actual mean (week-1 RB carries 14.97 -> 12.47
vs 12.29 actual). How the scope and strength were chosen: QB got worse or noise under every form tried (points line,
per stat, a level-only ratio), so it is left alone; in week 2 only RB improved (QB and TE got worse); per stat beat a
points line at matched strength (half: -0.143 vs -0.109; full: -0.203 vs -0.195) and also fixes the displayed line;
strength 0.5 was also 4/4 but leaves week 1 at +1.08, 1.0 was 3/4 with wider intervals. End to end (2024 weeks 1-3,
flag on vs off): week 1 moves 264 RB/WR/TE rows and no QB, week 2 moves 93 RBs only, week 3 is identical; the board
matches the offline candidate to 0.1 pt (rounding). The decomposition shows it as its own stage ("Opening-week
calibration Δ"; the points table reads "Calibrated (per stat)"). Weeks 1-2 are outside the harness window, so the
offline held-out score on the exact base-arm board IS the measurement. Tests: `tests/test_opening_week_stat_calibration.py`
(8). 755 tests pass. **Status: built, NOT in DEFAULT_FEATURES (awaiting sign-off). It cannot change any 2026 board
before 2027 week 1.** Ship = add the flag to DEFAULT_FEATURES; it needs `calibration` on.

**3. In season, one segment stands out: Questionable players who play** (weeks 3-17, 2021-2025, shipped final):

| START pool | P(plays \| Questionable) | actual / projection when he plays | healthy players |
|---|---|---|---|
| WR | 0.79 | 0.82 (receiving TDs 0.64, yards 0.88) | 0.99 |
| QB | 0.53 | 0.83 (76 rows) | 0.99 |
| RB | 0.75 | 0.96 | 1.00 |
| TE | 0.79 | 0.99 | 1.04 |
| all | 0.75 | 0.88 | 1.00 |

WR bias +2.30 (t 5.8, high in 5/5 seasons), all positions +1.52 (t 5.2, 5/5); worth about 0.4 of START-WR MSE. In the
backtests every startable row has Availability 1.0: per the user's standing rule only Out and Doubtful change a
projection (the old Questionable haircut was removed on purpose; see `_ASSUME_OUT_STATUSES` in
data/availability_overrides.py). This is a different quantity from that haircut - production GIVEN he plays (a
"workload if active" factor), which the harness's played-only criterion rewards - but it touches the user's rule, so
**nothing is built; it is a question for the user.** Other segments: nothing else is both large and consistent (WR with
4-7 prior games +0.54, t 2.6, 4/5; WRs with no profile source +0.52; TE untagged -0.39, t -2.1) - each worth <0.17 MSE.

### 2026-10-08 (later) - `v2_questionable_workload` built; pre-set bar, written BEFORE the harness run

User: "if this is true yes i want to do it ... is this based simply on this season or past seasons ... does this assume a
questionable designation heading into the game or early in the week? all of these factors are important."

**What the evidence is (answers to those questions).**
- *Which seasons:* 2021-2025, every regular-season week 3-17 (the official nflverse report, `load_injuries`), not 2026.
  The 2026 ledger boards give only 33 Questionable-tagged players who played (14 WR, act/proj 1.03 for WR, 0.92 for all):
  too few to confirm or contradict anything, so they are not part of the case.
- *Timing:* the backtest tag is each player's LAST report row before his team's kickoff. 81% are Friday filings, 9%
  Saturday, 10% Wednesday/Thursday; median 47 h before kickoff, 2% within 24 h (2021-2024; the cached 2025/2026 reports
  carry no filing timestamp). That is the final designation heading into the game. It does NOT measure an early-week
  tag: the source keeps one row per player-week, so what a player was listed as on Tuesday or Wednesday cannot be
  rebuilt, and nothing here says an early "Questionable" (FantasyPros lists them before the official Friday report) is as
  informative. In the live ledger the Q tags only exist on builds made after the FantasyPros import (the Tue/Wed
  builds of week 4 carry none), so in practice the factor fires when the tag is real.
- *Is it the tag or the practice?* Within Questionable WRs: Did-not-practice 0.74 (n 48), Limited 0.85 (189), Full 0.85
  (49) of projection; untagged WRs on the report: DNP 0.89, Full 0.97, not on the report 0.99. So the tag carries most of
  it, practice adds a gradient, and the live feed has no practice status. Practice status predicts PLAYING far better
  (Q start-pool players play 59% / 76% / 91% after DNP / Limited / Full), but the harness scores players who played, and
  the user's rule keeps play-probability out of the projection.
- *Why not a probability haircut again:* the 2026-08-29 decision removed a play-PROBABILITY discount because it scored
  worse than the binary designation. This is production GIVEN that he plays, which the played-only harness does measure.
  It is also what the v2 build handoff (2026-09, section 12) said to do only "with historical evidence".

**Size and spread (weeks 3-17, 2021-2025, START pool, played, `scripts/diag_questionable_effect.py`):** WR Questionable
0.827 of projection (CI 0.77-0.89, 289 player-games; by season 0.79 0.79 0.82 1.00 0.78) vs 0.985 for untagged WRs; a
regression on the projection level gives -2.0 pts (CI -2.8 to -1.2). RB 0.947 (0.88-1.02), TE 0.973 (0.83-1.14), QB
0.833 (0.67-1.00, 40 rows): not distinguishable from 1. Per stat (WR): targets 0.97, receptions 0.92, yards 0.89, TDs 0.66,
so it is efficiency and touchdowns, not volume.

**Offline held-out score (each season predicted with a factor fit on the other four; `scripts/eval_questionable_factor.py`):**
START-ALL RMSE -0.009 (CI -0.018 to -0.001), START-WR -0.022, ALL -0.005, weeks better 35-22, seasons better 4/5 (2024 is
+0.011), Q-tagged WR bias +2.25 -> +0.09. Factor fit without each season: 0.81-0.85, on all five 0.831. The same gain
from a per-stat WR design (0.92 / 0.87 / 0.61), from a factor on the RAW total before the lines (0.75), and from all
positions or a shrunk factor per position (RB/TE START RMSE +0.002 to +0.008: slightly worse, so WR only).

**Built:** `v2_questionable_workload` (in MODEL_FEATURES, NOT in DEFAULT_FEATURES). `QUESTIONABLE_WORKLOAD_FACTORS =
{'WR': 0.83}` scales the final point total (the last step, after the season anchor) of a WR whose injury profile is
'questionable', who is not sidelined and has a non-zero total. Availability is unchanged: he is still counted as playing,
vacancy and capacity do not see it, the stat line is the healthy line. Points table: "Questionable tag, x0.83". Tests:
`tests/test_questionable_workload.py` (6). Checked end to end on 2024 wk8 and 2023 wk11 boards: only Questionable WRs move
(8 and 14 rows), every one by x0.83, availability unchanged, decomposition chain raw -> calibrated -> anchor -> Questionable
consistent with the board.

**Pre-set bar for the harness (harness v2, played-only, 2022-2025 wk3-17, replay flags on in both arms,
`--add v2_questionable_workload`):** it can be recommended for DEFAULT_FEATURES only if (1) START-ALL RMSE is not worse,
(2) START-WR RMSE improves, (3) no position's START RMSE is worse, (4) bias growth is under 0.3, and (5) the offline
held-out result above (4 of 5 seasons) stands. The harness arm is in-sample for the factor (fit on 2021-2025 includes the
window), so the held-out numbers carry the weight, as with the season anchor. Expected size is about -0.01 START-ALL RMSE
(0.1%): the same order as the other recent ships; the harness's own verdict will very likely read INCONCLUSIVE. Turning it
on needs the user's explicit go-ahead either way.

### 2026-10-08 (night) - `v2_questionable_workload` harness result: SHIP-ELIGIBLE, bar met, NOT turned on

Harness v2, 2022-2025 wk3-17, replay flags on in both arms, candidate arm vs shipped DEFAULT_FEATURES
(`.sweeps/harness_questionable_workload_2022-2025_wk3-17.log`), played-only paired pools:

| scope | RMSE base -> flag | CI | bias | weeks better |
|---|---|---|---|---|
| START-ALL | 7.629 -> 7.618 (-0.011) | [-0.019, -0.003] | -0.013 -> -0.079 | 36-21 |
| START-WR | 7.872 -> 7.845 (-0.027) | [-0.047, -0.006] | +0.209 -> +0.044 | 36-21 |
| WR (all rows) | 6.165 -> 6.152 (-0.013) | [-0.024, -0.002] | +0.014 -> -0.072 | 40-20 |
| ALL | 6.253 -> 6.248 (-0.005) | [-0.010, -0.001] | -0.267 -> -0.304 | 40-20 |
| START-QB / RB / TE, QB / RB / TE | exactly unchanged | | | 0-0 |

Pairwise accuracy unchanged (+0.001 START-WR). Bias growth +0.066 (cap 0.3): START-ALL bias moves from -0.01 to -0.08
because the Questionable WRs it cuts were the ones projected too high, and the board is already a little low overall; the
START-WR bias, where the cut acts, goes from +0.21 to +0.04. Harness verdict **SHIP-ELIGIBLE** (the first recent candidate
whose START-ALL and START-WR intervals both exclude zero); Holm p 1.0 on the four "is it worse" tests.

**Pre-set bar (written before the run): all five points met** - START-ALL RMSE not worse (improves), START-WR improves, no
position worse (QB/RB/TE unchanged to three decimals), bias growth 0.066 < 0.3, offline held-out 4 of 5 seasons (2024 the
exception, +0.011). Caveat that stays: the factor (0.83) is fit on 2021-2025, which contains this window, so the harness arm
is in-sample for it; the leave-one-season-out numbers (START-ALL -0.009, START-WR -0.022) are the honest size, and the
harness number agrees with them. Second caveat, untestable here: the measured tag is the final pre-kickoff designation.

**Status: built and measured, NOT in DEFAULT_FEATURES (still 52).** Turning it on needs the user's explicit go-ahead
(a DEFAULT_FEATURES change). **To ship: add `'v2_questionable_workload'` to DEFAULT_FEATURES; to undo: remove it.** It is a
calibration input (WR points move), but it acts after the calibration lines and the anchor, so the v4 lines are unaffected.
761 tests pass.

## 2026-10-08 (late) - SHIPPED: `v2_opening_week_stat_calibration` and `v2_questionable_workload` (DEFAULT_FEATURES = 54)

User, after the two write-ups above: "both sound good, commit them". Both flags are now in DEFAULT_FEATURES (52 -> 54;
MODEL_FEATURES 85) and the work is committed on branch `open-items-2026-10-07` (not pushed).

- `v2_opening_week_stat_calibration` - SHIPPED on the held-out evidence (week-1 START-ALL RMSE -0.223, CI -0.34..-0.11, 4/4
  seasons; week 2 -0.058, 5/5). The harness window is weeks 3-17, so the harness cannot see it and its base arms do not change.
  It cannot affect a board before 2027 week 1. **Undo: remove the flag from DEFAULT_FEATURES.**
- `v2_questionable_workload` - SHIPPED on a pre-set bar met in full and a harness verdict of SHIP-ELIGIBLE (START-ALL RMSE
  7.629 -> 7.618, START-WR -0.027, bias growth +0.066). **The harness base arm moves with it:** a future harness run's base
  now includes the Questionable cut, so START-ALL reads about 7.62 / bias -0.08 and START-WR about 7.85 / +0.04 (compare a
  new candidate only against a base arm run on the same defaults, as always). **Undo: remove the flag.**

**Live check on the shipped defaults (2026 week 5, `apply_injury=True`, the FantasyPros feed as imported):** 449 rows, 54
flags; 23 Questionable WRs move, every one by x0.83 (0.828-0.835 after rounding), nobody else moves (the week-1/2 stat lines
are inert in week 5, as designed); no non-finite or negative points; 5 of the 41 Questionable-tagged rows are sidelined
(Availability 0) and keep their totals. Examples: Tee Higgins 16.63 -> 13.80, Zay Flowers 15.58 -> 12.93, DeVonta Smith
14.75 -> 12.24. Players tagged at a low reported probability (10-18%: Marquise Brown, Tylan Wallace, Ashton Dulin, Jalen
Nailor) are still projected as playing under the standing rule (only < 10% reads as Out) and now carry the x0.83 on top.

**Housekeeping that came with it:** `CALIBRATION_INPUT_FEATURES` was "defaults minus calibration"; it now also leaves out
`POST_CALIBRATION_FEATURES` = {season anchor, opening-week stat lines, Questionable cut}, the three steps that act after the
points line, so a calibration dump records the totals the lines are fitted to (the season anchor had been leaking into it
since 2026-10-06). Test: `test_post_calibration_steps_are_not_inputs_of_the_calibration_lines`. 762 tests pass. The v4
points lines are unchanged.

## 2026-10-11 - Fix: every projection-decomposition dialog raised `KeyError: 'after_opening'` (introduced with the 10-08 ships)

User report: the dialog's main stat table (`_render_decomposition_primary_table`, ui/tabs/rankings.py) crashed at
`stage_totals[stage][stat] = float(val)`. Cause: the "Opening-week calibration Δ" stage was added to the loop that fills the
stage totals but not to the dict that holds them, so the loop raised for every stat of every player, not only in weeks 1-2.
The 10-08 checks rendered the points table and built boards but never rendered this table. Fixed (one name added to the
stage list); regression tests render the whole stat table with and without the opening-week stage
(`test_the_main_stat_table_*`, both fail on the old code). Checked in the live app: QB, WR and a Questionable WR (Tee Higgins:
raw 15.60 -> calibrated 16.11 -> season anchor 16.63 -> Questionable tag 13.80) open with no error. The model is unaffected;
no projection changed. The Questionable row's basis text was shortened to fit its cell and its explanation moved into the
"What these mean" dropdown. 764 tests pass. A running app must be restarted to load the change (Streamlit does not reload
imported modules).

## 2026-10-13 - Top-end projections run high: `v2_top_end_yardage` (CANDIDATE); pre-set bar written BEFORE the harness run

User (asked where the model feels wrong): "Top end players feel a hair overprojected… projections for >115 yards are
generally unrealistic… not impossible but unlikely." The board is used for start/sit and for **prop betting**, so the stat
columns matter on their own, not only the point total.

**It is true, and it is efficiency, not volume** (lab dump `.sweeps/calibration_lab_v7*.csv`, the harness base-arm board,
2021-2025 weeks 3-17, played rows):

| projected | n | actual average | reached the projection |
|---|---|---|---|
| receiving yards 100-115 | 64 | 84 (proj 106) | 25% |
| receiving yards 115+ | 14 | 77 (proj 126) | 29% |
| RB rushing yards 115+ | 17 | 98 (proj 122) | 29% |
| QB passing yards 300+ | 110 | 275 (proj 316) | 23% |

At 100+ projected receiving yards, targets are close (10.4 projected, 9.7 actual) and yards per target is the miss (10.6
vs 8.6). Regressing the actual per-opportunity rate on the projected one: slope 0.32 WR yards/target, 0.30 TE, 0.48 RB
yards/carry, 0.54 QB yards/attempt - too extreme at both ends, as the 2026-10-06 test found. Points: WRs ranked 4-8 at
their position run +2.05 pts high (2021-2025; +1.53 in the harness window), positive in every season; WR 1-3 +1.26, every
season; RB 1-3 +0.93 (mixed by season); QB and TE top ends are fine. E[actual | shown points] for WRs is flat up to 16
points and then bends (16-18: -2.09, 20+: -2.36): the linear points line cannot follow that. Two things stack for a hot
WR early in the season: the current-season weight on yards is high after 3-5 games (London week 6: 64% on 121.6 yards/game,
implied 13.2 yards per target), and the season anchor then pulls toward the same hot average (WR 4-8: line 16.67 ->
anchored 17.22, actual 15.58). WR 16+ points with 3-5 games played: -2.92; with 10+: -1.49.

Live 2026 (ledger, weeks 1-5): the 8 receiving projections of 100+ averaged 116 projected, market 83, actual 90 (JSN week
4: 154 / market 93 / actual 76). Ledger weeks 3-5: where model and market differ by 2+ points the market is closer 58% of
the time (135 player-weeks; RB 57% model, WR 38%, TE 38% at a 3+ gap).

**Variants tested offline** (`scripts/eval_efficiency_regression.py` plus scratch variants; every parameter fit
leave-one-season-out; points re-scored, then the SHIPPED points lines + season anchor; paired START pools, harness window
2022-2025 weeks 3-17, dRMSE vs shipped with the bootstrap CI over weeks):

| variant | START-ALL | START-WR | seasons | WR 4-8 bias | top yard bins |
|---|---|---|---|---|---|
| shipped | | | | +1.53 | rec 100-115 -21%, 115+ -39%; pass 300+ -11% |
| yards-per-opportunity shrink (lam fit on yards: WR 0.57, TE 0.50, RB-rec 0.42, RB-rush 0.85, QB 0.68) | -0.000 [-0.006,+0.006] | -0.005 | 1/4 | +1.04 | rec 100-115 still -25%, pass 300+ -10% |
| season anchor pull grows with games, g/(g+4) | -0.005 [-0.015,+0.003] | -0.013 | 3/4 | +1.43 | (points only) |
| points hinge on WR above 15 | -0.011 [-0.024,+0.001] | -0.026 | 3/4 | +0.58 | (points only; WR 1-3 -1.03, over-corrected) |
| **yards hinge 60/60/250 (candidate)** | **-0.008 [-0.015,-0.001]** | **-0.018** | **4/4** | **+0.73** | **every bin within 2%** |
| yards hinge + anchor g/(g+4) | -0.013 [-0.029,+0.001] | -0.031 | 3/4 | +0.59 | |

Yards hinge knots 50/50/240 and 70/70/260 score the same (-0.006 to -0.008, 4/4); half strength leaves the 80+ receiving
bin -8%.

**QB passing is dropped from the candidate.** Decomposing the offline bias by position and tier (START pools, harness
window): the top fifth of startable QBs is already UNDER-projected (-0.58 pts, the QB points line has slope 0.738), and the
passing compression takes it to -0.92 for no RMSE gain (START-QB +0.001); WR top fifth +1.19 -> +0.65, RB +0.66 -> +0.38,
TE +0.09 -> -0.02. Without QB the points result is the same (START-ALL -0.008 [-0.014,-0.002], 39-21 weeks, 4/4 seasons;
START-WR -0.018, START-TE -0.006, START-RB +0.001, QB +0.000). The cost: the QB passing-yards column still runs high at the
top (275+ about -7%, 300+ about -11%) - worth knowing when reading passing-yard props against the board.

**Candidate `v2_top_end_yardage`** (`TOP_END_YARDAGE`, `apply_top_end_yardage`): from week 3, for every non-sidelined row,
`new = yards - b * max(0, yards - knot)` for receiving yards (WR/TE/RB, knot 60, b 0.40) and RB rushing yards (knot 60,
b 0.20); b is least squares on all of 2021-2025 (per season: receiving 0.24-0.54, rushing 0.10-0.49). QBs and volume and
TDs are untouched. Raw points are re-scored from the compressed line and the
points line is re-applied; it runs after capacity/carry budget/vacancy and before the opening-week lines (weeks 1-2, not
touched), the season anchor and the Questionable cut. It is NOT a post-calibration step: a calibration dump with it on
records the compressed line. The decomposition shows it as its own stage ("Top-end yardage Δ" in the stat table, a
"Top-end yardage" row in the points table). Tests: `tests/test_top_end_yardage.py` (10). 774 tests pass.

Live week 6 (2026, defaults + flag vs defaults, built 2026-10-13 on the injury feed as imported that morning; with the
flag off the board equals a build of the pre-change code): 28 rows move (WR 15, RB 12, TE 1, no QB), mean -0.46 pts, at
most -1.40. Drake London 111.9 -> 91.1 receiving yards (18.90 -> 17.50 pts), Smith-Njigba 107.7 -> 88.6, Nacua 92.2 ->
79.3, Kenneth Walker 112.7 -> 102.1 rushing, James Cook 111.9 -> 101.5. The decomposition chains raw 19.90 -> top-end
17.80 -> line 18.24 -> anchor 17.50 for London.

**Pre-set bar (written before the harness run).** Ship-eligible only if all three hold:
1. Stat columns (offline, held out by season, met): every projected receiving / RB rushing yardage bin from 60 up with
   n >= 20 lands within 5% of the actual average.
2. Top end (offline, held out, met): the WR rank 4-8 over-projection in the harness window is at most half of shipped
   (+1.53 -> <= +0.77), and the top fifth of each position's START pool moves toward zero or stays (met: WR, RB, TE
   closer, QB unchanged).
3. Harness v2 (2022-2025 weeks 3-17, injury/reserve replay, played-only, base arm = DEFAULT_FEATURES): verdict not REJECT;
   START-ALL dRMSE <= 0 with the CI's upper end below +0.010; no position's START RMSE worse by more than +0.010; bias
   growth within the harness's own limit (0.3).

On clause 3's bias part: a first draft of this bar (same day, before any harness run) said bias growth <= +0.05. Offline
the candidate moves START-ALL bias -0.01 -> -0.09 (|growth| +0.08), and the decomposition above shows why: the shipped
near-zero START-ALL bias is the over-projected top (WR top fifth +1.19) cancelling the under-projected rest (TE -0.60, RB
-0.23). Removing the top-end error exposes the rest; that is the error-cancellation case, so the bias test is per segment
(clause 2) and START-ALL bias growth is held to the harness's own limit. If clause 3 fails it is recorded as a reject.
Shipping still needs the user's sign-off.

### 2026-10-13 (night) - `v2_top_end_yardage` harness result: SHIP-ELIGIBLE, pre-set bar met in full, NOT turned on

Harness v2, 2022-2025 weeks 3-17, injury/reserve replay, base arm = DEFAULT_FEATURES (54)
(`.sweeps/harness_top_end_yardage_2022-2025_wk3-17.log`):

| scope | RMSE base -> flag | dRMSE (CI) | bias | weeks better |
|---|---|---|---|---|
| START-ALL | 7.630 -> 7.624 | -0.006 [-0.012, -0.000] | -0.076 -> -0.155 | 37-23 |
| START-WR | 7.877 -> 7.863 | -0.014 [-0.026, -0.002] | +0.041 -> -0.088 | 38-22 |
| START-TE | 6.634 -> 6.628 | -0.006 [-0.014, +0.002] | -0.467 -> -0.489 | 31-18 |
| START-RB | 7.637 -> 7.636 | -0.001 [-0.010, +0.008] | -0.055 -> -0.140 | 33-27 |
| START-QB | 7.463 -> 7.463 | 0 | unchanged | |
| ALL | 6.249 -> 6.246 | -0.003 [-0.006, -0.000] | -0.303 -> -0.338 | 37-23 |

Pairwise accuracy unchanged everywhere. Verdict **SHIP-ELIGIBLE** (bias growth +0.079, Holm-adjusted per-position p 1.0).
Against the pre-set bar: (1) stat columns within 5% - met offline; (2) WR 4-8 bias halved and every position's START top
fifth closer to zero or unchanged - met offline; (3) not REJECT, START-ALL dRMSE <= 0 with the CI's upper end below
+0.010 (-0.000), no position worse by more than +0.010 (worst +0.000), bias growth within 0.3 (+0.079) - met. The harness
agrees with the offline estimate (START-ALL -0.008, START-WR -0.018). **Status: built, NOT in DEFAULT_FEATURES; awaiting
the user's sign-off.** Ship = add the flag to DEFAULT_FEATURES. If shipped, a future harness base arm and calibration dump
include it (it is a calibration input, not a post-calibration step).

## 2026-10-13 - Track Record page; the live record re-scored fairly (the model trails the market and FantasyPros); `score_ledger.py` FantasyPros bug fixed

User asked for a track-record page in the app (idea 5) and for the WR/TE disagreement check to be re-run after the top-end
work (idea 6).

**New: `data/ledger_scorecard.py` + Weekly Fantasy > Track Record (`ui/tabs/track_record.py`).** Scores the saved boards
(data/ledger) against what happened, with two rules the command-line scorer did not follow:
- each player is scored from the **last board saved before his own game kicked off** (schedule kickoff for his team,
  US Eastern -> UTC). `score_ledger.py` uses the week's latest file, which for week 5 was built Monday night after
  Sunday's games. Weeks 1-2 of 2026 have no pre-kickoff board at all (rebuilt 09-24) and are left out of the live record;
- every model-vs-benchmark number is on **paired pools** (the players both projected; a market total covering < 90% of a
  player's line is dropped). The CLI scored each source on its own pool, and the model's pool is padded with easy
  low-projection players the market never prices - that is where the model's earlier "win" came from.
The page shows: week-by-week error / bias / ranking accuracy vs the market or FantasyPros (startable or everyone, by
position), the "when the model and market disagree, who was closer" table, stat-by-stat error, and the model's leans
against the market's stat numbers (over/under hit rate). The scoring format is inferred per ledger file from its stat
lines (not stored; all 2026 files are Full PPR). Tests: `tests/test_ledger_scorecard.py` (8). Checked in the running app:
renders at desktop width, no server errors; no board was built (no ledger file written).

**Bug fixed in `scripts/score_ledger.py`:** the FantasyPros column was the first `FP Proj Pts*` column = **standard**
scoring, scored against PPR actuals, so FantasyPros was charged about a point per projected catch (its WR bias read -3 to
-5). Every live comparison made with the script before today under-credited FantasyPros (e.g. the "weeks 3-4: model 6.30 /
market 6.49 / FantasyPros 6.84" line in docs/open_items_2026-10-07.md). It now reads the column for the scoring being
scored; regression test added. Its docstring no longer claims a paired pool.

**The live record, re-scored (2026 weeks 3-5, pre-kickoff boards, startable pools, Full PPR):**

| | n | model RMSE | benchmark RMSE | weeks model closer | ranking accuracy model / benchmark |
|---|---|---|---|---|---|
| vs market | 436 | 7.60 | 7.32 | 0 of 3 | 66.6% / 68.2% |
| vs FantasyPros | 453 | 7.78 | 7.44 | 0 of 3 | 64.9% / 66.8% |

By position vs the market: WR 8.09 vs 7.58 (179), TE 7.53 vs 7.37 (69), RB 7.22 vs 7.11 (112). Where model and market
differ by 2+ points the market ends closer about 60% of the time. Stat by stat (paired): passing yards are the clearest
model loss (82.8 vs 69.4 yards RMSE, model bias -16.8); receiving yards 29.6 vs 28.4; rushing yards, TDs level. These are
three weeks and earlier boards came from earlier model versions, but the direction is the same every week and against
both benchmarks: **the model is not ahead of the market or FantasyPros live.** (Market and FantasyPros stay benchmarks
only - no blending, per the standing rule.)

**Idea 6 - the disagreements with `v2_top_end_yardage` applied** to the same live boards (yards compressed, points moved by
line slope x anchor share; 112 of 1,017 rows move, -0.39 pts): the "model 4+ above the market" group shrinks 11 -> 7 and
the model is closer in 44% of 3+-above cases (was 37%), but startable error vs the market barely moves (7.601 -> 7.599 vs
7.32). The top-end fix is real but small live; most of the gap is elsewhere. What the remaining big "model below the
market" cases are:
- **Players listed Out who then played:** Ja'Marr Chase and Terry McLaurin, week 5. The FantasyPros feed went
  Questionable 21%/23% (Thu) -> Out (Fri, and Sunday 9:11 ET, the last pre-kickoff board) -> Questionable 83%/57% (Sunday
  4:13 ET, after kickoff). They scored 19.7 and 12.2 against a board of 0. Those two rows alone are about 0.08 of the
  0.28-point gap. Not a model change: the injury feed was stale at build time - refresh it after the inactives (~90 min
  before kickoff) before the last build.
- **Players back from missed games** (0-2 games this season): Zay Flowers (0 games, model 9.7 / market 15.9 / actual
  25.8), Brock Bowers (0-1), Davante Adams, DK Metcalf, Jaylen Waddle (2). The model leans on a short or empty 2026 log
  plus a prior; the market prices the healthy role. This is the returning-from-absence lead noted on 10-06 (Kamara,
  Addison) and the clearest model lead the live record shows.
- **Questionable tags**: Justin Jefferson (67%), Jaylen Warren, Kenyon Sadiq - partly the 10-08 Questionable WR cut doing
  what it was measured to do, which only further live weeks can judge.

### 2026-10-13 (late) - SHIPPED: `v2_top_end_yardage` (DEFAULT_FEATURES = 55)

User: "Yes, add in top-end yardage." Added to DEFAULT_FEATURES on the pre-set bar met in full and a harness verdict of
SHIP-ELIGIBLE (START-ALL 7.630 -> 7.624, START-WR -0.014). It is a calibration input (in `CALIBRATION_INPUT_FEATURES`), so
a future calibration dump and harness base arm include it; the v4 points lines were fit on the uncompressed line and stay
as they are (the harness scored exactly that combination). One existing test isolates the RB carry budget by checking that
rushing yards scale exactly with carries; it now holds the top-end flag off in both arms
(`test_rb_carry_budget_fits_the_room_on_the_real_board_and_rescores`). 782 tests pass. Undo: remove the flag.

## 2026-10-13 (night) - Players back from missed games: what the backtest says, and `v2_qb1_latest_game_starter` (CANDIDATE, pre-set bar written BEFORE the harness run)

User: "start looking back into players coming back from missed games and how we need to adjust for that." The live record
showed the model well under the market on Flowers, Bowers, Adams, Metcalf (short or empty 2026 logs).

**Backtest** (`scripts/diag_returning_players.py`; lab dump = harness base-arm board with the shipped late steps
re-applied, 2021-2025 weeks 3-17, played rows; segment = where the player stands in HIS season at projection time,
from box scores before the week):

| segment (START pool) | n | shown | actual | shown - actual | seasons same sign |
|---|---|---|---|---|---|
| healthy (played last game, 3+ games) | 8,658 | 13.03 | 13.12 | -0.09 | |
| missed last 1 game | 245 | 11.35 | 11.45 | -0.10 | |
| missed last 2-3 | 125 | 11.45 | 10.52 | +0.93 | 4/5 |
| missed last 4+ | 68 | 12.04 | 9.49 | **+2.55** (t 3.05) | **5/5** |
| 2nd game back (after 2+ missed) | 210 | 11.53 | 11.24 | +0.29 | |

Because the START pool is itself chosen by the projection, the same split was redone on every played row grouped by
last season's points per game (4+ games), which does not depend on this week's projection. Three different things show
up:
1. **QBs back from missed games are badly UNDER-projected** (prior 12+ ppg): 2nd game back -10.13 pts (projected 4.34,
   scored 14.48, n 38, t -6.2, 5/5 seasons), 4+ missed -5.88, 2-3 missed -4.32. Almost every row is a projection of
   exactly 0: the QB1 picker left the team unresolved or picked the fill-in (2025: Burrow wk14 0 vs 23.4, Stroud wk14,
   Lamar wk10, Daniels wk6; 2024 Love wk4-5). Cause below.
2. **Skill players' first game back after 4+ missed is OVER-projected** about 15-20% (RB +2.85, WR +2.40 in the START pool,
   actual/projected 0.77-0.80; WR 5/5 seasons; prior-12+ rows RB +1.81, WR +2.11). Volume is the start of it (WR targets
   0.86 of projection), TDs the bulk (0.39). n is small (68 START rows).
3. **Season debuts (no game yet by week 3+) are UNDER-projected**, small n: prior 8-12 ppg WRs -1.86 (n 20, 5/5, actual /
   projected 1.49), prior 12+ all positions -1.94 (n 14). The model gives a debuting player a reduced snap share (about
   0.5-0.6 for an established starter; 0.01-0.10 for some: Odell Beckham 2021, Christian Kirk 2025, Marquise Brown 2024),
   and outcomes are mixed (suspension returns like Addison 2025 produce fully; injury returns like Hockenson 2024 ramp
   up). This matches the live cases (Flowers week 4, Bowers week 3) but is too thin to fit on yet.

**The QB cause.** `resolve_inseason_qb1s` compares each QB's snap share in HIS OWN last eligible game. A starter back from
injury is picked by the returning-starter rule in his first game back; in his second, he and the fill-in he replaced both
have a full-snap "last game" (a week apart), the lead test fails, the team is "selection required" and both QBs project 0.
Live this shows as a team needing a manual QB1 pick.

**Candidate `v2_qb1_latest_game_starter`:** when two or more recently active QBs each had a full-snap own last game, the
more recent start wins; anything else falls through to the existing rule unchanged. A first version compared QBs on the
team's latest game instead and broke 55 correct picks (starters whose latest game was a partial one, left out of the
history - 2021 KC Mahomes week 8); the shipped form only breaks ties. QB1 picks against the actual starter
(`scripts/diag_qb1_resolution.py`, 2021-2025 weeks 3-17, no overrides, 2,234 team-weeks):

| | correct | wrong | unresolved |
|---|---|---|---|
| shipped (returning-starter rule) | 1,863 (83.4%) | 151 | 220 |
| + latest-start tie-break | 1,931 (86.4%) | 162 | 141 |

68 unresolved team-weeks fixed, 0 correct picks lost, better in 5/5 seasons; 11 previously unresolved team-weeks now get
the wrong QB (mostly a regular starter back without having been listed out, e.g. 2021 BAL Lamar Jackson week 12), where
both QBs had projected 0 before. Tests: 5 in `tests/test_qb1_overrides_and_returning.py`.

**Pre-set bar (written before the harness run).** Ship-eligible only if:
1. QB1 resolution (offline, met): more correct picks in every season and no correct pick lost.
2. Harness v2 (2022-2025 weeks 3-17, injury/reserve replay, base arm = DEFAULT_FEATURES (55, incl. top-end yardage)):
   verdict not REJECT; START-QB dRMSE <= 0; START-ALL dRMSE <= +0.003; no other position's START RMSE worse by more than
   +0.010; bias growth within the harness's limit (0.3).

**Skill players, first game back (finding 2): a factor is NOT worth it (rejected, `scripts/eval_returning_factor.py`).**
A point-total factor for RB/WR/TE in their first game after missing their team's previous 4+ games, fit like the
Questionable factor (least squares through the origin on the shipped board, leave-one-season-out, harness-style paired
START pools, 2022-2025 weeks 3-17): RB/WR held-out factors 0.76-0.92, START-ALL -0.0013 (CI [-0.004, +0.001]), 3/4 seasons,
16-13 weeks; per position with TE -0.0007; after 2-3 missed games it gets worse (+0.0022 to +0.0038, 2/4). The
over-projection is real but too rare to move the board's accuracy. Not built.

**Season debuts (finding 3): mechanism found, not changed.** A RB/WR/TE with zero games this season by week 3+ goes
through `restore_cold_start_returning_role_share` (the preseason returning-role recovery, reused in-season for zero-game
players). It pulls `whole + alpha * (active - whole)` with alpha about 0.57 for a full prior season; preseason `whole` is
last season's whole-calendar participation, but in-season it is the player's share of THIS season's games so far - about
0 for a debut. Live: Zay Flowers week 4 projected at 52.5% snaps (86% last season, 83% before the absence; targets 7.1 ->
3.9), Brock Bowers week 3 at 63.5% (86% / 97%; targets 7.4 -> 5.4). The backtest leans the same way (established
debuts produced 1.2-1.5x their projection) but has about 34 such rows, and the outcomes split by reason: suspension
returns (Hopkins 2022, Kamara 2023, Addison 2025) produced fully at once, long-injury returns (Hockenson 2024, Godwin 2025)
ramped up. A fix needs that distinction (or a judgment call on how much ramp-up to assume); it is the user's call.

**Why they were out matters (weekly roster status in the missed weeks, `load_weekly_rosters`: R40 = reserve/suspended,
R01/R48 = injured reserve, R04/R05/R27 = PUP / non-football injury). Returning RB/WR/TE with 8+ points per game last
season, played rows, 2021-2025:**

| segment | why out | n | shown | actual | actual / shown |
|---|---|---|---|---|---|
| debut | suspended | 3 | 10.30 | 19.03 | 1.85 (Hopkins 2022, Kamara 2023, Addison 2025) |
| debut | injured reserve | 8 | 5.15 | 6.80 | 1.32 (mixed: Kupp 19.8, Jefferson 0.0) |
| debut | PUP / NFI | 5 | 5.64 | 2.47 | 0.44 (J. Taylor 2023, Hockenson 2024) |
| debut | inactive, no reserve list | 25 | 5.45 | 5.70 | 1.05 |
| back 4+ | injured reserve | 39 | 8.96 | 8.60 | 0.96 |
| back 4+ | inactive, no reserve list | 34 | 9.25 | 6.08 | 0.66 |

The partial-role restoration is roughly right for injury returns taken together (they ramp up, some more than the model
assumes); it is clearly wrong for suspensions, where there is no ramp-up - but 3 rows cannot fit anything. Candidate idea
(not built, user's call): a debut whose absence was a suspension gets his full active role. Live this needs a suspension
signal for the current season (the weekly roster feed's R40 code, or "Suspended" in the injury feed).

### 2026-10-14 - `v2_qb1_latest_game_starter` harness result: SHIP-ELIGIBLE, pre-set bar met in full, NOT turned on

Harness v2, 2022-2025 weeks 3-17, injury/reserve replay, base arm = DEFAULT_FEATURES (55)
(`.sweeps/harness_qb1_latest_game_starter_2022-2025_wk3-17.log`):

| scope | RMSE base -> flag | dRMSE (CI) | bias | weeks better |
|---|---|---|---|---|
| START-QB | 7.910 -> 7.390 | **-0.519 [-0.691, -0.356]** | -0.574 -> -0.067 | 32-1 |
| START-ALL | 7.696 -> 7.604 | **-0.092 [-0.122, -0.063]** | -0.246 -> -0.165 | 34-3 |
| ALL | 6.244 -> 6.188 | -0.057 [-0.074, -0.040] | -0.338 -> -0.297 | 35-2 |
| QB (all) | 8.381 -> 7.965 | -0.416 [-0.542, -0.292] | -1.447 -> -0.989 | 34-1 |
| START-RB / WR / TE | 7.631 -> 7.631 / 7.856 -> 7.852 / 6.620 -> 6.620 | +0.000 / -0.004 / +0.000 | | |

Pairwise accuracy +0.004 (CI [+0.002, +0.005]) on START-ALL. Verdict SHIP-ELIGIBLE (bias growth -0.081). Against the pre-set
bar: QB1 resolution better in 5/5 seasons with no correct pick lost (met offline); START-QB dRMSE <= 0 (-0.519); START-ALL
dRMSE <= +0.003 (-0.092); no other position's START RMSE worse by more than +0.010 (worst +0.000); bias growth within 0.3
(-0.081). The largest single improvement of the month - bigger than every earlier ship because a starting QB projected at
exactly 0 is a 14-20 point miss, and it is a bug fix, not a tuning change. **Status: built, NOT in DEFAULT_FEATURES;
awaiting the user's sign-off.** Ship = add the flag. If shipped, the harness base arm moves (START-QB about 7.39).

## 2026-10-14 - `v2_suspension_return_full_role`: a player back from a suspension gets his full role (user decision; pre-set bar written BEFORE the check)

User, on the debut finding above: "Yeah, give players returning from suspension a full role."

**Rule.** A RB/WR/TE with ZERO games this season who clears the existing returning-role eligibility
(`restore_cold_start_returning_role_share`: a real prior sample, same team, a role of 35%+) and whose latest weekly-roster row
before the target week is Reserve/Suspended (status RES, code R40; Hopkins 2022, Kamara 2023, Addison 2025, Watson, Rice and
Metcalf all carry it for their suspensions) gets his full active/pre-absence role (`restored`, capped at 0.95) instead of the
partial pull (`whole + alpha * (restored - whole)`, alpha about 0.57). Nobody else changes; a suspended player the
restoration does not cover (rookie, new team, small role: Jameson Williams 2023, Demarcus Robinson 2025) is untouched.
Room conservation still takes the added share from his teammates. Past seasons use the real weekly rosters; the live board
needs the current season's roster file, whose cache stopped at week 4 on 2026-10-14 (the feed has week 6), so
`load_weekly_rosters` now refreshes a partial season's cache when it is more than 6 hours old (a finished season never is;
a failed fetch keeps the cached copy). That staleness also affected the QB returning-starter rule's reserve-list reads.

**Evidence is thin by nature:** 2021-2025 has exactly 3 return weeks the rule covers (DeAndre Hopkins 2022 wk7: projected
10.87, scored 20.3; Kamara 2023 wk4: 11.91 vs 21.4; Addison 2025 wk4: 8.11 vs 15.4), so the harness (about 25,000 player-weeks) cannot
resolve it and is not run. It is a logic fix on a user decision, checked end to end instead.

**Pre-set bar.**
1. Mechanism: on a real board, the flag changes only the listed players' role shares and, through room conservation, their
   teammates'; every other row is identical flag-on and flag-off.
2. End to end, on every 2021-2025 board where the rule fires (the 3 known weeks plus any other): each of the three known
   cases lands closer to the actual points flag-on than flag-off, and the sum of squared error over every row the flag
   changes (flagged players and the teammates whose share shrinks) falls.
3. Tests for the rule, the stale-cache refresh and the decomposition's role text; the full suite passes.
Shipping into DEFAULT_FEATURES follows the user's instruction above once 1-3 hold; undo = remove the flag.

### 2026-10-14 (later) - SHIPPED: `v2_suspension_return_full_role` (DEFAULT_FEATURES = 56); end-to-end result against the pre-set bar

`scripts/check_suspension_return.py` builds the harness base-arm board (DEFAULT_FEATURES + injury/reserve replay) flag on and
off for every 2021-2025 week where a zero-game RB/WR/TE had been suspended through the week before (2022 wk6-7, 2023 wk4-5,
2025 wk4), diffs the whole board and scores every changed row. The build is deterministic (two flag-off builds are identical).

| return week | projected off -> on | actual |
|---|---|---|
| DeAndre Hopkins 2022 wk7 | 10.87 -> 18.24 (snap share 0.57 -> 0.89) | 20.3 |
| Alvin Kamara 2023 wk4 | 11.91 -> 15.18 (0.45 -> 0.71) | 21.4 |
| Jordan Addison 2025 wk4 | 8.11 -> 12.42 (0.55 -> 0.88) | 15.4 |

Bar 1 (mechanism): met, with one fix and one caveat. First run: a player still suspended (Hopkins 2022 wk6) also got the
full role injected, which moved every Arizona receiver 0.1-0.5 points with nobody returning; the rule now requires the player
to be available this week and not still on the suspended list in the target week's own roster row (`suspension_return_mask`,
`suspended_before`), and wk6 and 2023 wk5 now change zero rows. What remains: the returning player, his teammates through room
conservation (Jefferson -1.4, Nailor -1.0 when Addison returned), and tiny spillover on other teams (stat lines move by
about 0.01-0.1, one row by 0.23 points; a league-level normalizer, not a role change).
Bar 2: all three known cases closer (sum of squared error 232 -> 52); over every changed row with a box score (n 21) 908 -> 682,
teammates 676 -> 631 (closer on 13 of 18). Bar 3: 11 tests (`tests/test_suspension_return.py`), 798 pass.

**Live (2026-10-14, week 6 board): zero rows change.** The only suspended 2026 skill player is a deep-bench WR (Brock
Rechsteiner, NO, suspended weeks 1-5), below the restoration's eligibility. The rule matters when an established receiver or back
returns from a suspension.

**Also fixed:** `load_weekly_rosters` kept the live season's roster file forever; on 2026-10-14 it was 207 hours old and
stopped at week 4 while the feed had week 6, so the reserve-list reads used by `v2_qb1_returning_starter` (weeks before the
target week) and by this rule missed the last two weeks. A partial season's file is now refetched when more than 6 hours old
(a finished season never; a failed fetch keeps the cached copy). The file refreshed to week 6 during the check. Tests cover
refresh, no-refetch and failure.

**Known gap:** a suspended player with no row on the board (Rashee Rice 2025, suspended weeks 1-6, is absent from the 2025
weeks 7+ dump; his 2024 sample was 4 games) never reaches the restoration. Not changed.

### 2026-10-14 (night) - SHIPPED: `v2_qb1_latest_game_starter` (DEFAULT_FEATURES = 57)

User: "yes add QB starter fix." Added to DEFAULT_FEATURES on the pre-set bar met in full and a harness verdict of SHIP-ELIGIBLE
(START-QB RMSE 7.910 -> 7.390, START-ALL -0.092 [-0.122, -0.063], 34-3 weeks). **The harness base arm moves with it:** a future
run's base now includes this, so START-QB reads about 7.39 / bias -0.07 and START-ALL about 7.60 / bias -0.17 (compare a new
candidate only against a base arm run on the same defaults, as always). Live check (2026 week 6, `apply_injury=True`, flag on
vs off): zero rows change - every team already has a QB1 resolved (the `data/qb1_overrides.csv` choices cover the ambiguous
ones), so today it is a backstop for the weeks a tie appears with no override. 798 tests pass. Undo: remove the flag.

## 2026-10-19 - Improvement hunt, first reads: injury-cache bug fixed; QB passing volume, expected stats, routes, PROE and rest tested (`docs/improvement_backlog.md`)

User: "week 7 is coming to a close ... look into finding new places to improve the models accuracy" (data accuracy, data bugs,
calibration, additional data from sources we already have, a cheap or free reliable new source, or a new look at current data).
Baseline (2026 live, weeks 3-6, each player's last pre-kickoff board, paired pools, startable): model 7.39, market 7.12,
FantasyPros 7.21 RMSE; the gap is the receivers (WR +0.47 vs both, TE +0.20/+0.36, RB +0.09/+0.06, QB +0.03/+0.13); WR order
62% vs the market's 66%. All numbers below are first reads on the lab dump (harness base arm + the shipped late steps) unless
stated; none changed a projection except the cache fix.

**1. SHIPPED (bug fix): `load_injury_reports` cached the live season forever.** The 2026 file stopped at week 4 (341 hours
old) while the feed had week 6; the QB returning-starter rule reads the official report for the weeks before the target week.
Same fix as the roster cache: a partial season's file is refetched when over 6 hours old (shared helper, a failed fetch
keeps the cached copy); the live file refreshed to week 6. 3 tests (refresh, no re-fetch of a young or finished cache,
failure keeps the copy). Backtests are unaffected (finished seasons never refetch).

**2. QB passing volume tracks the league environment: REJECTED (no build).** Hypothesis: 2026 teams throw 33.7 passes a game
(weeks 1-6) against 32.1-32.7 in 2024-25 and the board projected starting QBs at 31.5 attempts against 33-36 actual (weeks
3-6; FantasyPros 32.0-32.4), so scale last season's rates by the league shift. History says no: (a) in 2021-2025 the model's
QB attempt miss does not follow the league shift (weeks 3-6 correlation 0.12, all phases 0.13; in 2024, with league passing
-8.5% early, the miss was +1.5%); the model's attempts are 2-3% HIGH in every season and phase (actual/projected 0.93-1.02);
(b) the league's weekly passing level has no persistence (next-week deviation = 0.13 x the last three weeks' deviation,
correlation 0.06, 2020-2025) and the model's QB miss is not related to it (correlation -0.10, 70 weeks). What 2026 shows is a
week-to-week surge: league attempts per team 31.1, 31.8, then 34.5, 34.3, 33.8, 37.0 (weeks 3-6 are +8% on 2025's same
weeks, about 3.5 standard deviations of a four-week mean), which the season-average rates cannot follow and history says
will not persist. The week-6 board's stages: prior 32.2 -> current-season rate 32.8 -> blend 32.5 -> final 31.7; the
-0.7 attempts after the blend (about 2.3%) is the team pass budget, in line with the backtest's 2.5% over-projection.
**Watch item:** if starters keep out-throwing their projections by more than 5% through week 10 on the Track Record page,
revisit with in-season recency weights for volume (item M2).

**3. Expected stats (`ff_opportunity`, backlog N1): real but small.** Luck = actual minus expected PPR points, averaged over
the player's earlier games this season. Slope of the board's miss (actual - shown) on luck, weeks 3-17 played, 2021-2025:
WR -0.19 per point [-0.26, -0.10] (5/5 seasons), TE -0.18 [-0.30, -0.08] (4/5), QB -0.16 [-0.31, -0.00] (4/5), RB -0.06
[-0.19, +0.06] (3/5); the WR slope holds for touchdown luck (-0.28) and for the rest (-0.23) alike. Prior-season luck:
nothing for WR/TE (+0.07, +0.04). The player's results ahead of his usage regress; the board over-reads them. Held out
(leave-one-season-out b, harness window 2022-2025 weeks 3-17, paired START pools, vs the shipped board): WR/TE only, no
shrink: START-ALL -0.0050 [-0.013, +0.002], START-WR -0.0093, START-TE -0.0092, ALL -0.0044 [-0.009, -0.000], 4/4 seasons, 33-27
weeks, bias -0.158 -> -0.192; with a games/(games+K) shrink the gain falls (K=4: -0.0035, K=8: -0.0027); adding QB makes it
worse (START-QB +0.0275), adding RB worse (+0.0072); touchdown luck alone -0.0050 (3/4), non-TD luck alone +0.0047 (worse).
Caveats: nflverse's expectation model is trained on all seasons (in-sample for past games, so 2026 weeks are the clean check);
the effect (about 0.4 points of correction for a +2 points-per-game lucky receiver against a 7-point error) caps the gain
near 0.005 RMSE, a third of the season anchor's. **Status: first read done, TODO at low priority** (a WR/TE-only luck
correction on the points total, after the anchor; needs the loader, a player-id match and 2026 weekly refresh).
`scripts/eval_expected_points.py`.

**4. Routes and targets per route run (backlog N2): no signal (first read, REJECTED for now).** WR/TE, PFF weekly exports
2024-2025 (the only seasons we hold), weeks 3-17, 4,145 rows: z = routes per game x (targets per route to date - position
mean). Slope on the target miss: WR +0.09 [+0.02, +0.18] (a hot rate is, if anything, under-trusted), TE -0.10 [-0.26,
+0.05]; on points nothing (WR +0.10 [-0.10, +0.30]); correlations 0.05 and -0.04. The model is not over-trusting hot target
rates. Read together with item 3: volume (targets) looks slightly under-weighted on the current-season rate while efficiency
and touchdowns are over-weighted - a lead for the per-stat current-season weights (M2), not for new routes data.
`scripts/eval_routes_targets.py`.

**5. Pass rate over expected (PROE, from play-by-play `xpass`, backlog N6): no signal (first read).** Team-week, 2021-2025 weeks
3-17, 1,974 team-weeks: PROE over the team's earlier games predicts the miss of the board's team pass attempts at 0.015
attempts per PROE point [-0.05, +0.08] (correlation 0.009); the prior season's PROE 0.075 [-0.01, +0.16] (0.04); the sign is not
stable by season (2021 -0.13, 2024 +0.23). The model's team pass volume already carries pass tendency. `scripts/eval_proe.py`.

**6. Days of rest (schedule, backlog N7): no consistent effect (first read).** The model does not use `home_rest`/`away_rest`.
Board miss (actual - shown) by days of rest, 13,710 rows with a projection of 5+: nothing for QB/RB/TE; WR 8-9 days -0.73 +-
0.32 and post-bye (10+) -0.58 +- 0.24 (about 2.4 sigma, one of 16 cells), rest differential flat. Not a lead.

**Added to the backlog from the data audit** (no test yet): the weekly-roster-based suspension lead (done), the PFF
week-5-in-a-week-6-row manifest mislabel (D3), a reminder to rebuild after inactives (D2), and the live floor/ceiling check (D8).


## 2026-10-19 (evening) - `v2_qb1_probable_starter_fallback` (CANDIDATE, pre-set bar written BEFORE the harness run; backlog M6)

**Found two ways.** (1) Live: the week-6 board built 10-18 had no QB for PHI. Hurts was listed Out and Andy Dalton (one relief
game this season) projected 0 because the resolver leaves a room unresolved unless one QB has a clear full-snap role; the user
has to pick a QB1 by hand (the board says so and links to the picker). (2) Backtest, lab dump 2021-2025 weeks 3-17 (built before
`v2_qb1_latest_game_starter`): 129 of 2,052 team-weeks (6.3%) where someone actually started (15+ attempts) had no projected
starter; those starters scored 14.3 on average against a shown 0.0 (RMSE 16.4 as shown vs 8.6 at a flat 17). **Corrected scope,
same evening:** the dump is older than the QB1 latest-start ship. On the current model (the stat-blend capture, 2021-23 so
far) 19 of 807+ team-weeks (2.4%) still have no projected starter, 14 of them with a single available QB (the fallback pick is
certain) and 5 multi-QB cases where the top candidate started every time. So the harness gain will be much smaller than the 6.3%
figure suggests; the weights 0.62 / 0.35 / 0.03 come from the older, larger unresolved set and matter little for what is left. The skill players on those teams are not biased (+0.35), so the
cost is the QB row itself, and the harness START-QB pool (top 24 by projection over both arms) is where it shows.

**What the candidate does.** A room the resolver leaves unresolved, with at least one QB not listed Out who has a real-snap game
this season, gets a probability-weighted starter instead of zeros: QBs ordered by games played this season, then the more recent
game, weights 0.62 / 0.35 / 0.03 (a sole available QB 1.0), applied as the QB volume factor (workload as a full starter, stats
scaled by the weight). The weights are the measured hit rates of that ordering on the 94 multi-QB cases (rank 1 started 62%,
rank 2 35%, rank 3+ 3%; rank 1 by season 76/56/59/52/68%); a sole available QB was the starter 35 of 35 times. The team stays in
`selection_required_teams`: the board still shows a QB1 warning, now worded as a probability-weighted guess with the names and
percentages, and the jump buttons stay. A manual choice, the returning-starter rule and a clear full-snap starter all win first.
Not tried: the ESPN depth chart as a source (N3, rejected: it lists injured starters, 87-90% right vs 88-91% for the last
game's starter).

**Honesty about the harness.** The backtest has no manual overrides (the override file exists only for 2026), so the harness
will show a larger START-QB gain than live use: live, the user fills most of these rooms by hand. Live value is the weeks the
override is missing or late (PHI week 6).

**Pre-set bar (written before the harness run).** Ship-eligible only if, on harness v2 (2022-2025 weeks 3-17, injury/reserve
replay, base arm = DEFAULT_FEATURES (57)): verdict not REJECT; START-QB dRMSE <= 0; START-ALL dRMSE <= +0.003; no other
position's START RMSE worse by more than +0.010; bias growth within the harness limit (0.3). Shipping into DEFAULT_FEATURES
needs the user's sign-off (it changes what the board shows for an unconfirmed QB room). Tests: `tests/test_qb1_probable_starter.py` (8).


## 2026-10-19 (evening) - Backlog pass: what the checks found (no DEFAULT_FEATURES change)

All read-only checks on the lab dump (2021-2025, weeks 3-17 unless stated) except where noted. Scripts are inline; the results
are the record.

**M3, TD levels: fine.** START pool, played, shipped stack: projected vs actual TDs per game, WR 0.366 vs 0.349 (+4.8%), TE 0.297
vs 0.310 (-4.2%), RB 0.421 vs 0.421, QB 1.542 vs 1.507 (+2.3%); no drift across weeks 3-17. Season swings are luck (WR 2021-22
+15/+21%, 2024 -9.5%; TE 2025 -23%). Dispersion is the miss: top-quintile TD projections run 20-43% high and bottom-quintile 30-41%
low (slope of actual on projected 0.33 TE, 0.46 WR, 0.64 RB, 0.72 QB). TD compression for points is already closed.

**M4, QB passing yards at the top: real, display-only.** 1,918 starter-weeks: projected 275-300 yards +13.5 (+5%), 300+ +36 (+13%;
24% beat the projection), under 200 -12 (-6%); slope 0.72. A top-end shrink (knot 225, share 0.3) cuts yards RMSE 0.75 of 76 in
5 of 5 held-out seasons. QB points stay as they are. Across all stat lines the slope of actual on projected is 0.69-0.87 for
yards and receptions (a fitted line per stat, leave-one-season-out: RMSE -0.3% to -1.1%), so the displayed stat lines are
over-dispersed while the points are calibrated by the points line. Backlog P1: calibrated stat lines and over/under
probabilities belong in the prop view (deferred idea 2); nothing built.

**D7, retractable roofs (SHIPPED, data fix).** ARI/ATL/DAL/HOU were closed in 143 of 167 home games 2021-2025 (68 of 68 in 2024-25).
The schedule posts the roof only after the game, so before kickoff the live path read a blank roof as open air (week 5 TB @ DAL
showed 79.6 F "outdoor" and was played indoors). `data/weather.py::game_is_outdoor`: a blank roof at those four home stadiums (at
their own venue, not an international site) counts as closed; a posted roof always wins. Backtests post the roof, so the harness
is unaffected. 3 tests.

**D2, injury freshness note (SHIPPED, presentation).** `ui/freshness.py` + a line under the Build board button: the injury
file's age against the next kickoff (US Eastern), a warning within 5 h when the file predates the inactives window (90 min
before kickoff). Week 5 Chase and McLaurin were Out on the last pre-kickoff board and played. 6 tests.

**D8, Range-of-outcomes bands: calibrated.** Starter tier, weeks 5-17: share of actuals below P10/P25/P50/P75/P90 is 8-12 /
22-29 / 47-55 / 75-80 / 89-93% in both the 2021-23 fit window and the held-out 2024-25. RB bench lower tail is optimistic (19-22%
below P10). No refit.

**M9, per-player width: worse than the tier bands.** Pinball loss (mean over P10-P90) on 7,479 Starter-tier rows: tier 2.076,
role-confidence heuristic 2.088, shipped personalized 2.097; below-P10 15.4% (target 10), P90 88.0%. Own variance carries a weak
signal (correlation 0.03 with the size of the miss; realised spread +14% from lowest to highest own-variance quintile) while the
scale averages 0.873 (sd 0.23). Recentred to mean 1 with a quarter of its spread: 2.075. Candidate fix (display only, the user's
call): recentre and shrink `player_width_scale`.

**N3, depth charts as a QB1 source: rejected.** ESPN daily charts list injured starters as QB1: right 87% (2025) and 90% (2026)
vs 88% / 91% for the last game's starter; on the 76 team-weeks the last-starter rule misses, the chart is right on 31, and it is
wrong on 38 of the 587 the rule gets right.

**D3 and D5.** D3: the 2026 PFF manifest row for the 10-13 export says week 6, the folder and data are week 5 (read as
unverified-but-allowed, harmless); fixing it edits the user's live data, so it waits for the user. D5: Rice 2025 weeks 7-8 have no
board row; the live path gives suspension returns a row (Jeshaun Jones, 2026 week 4), so it is a backtest artifact of D6a.

**M2 status.** `scripts/capture_stat_blend_traces.py` (every stat of every projected player, 2021-25 weeks 3-17; the blend
identity is exact for volume, receptions and yards and within rounding for yardage, not for TDs) is running; the offline sweep
`scripts/eval_stat_k_sweep.py` (per games-played optimum, one group at a time through the shipped late steps, leave-one-season-out
joint) is ready. Result and pre-set bar for any harness arm follow in a separate entry.


## 2026-10-19 (night) - `v2_venue_mult` harness queued (CANDIDATE, pre-set bar written BEFORE the run; backlog M7)

The indoor/outdoor venue scaling alone (QB 1.049 indoor / 0.981 outdoor, TE 1.037 / 0.986, WR 1.028 / 0.989, RB 1.0; indoor =
roof dome or closed, league-frequency-weighted to 1.0 at about 28% indoors) was unbundled from `game_env` when that bundle was
rejected (+0.012 MAE) and was never measured on its own. One harness arm, run after the M6 arm (one heavy job at a time).

**Pre-set bar.** Ship-eligible only if, on harness v2 (2022-2025 weeks 3-17, injury/reserve replay, base arm =
DEFAULT_FEATURES (57)): verdict not REJECT; START-ALL dRMSE <= -0.003 (the multiplier is small, so a real effect has to show);
no position's START RMSE worse by more than +0.010; bias growth within 0.3. If it ships, the live path needs the
retractable-roof default of D7 as well (this scaling reads the schedule roof in `weekly_projections.py`, where a blank roof
still reads as outdoor). Shipping needs the user's sign-off.


### 2026-10-19 (night) - The lab dump (v7, 10-08) is out of step with the current model; M2 now records its own board file

While joining the M2 traces to `.sweeps/calibration_lab_v7.csv` the two disagreed on many rows: 28% of 2022 QB attempt projections
differ (mostly by about 0.5, 2021 almost none), 27% of receiving-yards rows (top-end yardage shipped after the dump), and about 3%
of QB team-weeks (the QB1 latest-start fix). The cause of the broad small 2022 drift was not isolated (code since the dump, or a
cached input). Consequence: the M2 capture was restarted to write a board-level file (`.sweeps/stat_blend_traces.parquet.board.csv`,
the same columns as a lab dump) from the very same builds, and `scripts/eval_stat_k_sweep.py` reads that; its late-step engine
reproduces the board's final points to within 0.008. Today's checks that used the old dump (M3 TD levels, M4/P1 stat-line slopes, D8
band coverage, M9 band widths, the M6 sizing) are directional; they are re-run on the fresh board file when the capture finishes and
this entry is updated if any number moves materially. The M6 sizing was already corrected to the current-model figures above.


## 2026-10-20 - Results: `v2_qb1_probable_starter_fallback` SHIP-ELIGIBLE (not turned on), `v2_venue_mult` inconclusive, M2 per-stat weights rejected as a broad lever

**`v2_qb1_probable_starter_fallback`: SHIP-ELIGIBLE, pre-set bar met in full, NOT in DEFAULT_FEATURES (needs the user's sign-off).**
Harness v2, 2022-2025 weeks 3-17, injury/reserve replay, base arm = DEFAULT_FEATURES (57): START-QB RMSE 7.610 -> 7.485 (-0.126, CI
[-0.255, -0.023], better in 9 of 13 weeks-var), START-ALL 7.643 -> 7.615 (-0.028, CI [-0.051, -0.010], 29-7 weeks), START-WR -0.009
(CI [-0.016, -0.002]), START-RB -0.003, START-TE -0.000; pairwise accuracy unchanged; bias growth -0.007; verdict SHIP-ELIGIBLE.
Bar: verdict not REJECT (met), START-QB <= 0 (met), START-ALL <= +0.003 (met), no position worse by > +0.010 (met), bias growth
<= 0.3 (met). Caveats: the backtest has no manual QB1 overrides, so live gain is smaller (it covers weeks the override is missing
or late, e.g. PHI week 6); the weights 0.62/0.35/0.03 come from the older, larger unresolved set. Undo: remove the flag.

**`v2_venue_mult`: INCONCLUSIVE, stays unshipped.** START-ALL 7.594 -> 7.594 (0.000, CI [-0.008, +0.008], 31-29 weeks), START-QB
+0.014, START-TE +0.011, START-WR -0.006, START-RB -0.003; bar (START-ALL <= -0.003) not met. Backlog M7 closed.

**M2, current-season weights per stat: rejected as a broad lever.** Offline sweep of every group's blend weight (k_eff x 0.33 to 3,
`scripts/eval_stat_k_sweep.py`, 36,865 player-weeks, exact re-score through the shipped late steps): (1) the hint that WR targets
are under-weighted is not there: WR targets best scale 1.0 (0.5-0.75 at 6+ games gains under 0.2% MSE), and trusting the current
season sooner (scale 0.5) makes WR/TE receptions and yards worse in 0 of 5 seasons; (2) slowing the blend helps a little in places
(TE receiving yards x2: dRMSE -0.011, CI [-0.019, -0.002], 5 of 5 seasons; WR yards x2 -0.005; RB rushing yards x0.33 -0.013), but
choosing each group's best scale on four seasons and applying all of them to the fifth is worse than doing nothing (+0.007 START-ALL
mean, better in 1 of 5), so those single-group wins are selection noise across 18 groups x 6 scales. (An earlier version of this
held-out step picked "no change" because it summed squared error over pools of different sizes; fixed to per-row error.) The one
candidate left is TE receiving yards K x2 (STAT_K_BY_POS TE receiving_yards 3 -> 6), worth at most about -0.002 START-ALL; not run.

**Re-run of the 10-19 read-only checks on the fresh board file (current model): same conclusions.** TD levels WR +4.8%, TE -4.3%, RB 0.0%,
QB +2.7%; QB passing yards 300+ run +12.8% and the top-end shrink gains 0.84 yards RMSE in 5 of 5 held-out seasons; Starter-tier band
coverage in range (held-out below-P10 8-12%, P90 89-92%); band width: tier 2.076, heuristic 2.089, personalized 2.098 (below-P10
15.4%). One change: the yardage slopes of actual on projected are now WR 0.93 and RB rushing 0.95 (top-end yardage, shipped since the
old dump, removed most of that over-dispersion); still over-dispersed: QB passing yards 0.71, QB rushing 0.80, RB receiving yards 0.70,
TE yards 0.76, receptions 0.75-0.83, TDs 0.33-0.73.


### 2026-10-20 - SHIPPED: `v2_qb1_probable_starter_fallback` (DEFAULT_FEATURES = 58)

User: "Great all good on commit. Turn on QB fallback". Added to DEFAULT_FEATURES on the pre-set bar met in full and a harness verdict of
SHIP-ELIGIBLE (result entry above). Live effect: a team whose QB room is unresolved but has a QB not listed out is projected from a
probability-weighted guess (the board warning names the QBs and percentages and keeps the jump buttons); PHI week 6 (Hurts Out,
Dalton 0.0) is the case it fixes. Undo: remove the flag from DEFAULT_FEATURES. Test: `tests/test_qb1_probable_starter.py`.


## 2026-10-20 - `v2_expected_points_luck` (CANDIDATE, pre-set bar written BEFORE the harness run; backlog N1)

User: "do the luck correction harness". **What it is.** nflverse ff_opportunity gives each player-game the points his touches were
worth given their context (target depth, field position, down and distance); luck = actual minus expected points. On the shipped
board the miss moves against earlier-games luck: WR -0.18 points per point of mean per-game luck (every season, CI [-0.26, -0.10]),
TE -0.16 (4 of 5 seasons), QB -0.16 but a QB correction made START-QB worse held out, RB nothing (-0.06, CI spans 0). Re-measured
on the current-model board file (2026-10-20) with the identical result as the 10-19 first read. The flag adds
`b x luck_pg` to the finished point total of WR (b = -0.18) and TE (b = -0.16), where luck_pg is the mean of actual minus expected
over his earlier games this season (regular-season weeks before the target week only), after the Questionable cut, the place it was
measured. No games-played shrink: K = 0 was best held out (K = 4 and 8 only lost gain). A player with no expected-points row yet is
left alone; sidelined and zero rows are left alone. Points total only: the stat line is untouched. Under Half-PPR/Standard the
reception part of luck is scaled to the mode. The decomposition shows a "Usage vs results" row. Code: `data/expected_points.py`
(cached weekly feed, 6 h refresh for the live season, as-of luck table), `apply_expected_points_luck` in
`data/weekly_projections.py`, the row in `ui/tabs/rankings.py`; tests `tests/test_expected_points_luck.py` (8). Checked end to end
on 2025 week 8 (flag off vs on, same code): only WR 124 and TE 71 rows change, largest move 1.04 points, all 195 equal the hand
calculation. Also fixed: seasons through 2020 have 17 weeks, so their finished cache files must not look partial (they would have
refetched every 6 h); one test added.

**Offline expectation (held out by season, b fit on the other four, 2022-2025 weeks 3-17, `scripts/eval_expected_points.py --board`):**
START-ALL -0.0055 [-0.013, +0.001], START-WR -0.0102, START-TE -0.0100, ALL -0.0045 [-0.009, -0.000], better in 4 of 4 seasons, 33-27
weeks, bias -0.174 -> -0.207. This is the honest size of the effect: the harness run below uses b fit on ALL five seasons (the two
constants were fit on the same rows it scores), so expect it to read a little better than the held-out figure.

**Pre-set bar (written before the harness run).** Ship-eligible only if, on harness v2 (2022-2025 weeks 3-17, injury/reserve replay,
base arm = DEFAULT_FEATURES (58)): verdict not REJECT; START-ALL dRMSE <= -0.003; START-WR and START-TE each <= 0; START-QB and
START-RB each within +0.010 (unchanged by construction); bias growth within the harness limit (0.3). Caveats to state with any
result: nflverse's expectation model is trained on all seasons, so past-season expected points are in-sample for it; the clean check is
the live 2026 weeks (an out-of-sample read is added once the harness is done). Shipping into DEFAULT_FEATURES needs the user's sign-off.

**Out-of-sample read on the live 2026 weeks (2026-10-20, weeks 3-6, each player's last pre-kickoff board from `data/ledger`, luck from the
2026 ff_opportunity feed, b fixed at the 2021-2025 fit, not scored by the harness).** Slope of the miss on luck: WR -0.194 (n = 467; the
2021-25 fit was -0.18), TE -0.458 (n = 263; larger than -0.16, noisy). On the paired START pool (WR + TE, 308 rows that also have a
market line): model 7.691 -> 7.617 with the correction (WR 7.694 -> 7.625, TE 7.683 -> 7.594), market 7.406, so the WR/TE gap to the
market narrows from 0.285 to 0.211. Four weeks, directional only; mean absolute correction 0.38 points on the 892 rows it touches.


### 2026-10-20 - `v2_expected_points_luck` harness result: pre-set bar met in full, harness verdict INCONCLUSIVE, NOT turned on

Harness v2, 2022-2025 weeks 3-17, injury/reserve replay, base arm = DEFAULT_FEATURES (58): START-ALL RMSE 7.611 -> 7.605 (-0.007, CI
[-0.015, +0.000], 33-27 weeks), START-WR 7.827 -> 7.814 (-0.013, CI [-0.030, +0.002], 35-25), START-TE 6.631 -> 6.621 (-0.010, CI
[-0.026, +0.005], 37-23), START-QB and START-RB 0.000 (untouched by construction), ALL 6.165 -> 6.160 (-0.005, CI [-0.010, -0.000]);
pairwise accuracy unchanged; bias growth +0.032 (START-WR bias -0.160 -> -0.224, START-TE -0.571 -> -0.615: the correction lowers WR/TE a
little on average, since the players with expected-points rows ran slightly ahead of expectation). Verdict INCONCLUSIVE (the START-ALL
interval touches 0). Bar: not REJECT (met), START-ALL <= -0.003 (met), START-WR and START-TE <= 0 (met), QB/RB within +0.010 (met), bias
growth <= 0.3 (met). The coefficients were fit on all five seasons, so this is mildly in-sample; the held-out figure is START-ALL -0.0055.
Same footing as `v2_season_anchor` and `v2_qb_td_blend`, which shipped on a met bar with an INCONCLUSIVE harness verdict. Shipping needs
the user's sign-off; on shipping it joins POST_CALIBRATION_FEATURES.

### 2026-10-20 - Calibration audit (read only)

Which factors and weights were never tuned on the current harness: see `docs/improvement_backlog.md` section C (C1-C16). The largest:
the PFF alignment WR/TE matchup (its shrinkage, clip and confidence weights are labelled "starting defaults, not fitted" in the code and it
has no recency weighting), DEFENSE_PRIOR_GAMES doing two jobs (neutral games inside every profile and the current-vs-last-season blend
weight) that were only ever swept together, and defense recency reusing the player decay.


### 2026-10-20 - SHIPPED: `v2_expected_points_luck` (DEFAULT_FEATURES = 59)

User: "turn it on". Added to DEFAULT_FEATURES and to POST_CALIBRATION_FEATURES (it acts on the finished total, so a calibration dump
must not record it) on the pre-set bar met in full (result entry above; harness verdict INCONCLUSIVE, the same footing the season
anchor and the QB TD blend shipped on). Live effect: every WR/TE with expected-points rows earlier this season moves by -0.18 (WR) or
-0.16 (TE) times his mean per-game luck, typically under half a point; the decomposition shows it as "Usage vs results". The 2026
expected-points feed is cached in `data/cache/ff_opportunity_2026.parquet` and refreshed after 6 h; when the feed is unreachable the
step is skipped. Undo: remove the flag from DEFAULT_FEATURES and POST_CALIBRATION_FEATURES.


## 2026-10-20 - Calibration audit, first results: C10 role-confidence direction (CANDIDATE, pre-set bar below), C11 closed

User: "turn it on and start the next steps" (the calibration audit, backlog section C). Read from the 2021-2025 stat-blend capture
with `scripts/eval_blend_modifiers.py` (k_eff rebuilt from the shipped formula matches the traced weight to rounding, median gap 0.003;
blend re-scored exactly; points through the shipped late steps; paired START pools; weekly bootstrap CI).

**C10, role confidence on the blend weight (K_EFFECTIVE_RANGE 0.7-1.3): backwards for WR/TE receiving.** START-ALL dRMSE by range (lo, hi):
mirrored (1.3, 0.7) -0.0046 [-0.0081, -0.0013] 5/5 seasons; (1.15, 0.85) -0.0039; no effect (1.0, 1.0) -0.0029 [-0.0049, -0.0011] 5/5;
(0.85, 1.15) -0.0017; shipped 0; wider (0.5, 1.5) +0.0031, (0.3, 1.7) +0.0080: a clean monotone dose-response. Mirrored for WR/TE only:
-0.0049 [-0.0077, -0.0023], WR -0.0079, TE -0.0125, 5/5 seasons, QB and RB untouched (mirroring RB made it +0.0011 worse). It is not just
"slower for starters": role confidence is spread wide (WR/TE receiving rows: 10th pct 0.07, median 0.50, 90th 0.86), and a plain slower
WR/TE receiving blend (K x1.5 / x2 / x3) gave -0.0033 / -0.0040 / -0.0034 with wider intervals and 3-4 of 5 seasons. Reading: an
established role makes last season's rate a good guide (same role, bigger sample), while an uncertain or changing role is better read
off this season. No new number: the candidate mirrors the shipped range. Built as `v2_role_confidence_reversed_wrte` (WR/TE targets,
receptions, receiving yards; TD rates through xTD keep the shipped direction), `tests/test_role_confidence_reversed.py` (3).

**C11, role-change speed-up (ROLE_CHANGE_K_REDUCTION 0.5, QB/WR/TE targets and rushing attempts): no effect, closed.** Stat-level RMSE
of WR/TE targets 2.4439-2.4444 and QB rushing attempts 2.7484 at every reduction from 0 to 1; only 2.8% of blend rows carry a
role-change confidence above 0.05.

**Pre-set bar for `v2_role_confidence_reversed_wrte` (written before its harness run).** First confirmed offline on the fresh
current-model capture (`.sweeps/defense_capture.parquet`, DEFAULT_FEATURES 59), then ship-eligible only if, on harness v2 (2022-2025
weeks 3-17, injury/reserve replay, base arm = DEFAULT_FEATURES (59)): verdict not REJECT; START-ALL dRMSE <= -0.003; START-WR and START-TE
each <= 0; START-QB and START-RB each within +0.010; bias growth within 0.3. Shipping needs the user's sign-off.


### 2026-10-20 - Calibration audit C2-C5 (defense-allowed profile): the shipped settings hold; C10 confirmed on the fresh capture

`scripts/capture_stat_blend_traces.py --defense-variants` (2021-2025 weeks 3-17, DEFAULT_FEATURES 59; boards identical to a plain
build, the shipped ratings replayed exactly from the recorded variants) and `scripts/eval_defense_variants.py` (a player's matchup
multiplier moves by the change in his opponent's overall rating, an upper bound where a role rating also feeds it; re-clipped; points
through the shipped late steps; paired START pools; 85% of trace rows movable, the rest are WR/TE PFF-alignment rows, C1). One knob at a
time, START-ALL dRMSE: neutral games this season Kc 4 / 8 / 20: 0.0000 / -0.0001 / +0.0011; recency decay 0.75 +0.0017 (CI excludes 0,
worse), 0.95 -0.0004 (3/5); last-season neutral games Kp 4 / 20: +0.0014 / +0.0002; late-season floor 0.6 / 1.0: +0.0003 / -0.0001;
blend games Kb 6 / 20 / 30: -0.0002 / +0.0012 / +0.0025; matchup strength 0.5 / 0.75 / 1.25: +0.0026 / +0.0005 / +0.0010. The three jobs
of DEFENSE_PRIOR_GAMES apart (Kc x Kp x Kb, 48 settings): best -0.0004 (CI [-0.0015, +0.0008], 3/5). Nothing beats the shipped settings
beyond noise, and matchup strength is right as shipped (weaker and stronger are both worse), so the defense profile is now verified at
about its best: C2-C5 CLOSED, no change. No held-out grid was run (it would only choose noise).

C10 on the fresh capture (current defaults incl. the luck correction): mirrored range for WR/TE targets/receptions/yards START-ALL
-0.0038 [-0.0066, -0.0011], 4/5 seasons, WR -0.0051, TE -0.0128, QB/RB 0 (the earlier capture read -0.0049; the luck correction now
takes part of the WR signal). The same monotone pattern over all seven ranges. Harness run queued behind the C1 capture, against the bar
written above (START-ALL <= -0.003).


### 2026-10-20 - Calibration audit C1 (PFF alignment WR matchup): no robust gain, closed; TE scheme channel split out (C1b)

`scripts/capture_stat_blend_traces.py --alignment-variants` (2024-2025 weeks 3-17, the seasons with PFF weekly exports; boards
identical to a plain build; the shipped multiplier replayed exactly; every WR row joined by player) and
`scripts/eval_alignment_variants.py` (unclipped multiplier per variant, then clip and strength offline; points through the shipped late
steps; paired START pools). One knob at a time, START-ALL dRMSE: this-season shrinkage 1 / 2 / 8 / 12 / 20 games (shipped 4): +0.0020 /
+0.0009 / -0.0005 / -0.0005 / -0.0001; prior-season weight 0 / 0.4 (shipped 0.2): 0.0000 / +0.0001; final clip 0.82-1.22 / 0.88-1.14
(shipped 0.75-1.30): -0.0008 [-0.0020, +0.0002] 2/2 / -0.0015 1/2; strength 0.5 / 0.75: -0.0009 / -0.0011 [-0.0037, +0.0014] 2/2. Best of
the 162-point grid -0.0021 (CI spans 0); chosen on one season and scored on the other: -0.0012 (2024) and +0.0011 (2025). The "starting
defaults" are not hurting and two seasons cannot pick anything better; the only consistent hints (a clip matching the broad matchup's
0.82-1.22, a 0.75 strength) are worth under 0.0011. CLOSED; revisit when more PFF weekly seasons exist. TE: its receiving matchup comes
from the man/zone SCHEME multiplier (it replaces alignment wherever scheme evidence exists), so the alignment test barely touches TE;
the scheme channel's own settings (shrinkage, prior weight 0.40) are a separate item, C1b.


### 2026-10-20 - C10 harness result: `v2_role_confidence_reversed_wrte` meets its pre-set bar (awaiting sign-off)

Harness v2 (2022-2025 weeks 3-17, injury/reserve replay, base arm DEFAULT_FEATURES (59), candidate added; log
`.sweeps/harness_role_confidence_reversed_2022-2025_wk3-17.log`). VERDICT (add): SHIP-ELIGIBLE. dRMSE:

| Pool | n | RMSE | dRMSE [95% CI] | weeks better-worse |
|---|---|---|---|---|
| START-ALL | 8109 | 7.624 -> 7.620 | -0.004 [-0.007, -0.001] | 40-20 |
| START-WR | 3234 | 7.843 -> 7.835 | -0.008 [-0.014, -0.003] | 37-23 |
| START-TE | 1172 | 6.662 -> 6.655 | -0.007 [-0.016, +0.001] | 32-28 |
| START-RB | 2321 | 7.628 -> 7.628 | 0.000 [-0.002, +0.002] | 29-31 |
| START-QB | 1382 | 7.506 -> 7.506 | 0.000 | 0-0 |
| ALL | 18577 | 6.160 -> 6.158 | -0.002 [-0.004, -0.001] | 36-24 |

Against the bar: verdict not REJECT (SHIP-ELIGIBLE), START-ALL -0.004 <= -0.003, START-WR -0.008 and START-TE -0.007 both <= 0, START-QB
and START-RB 0.000 (within +0.010), bias growth +0.002 (within 0.3): every condition met. The harness agrees with the offline re-score
(-0.0038 START-ALL, WR and TE carrying it, QB/RB untouched). START-WR pairwise accuracy +0.001 (CI excludes 0); TE bias -0.655 -> -0.658
(a 0.003 drift, inside the bar). Not shipped yet: promoting it to DEFAULT_FEATURES needs the user's sign-off.


### 2026-10-20 - SHIPPED `v2_role_confidence_reversed_wrte` (DEFAULT_FEATURES = 60)

User: "yes ship it", after the harness result above met the pre-set bar in full. For WR/TE targets, receptions and receiving yards the
role-confidence range on the blend K is mirrored (an established role leans more on last season, an uncertain one trusts this season
sooner); TD rates, QB and RB keep the shipped direction. No new number. It acts before the points line, so it is a calibration input
(in CALIBRATION_INPUT_FEATURES) and the WR/TE lines take it in at their next re-fit; the harness gain (START-ALL -0.004, WR -0.008,
TE -0.007) was measured with the current lines. Test suite 841 passed. Undo: remove the flag from DEFAULT_FEATURES.

Note for C14: the expected-TD capture now running was started on the 59-flag defaults (before this ship). C10 does not touch TD rates,
so the TD-blend comparison is unaffected apart from the small change in the receiving-yard points around it.


### 2026-10-20 - Calibration audit C14 (touchdown-rate blend): no robust gain, closed; RB lean-on-xTD hint parked; C8 covered

`scripts/capture_stat_blend_traces.py --xtd-variants` (2021-2025 weeks 3-17, DEFAULT_FEATURES 59; boards identical to a plain build;
46,715 TD rows; the shipped TD rates replayed from the recorded inputs to 1e-16) and `scripts/eval_td_variants.py` (points through the
shipped late steps, paired START pools, weekly bootstrap CI). Per group (RB rushing, RB receiving, WR receiving, TE receiving, QB rushing),
one knob at a time, own-rate K x0.5 / x2 / x4, expected-TD K x0.5 / x2 / x4, last season's TD weight 0.4 / 1.0 (shipped 0.7):
- WR, TE, QB: nothing beyond noise (every position dRMSE within +-0.005, START-ALL within +-0.001, mixed seasons).
- RB, both TD types point the same way: lean more on expected TDs (xTD K x4: rushing START-RB -0.0095, receiving -0.0029, 4/5) and less on
  last season's TDs (0.4: rushing -0.0043 [-0.0073, -0.0015], receiving -0.0014 [-0.0024, -0.0005], 5/5).
- Joint leave-one-season-out over all five groups: -0.0011 START-ALL, better in 2 of 5 (the WR/TE/QB choices are noise).

RB follow-up (`scripts/eval_td_rb_followup.py`, both RB groups moved together, grid extended to pure xTD): best START-RB -0.017
(xTD K x4-8, last-season weight 0.2; START-ALL -0.005), but EVERY setting is worse in 2022 and 2023 (+0.003 to +0.010 START-ALL) and better
in 2021, 2024, 2025; held out by season -0.0030 START-ALL, 3 of 5. Leaning on xTD also lowers the RB TD level: startable RBs' projected
rushing TDs now match actual (0.421 vs 0.421 per game), and xTD-heavier settings give 0.39-0.40 (START-RB bias -0.08 -> -0.20). Keeping the
shipped level with one scale per stat changes neither the gain nor the season split. On harness seasons (2022-2025) the expected effect is
about -0.001, short of any bar, so no harness run. CLOSED, no change; parked as a watch item (re-check when 2026 adds a sixth season).
Not covered by this capture (parts of how last season's TD rate is built): two-year TD weight 0.30 and band, credibility K, one-season
cap 0.70, longevity bonus, xTD share K 4 (C14b, low priority).

C8 (pace): no sweep needed. The opponent-pace weight is capped at PACE_ALPHA_CAP 0.15 (measured: team-game slope +0.136, t 3.4), which
binds from a defense's second game, so PACE_PRIOR_GAMES almost never acts, and PACE_CLIP 0.85-1.15 times 0.15 is at most +-2.3%.


### 2026-10-20 - Calibration audit C9 (within-season recency, RECENCY_DECAY 0.85): verified at its optimum, closed

`scripts/capture_stat_blend_traces.py --recency-variants --xtd-variants` (2021-2025 weeks 3-17, DEFAULT_FEATURES 60; boards
identical to a plain build; every player's current-season rate re-computed under decays 0.70-1.0, the shipped one matching the traced
rate to 3-decimal rounding) and `scripts/eval_recency_variants.py` (the blend's game count is the raw count, so only the current rate
moves: blended' = blended + w x (cur' - cur), and for rushing/receiving TDs the expected-TD step passes c x that; 179,911 of 191,222
trace rows moved; points through the shipped late steps, paired START pools). START-ALL dRMSE, one decay everywhere: 0.70 +0.0075,
0.75 +0.0027, 0.80 +0.0002, 0.90 +0.0024, 0.95 +0.0078 (CI excludes 0, worse), 1.0 (flat season average) +0.0158 (CI excludes 0,
worse). One position at a time, no decay beats 0.85 beyond noise (best: RB 0.75 -0.0036 [-0.0147, +0.0081], TE 0.90 -0.0018, WR 0.80
-0.0001); by stat family the same. Each position's decay chosen on four seasons and scored on the fifth: +0.0028 START-ALL, better
in 2 of 5. The shipped 0.85 sits at the bottom of a clear U (the earlier "no signal" sweep is now a measured optimum). CLOSED, no
change. (Volume stats - targets, attempts - carry no points while every stat is a direct rate, so the points test reads them as 0.)


### 2026-10-21 - Capture data guard: a failed snap-count download invalidated the first C6/C7 matchup capture

The first `--matchup-variants` capture (2026-10-20 22:51 - 10-21 00:36) did not match a plain build from 2022 on: 2022 snap counts
(downloaded from nflverse with no disk cache; any failure returns an empty table silently) were lost mid-run, so every 2022 player
had snap share 0 and the snap-based partial-game exclusions were off (snap coverage 0.6% vs 95% in every other capture), and the
same in-process data moved 2023 (2022 as last season) and 2024 (two seasons back); 2025's small difference fits its download
top-up failing too. Diagnosed by rebuilding 2022 week 3 with no hooks: identical to the recency capture, so the C9 result (and
the earlier TD/defense captures, whose snap coverage is normal and which differ from a plain build only where C10 moved WR/TE)
stand. The capture script now reads snap counts through a disk cache (`.sweeps/snap_cache`), retries, and stops rather than
capture degraded boards (a guarded build of 2022 week 3 is identical to the plain one). The bad matchup output and the QB-blend
capture that had just started without the guard were moved to `.sweeps/stale` and both re-run. Backlog D9 proposes the same cache in
the app's loader for completed seasons.


### 2026-10-21 - Calibration audit C6 + C7 (role overlay on the matchup, defense blowout handling, RB offense prior): no change, closed

Guarded re-run of `scripts/capture_stat_blend_traces.py --matchup-variants` (2021-2025 weeks 3-17, DEFAULT_FEATURES 60; snap coverage
normal every season; boards identical to the recency capture for 2021-2024 and to a plain build for 2025 week 8) and
`scripts/eval_matchup_variants.py` (each player's forward matchup multiplier recorded under every variant; QB passing from the
variant overall ratings; a row moves only where the board used that multiplier: 167,741 of 191,222 trace rows; points through the
shipped late steps, paired START pools). START-ALL dRMSE [CI], seasons better:
- C6 role overlay K (shipped 10): 2.5 +0.0033 [+0.0001, +0.0063] (worse), 5 +0.0013, 20 -0.0006, 40 -0.0008, overlay off -0.0010
  [-0.0033, +0.0015], 3 of 5. A weaker overlay helps only in 2021-22 (-0.004 / -0.006 off) and hurts in 2023-24 (+0.003 / +0.001); WR
  -0.003 vs TE +0.003 when off. Not robust; the role overlay adds little either way.
- C7 blowout discount (shipped 0.5 on a defense's 28+ point games, RB/QB/TE): drop those games +0.0008, 0.25 +0.0004, 0.75 -0.0002,
  no discount -0.0004 [-0.0013, +0.0005]; margin 21 +0.0006, 35 -0.0005 [-0.0012, +0.0001]. Every setting within +-0.0008.
- C7 RB offense prior games (shipped 6): 3 -0.0002 [-0.0003, -0.0000], 12 +0.0002. Negligible.
CLOSED, no change.

C9 check on clean data: the recency capture's 2025 top-up snap download had partly failed (2025 snap coverage 0.962 vs 0.964; 244
of 7,540 2025 rows slightly off, mostly TE snap shares). Re-scored on 2021-2024 only, the same U: 0.75 +0.0020, 0.80 0.0000, 0.90
+0.0025, 0.95 +0.0078, 1.0 +0.0158 START-ALL. The C9 result stands.


### 2026-10-21 - Calibration audit C13 (QB1 prior-rate blend, data/qb_volume_blend.py): no change, closed

`scripts/capture_stat_blend_traces.py --qb-blend-variants --xtd-variants` (guarded; 2021-2025 weeks 3-17, DEFAULT_FEATURES 60; boards
identical to the matchup capture; 1,855 QB1-weeks, every QB1's replaced prior rate recorded per stat and matching the traced prior,
passing TDs after the 25% pull to the league rate) and `scripts/eval_qb_blend_variants.py` (the prior enters with weight 1 - w; points
through the shipped late steps, paired START pools). START-QB dRMSE [CI], seasons better:
- style K (pass/rush split, shipped 10): 5 +0.0008, 20 -0.0006, 40 -0.0012 [-0.0030, +0.0005], 5 of 5 - consistent but worth 0.0002
  START-ALL.
- volume K (own vs team dropbacks, 60): 30 / 120 / 240: +0.0012 / -0.0002 / +0.0006, mixed seasons.
- pass efficiency K (100): 50 +0.0070 (worse); 200 -0.0046, 400 -0.0057 [-0.0225, +0.0095], 3 of 5: large gains in 2021 and 2025 and
  losses in 2023-24 (+0.016 at 400). Not robust.
- rush efficiency K (5), rush TD K (40), starter floor (20): all within +-0.0024, mixed.
Nothing clears noise or comes close to a harness bar (START-ALL within +-0.0012 for every setting). CLOSED, no change; the style-K
direction (5/5, tiny) is noted, not worth a run.


### 2026-10-21 - Calibration audit C1b (PFF man/zone scheme TE matchup): no robust gain, closed

`scripts/capture_stat_blend_traces.py --scheme-variants` (2024-2025 weeks 3-17, DEFAULT_FEATURES 60; boards identical to the QB-blend
capture; 8,065 TE receiving rows on the scheme multiplier, the shipped setting replayed exactly) and `scripts/eval_scheme_variants.py`.
One knob at a time, START-TE dRMSE: this-season shrinkage 1 / 2 / 8 / 12 / 20 games (shipped 4): +0.0062 (CI excludes 0, worse) /
+0.0034 (worse) / -0.0029 / -0.0042 / -0.0030; prior-season weight 0 / 0.2 / 0.6 (shipped 0.4): +0.0091 / +0.0045 / -0.0050 [-0.0113,
+0.0010]; clip 0.85-1.15 / 0.80-1.22 / 0.95-1.05 (shipped 0.90-1.10): -0.0010 / +0.0001 / +0.0080; strength 0.5 / 1.5: +0.0097 /
+0.0023. Best of the 288-point grid (shrinkage 20, prior weight 0.6, strength 1.5) -0.0137 START-TE [-0.0389, +0.0119], START-ALL
-0.0018; chosen on one season and scored on the other: -0.0074 (2024) and +0.0259 (2025). The only consistent hint is more
shrinkage and more prior weight (both seasons, CIs span 0). CLOSED, no change; revisit with more PFF weekly seasons (with C1).


### 2026-10-21 - Calibration audit C16 (injured-teammate redistribution): strength at its five-season optimum; recent seasons want more (W5)

Offline from the QB-blend capture's traces (2021-2025 weeks 3-17, DEFAULT_FEATURES 60): each row's vacancy step (`vacancy_delta`,
the stat a player gains or loses from teammates' absences; 76,118 of 191,222 trace rows move) scaled by a strength s, points through
the shipped late steps, paired START pools. START-ALL dRMSE by s, all positions: 0 (no redistribution) +0.0751 [+0.0521, +0.0986],
0.5 +0.0202, 0.75 +0.0058, 1.25 +0.0018, 1.5 +0.0124. Redistribution is a large, real gain and the shipped strength is the
five-season optimum. By season, though, the split is systematic: 2021-22 prefer weaker (0.75: -0.012 / -0.008) and 2023-25 prefer
stronger (1.25: -0.011 / -0.009 / -0.007; 1.5: -0.018 / -0.010 / -0.004), the same for RB, WR and TE separately (QB ~0). Not a data
artifact that shows on the board: players marked Out who played are 0.0-0.2% every season, Questionable shares are similar, and 2021's
extra Reserve rows are the COVID list. No change (a strength chosen on four seasons swings with whichever pair is held out); parked
as watch item W5. The survival weights and growth cap were not swept one by one (this strength test covers their combined size).


### 2026-10-21 - Calibration audit C15 (partial-game history exclusions): on/off harness, pre-set bar

The partial-game filter (`annotate_player_history_participation`: QB splits, abrupt established-role exits, paired partial
replacements, severe blowout rest; thresholds 0.65 / 0.50 / 0.60 snap share and 28 points / 0.65 / 0.75, all hand-set) decides which
past games count everywhere in a build, so it cannot be re-scored from traces. Built `v2_no_history_exclusions` (CANDIDATE, off by
default; every recorded game counts in current, last and two-seasons-back history), `tests/test_no_history_exclusions.py` (2), and
run as an add-candidate on harness v2 (2022-2025 weeks 3-17, injury/reserve replay, base arm DEFAULT_FEATURES (60)), through
`scripts/run_guarded_harness.py` (the snap-count guard of the captures, so a failed download cannot degrade the run).

**Pre-set bar (written before the run).** The filter stays as shipped (VERIFIED) unless switching it off is SHIP-ELIGIBLE with
START-ALL dRMSE <= -0.003, no position's START dRMSE above +0.010, and bias growth within 0.3. If switching it off is worse (START-ALL
> 0 with a CI excluding 0) the filter is verified as helping; anything in between is recorded as "no measurable effect" and the
filter stays (it was built for reported live cases). Any change to DEFAULT_FEATURES needs the user's sign-off.


### 2026-10-21 - D9 shipped: snap counts cached on disk (data fix, not a model flag)

User: "i think we can keep a local cache for snap counts". `data/loaders.py` `_load_snap_counts_raw` now reads nflverse snap counts
through `data/cache/snap_counts_{year}.parquet` with the injury-report contract (finished season read from disk and never
downloaded again; partial season refreshed when older than 6 h; a failed or empty refresh keeps the cached copy; never raises).
Output is unchanged when the download works: the snap table built from the cache equals the downloaded one for 2021-2025, and
2026 is cached and refreshing. `tests/test_snap_counts_cache.py` (6). The running app picks it up on its next restart.


### 2026-10-21 - Calibration audit C15 result: the partial-game history filter stays (switching it off hurts TEs)

Harness v2 (2022-2025 weeks 3-17, injury/reserve replay, base DEFAULT_FEATURES (60), snap-guarded) with `v2_no_history_exclusions`
added: VERDICT INCONCLUSIVE. START-ALL 7.596 -> 7.603 (+0.007, CI [-0.012, +0.025], 24-36 weeks), START-TE +0.047 (CI [+0.010, +0.087],
21-39 weeks), START-WR +0.009, START-RB +0.002, START-QB -0.027 (CI [-0.096, +0.037]); bias growth +0.204 (every position projected
lower with the excluded games counted). Against the pre-set bar: switching the filter off is not SHIP-ELIGIBLE and is worse overall,
clearly so for TEs, so the filter stays as shipped; the QB lean (counting QB-split games) is inside noise. Its thresholds were not
swept (each setting would be its own harness run); the on/off check shows the mechanism earns its place. CLOSED.
(Pool sizes differ between harness runs because the START pool is the union of both arms' top players, so a candidate that moves
projections more widens it; base RMSEs are comparable within a run, not across runs.)


### 2026-10-21 - C13 follow-up: QB pass/rush split K (QB_STYLE_BLEND_K 10): candidate K = 80, pre-set bar

User (2026-10-21): the style-K hint is "worth following up on... these small benefits are important at this stage". Extended capture
(`capture_stat_blend_traces.py --qb-blend-variants --qb-style-grid --xtd-variants`, guarded, 2021-2025 weeks 3-17, DEFAULT_FEATURES
60) re-scored with `scripts/eval_qb_blend_variants.py` (K 40 reproduces the first capture's -0.0012 exactly). START-QB dRMSE, seasons
better: 40 -0.0012 5/5, 60 -0.0014 5/5, 80 -0.0017 [-0.0044, +0.0009] 5/5, 120 -0.0020 4/5, 160 -0.0022 4/5, 240 -0.0024 3/5. The gain
keeps growing but stops holding in every season past 80, so the candidate is K = 80 (`v2_qb_style_blend_k80`, off by default;
`tests/test_qb_style_blend_k80.py` (2)). START-ALL effect about -0.0003 (QB only).

**Pre-set bar (written before its harness run).** Harness v2 (2022-2025 weeks 3-17, injury/reserve replay, base DEFAULT_FEATURES (60),
snap-guarded): verdict not REJECT; START-QB dRMSE <= -0.001 and START-QB better in at least as many weeks as worse; START-RB, START-WR
and START-TE each within +0.002; START-ALL <= 0; bias growth within 0.3. (The usual START-ALL <= -0.003 cannot apply to a QB-only
change worth ~0.0003 overall; the user asked for small, consistent gains.) Shipping needs the user's sign-off.


### 2026-10-21 - App speed pass: output-neutral caching inside the board build (no model change)

At the user's request (navigation speed; see docs/app_audit_2026-10-21.md). Changes inside the build path are pure speed: the four
weekly PFF loaders memoized in-process and on disk (keyed by arguments, PFF file sizes/mtimes, schedule matchups, the module file
and its constants), per-table column maps for the per-player PFF lookups, an in-process memo of the partial-game history filter,
Deep Dive records from one object array, scalar player-ID cleaning. Verified identical to the committed code on a live board (2026
week 7) and a harness-style board (2025 week 8, replay on): every board number equal, every explanation record equal apart from
row order in two Deep Dive logs (the display sorts by week) and last-digit float noise in one display field. A 2026 data fix rides
along (rows with no player_id dropped from the nflverse weekly-stats download, as the local-file path already did): every board
number unchanged. Live rebuild after an override ~107 s -> ~20 s; harness/capture builds speed up the same way.


### 2026-10-21 - C13 follow-up result: `v2_qb_style_blend_k80` fails its pre-set bar, not shipped

Harness v2 (2022-2025 weeks 3-17, replay, base DEFAULT_FEATURES (60), snap-guarded; 46 min with the new build caches): VERDICT
INCONCLUSIVE. START-QB 7.504 -> 7.503 (-0.001, CI [-0.004, +0.003], 29-31 weeks), START-RB +0.001, START-WR +0.001, START-TE +0.002,
START-ALL +0.001 (CI [-0.000, +0.002], 26-34 weeks), bias growth -0.003. Against the bar: START-QB better in fewer weeks than worse
and START-ALL above 0, so it fails; the flag stays a candidate (off). Why the offline re-score (-0.0017 START-QB, 5/5 seasons) did not
carry: it moved only the QB's own stat rows, but a QB1's pass/rush split also sets his team's passing volume, which the pass
catchers' and backs' target shares read (pass-capacity conservation), and those downstream moves cancel the QB gain. Lesson for
the remaining QB knobs: a QB-blend change has to be scored on full builds, not on QB rows alone. CLOSED.


### 2026-10-21 - Model audit, error first (diagnostic, no model change): error budget, residual scan, market gap

User (2026-10-21): offline screening one setting at a time is not efficient; "come up with a plan on how to MOST effectively audit
our model with the data we have" (steps 1-3 approved, plus scikit-learn and per-week harness output). Full write-up:
`docs/model_audit_2026-10-21.md`; scripts `scripts/audit_error_budget.py`, `audit_features.py`, `audit_residual_scan.py`,
`audit_leads.py`, `audit_market_gap.py`. Board: the 2026-10-21 capture's dump (DEFAULT_FEATURES 60), 2021-2025 weeks 3-17, START pool
played 10,072 rows.

- **Error budget** (one piece replaced by its actual, upper bound): team volume removes at most 6.5% of START squared error, the
  player's share 28%, opportunities 37%, non-TD efficiency 26%, TDs 32%. TDs sit at their Poisson floor (0.87-1.22 of their error),
  targets at 0.64, RB carries 0.40. So no TD-level or team-volume work; the reducible error is in player opportunity shares.
- **Residual scan** (gradient boosting on 107 pre-game features, held out by season): half-strength headroom START-ALL -0.033
  [-0.048, -0.018], 5/5 seasons (WR -0.041, TE -0.066, both 5/5; QB/RB about -0.017, CIs span 0); full strength overfits.
  Leads (one held-out linear term vs the board): L1 QB x implied team total START-QB -0.048 (4/5; through passing TDs and rushing
  yards, also week to week within a team); L2 WR last-season target share START-WR -0.025 (5/5; top-quarter WRs +1.0 all season,
  bottom quarter -0.7 to -1.2); L3 rookie RB/WR START-RB -0.016, START-WR -0.015 (4/5; carries +1.7, targets +0.9 per game);
  L4 TE level (targets under in every season, points +0.6 to +1.1 in 2023-25); L5 RB spread -0.008 (5/5); L6 last game's snap
  share RB -0.010 (4/5). Together about the GBM headroom.
- **Market gap** (live 2026 weeks 3-6, paired START pools): model 7.39 vs market 7.12; information slope WR 1.04, TE 0.95, all 0.87
  (FantasyPros the same); the market's edge is WR receptions and yards (swap -0.25 / -0.23); the model's 3+-point disagreements are
  wrong on average in both directions. Most of the live gap is information the backtest features do not contain.

Tooling: `scripts/backtest_component.py` now writes per-week paired metrics of every v2 run to `.sweeps/harness_weekly/`
(`--weekly-csv`, default auto; output-neutral). Next: L2, L1, L3 as named candidate flags, each with a pre-set bar, through the fast
screen (validation running) and the harness.


### 2026-10-21 - Audit lead L1: `v2_qb_implied_td_boost` (CANDIDATE), pre-set bar

From the audit (entry above): a QB's miss still rises with his team's implied total (-1.6 points in the lowest fifth to +1.2 in the
highest, week to week within a team too), through passing TDs and rushing yards. Candidate flag `v2_qb_implied_td_boost` (off): +0.5
on the QB's per-stat game-total exponents for passing TDs (0.27 -> 0.77), rushing TDs (0.24 -> 0.74) and rushing yards (0.19 ->
0.69), shipped clips unchanged (`QB_IMPLIED_ELASTICITY_BOOST`, `tests/test_qb_implied_td_boost.py` (2)). Offline re-score on the
2026-10-21 board through the shipped late steps: START-QB -0.040 [-0.070, -0.011], 5/5 seasons; START-ALL -0.007 (+0.25: -0.026 5/5;
+0.75: -0.041 4/5; adding passing yards too overshoots past +0.25).

**Pre-set bar (written before its fast-screen and harness runs).** Harness v2 (2022-2025 weeks 3-17, injury/reserve replay, base
DEFAULT_FEATURES (60), snap-guarded): verdict not REJECT; START-QB dRMSE <= -0.010 and better in more weeks than worse; START-ALL
dRMSE <= -0.003; START-RB, START-WR and START-TE each within +0.002; bias growth within 0.3. The fast screen (20 weeks) runs first as
a further check of the screen itself; the full harness decides. Shipping needs the user's sign-off.


### 2026-10-21 - Audit lead L3: `v2_fallback_prior_fast_trust` (CANDIDATE), pre-set bar

From the audit: rookie RBs and WRs run +1.3 to +2.2 points per START game under the board (5/5 seasons), carries +1.7 and targets
+0.9 per game. Capture traces show why: with no prior of their own they are blended with the position fallback (the position's
rate times their expected snap share), which for START-pool rookies runs far low (RB carries 7.7-9.1 vs 11.8-13.7 actual and
10.2-12.5 this-season rate; WR targets 5.2-5.9 vs 6.5-7.3), and the in-season blend keeps 21-47% weight on it. Candidate flag
`v2_fallback_prior_fast_trust` (off): K x 1/3 on the non-TD stats of RB/WR/TE rows whose prior is the position fallback
(`FALLBACK_PRIOR_K_SCALE`, `_current_blend_weight(k_scale=...)`, `tests/test_fallback_prior_fast_trust.py` (3)). Offline on the
2026-10-21 capture (receptions/yards/rush yards re-scored; volume stats not, they feed capacity): START-ALL -0.0063 [-0.0104, -0.0030],
4/5 seasons; RB -0.012 (3/5), WR -0.005 (5/5), TE -0.006 (4/5); K x 0.5: -0.0044 (5/5). In a real build the extra rookie volume also
comes out of teammates through capacity and the RB carry budget, so the harness number should be smaller.

**Pre-set bar (written before its fast-screen and harness runs).** Harness v2 (2022-2025 weeks 3-17, injury/reserve replay, base
DEFAULT_FEATURES (60), snap-guarded): verdict not REJECT; START-ALL dRMSE <= -0.003; START-RB and START-WR each <= 0; START-QB and
START-TE each within +0.002; bias growth within 0.3. Shipping needs the user's sign-off.


### 2026-10-21 - Fast screen validated (audit step 5): good for large effects and harms, too coarse for small gains

Harness v2 on 20 fixed weeks (4, 7, 10, 13, 16 of 2022-2025, replay, base DEFAULT_FEATURES (60), snap-guarded), eight flags with
known full-harness results in one run (one base build per week shared by all variants: 75 min for eight variants; a single-flag
full run is 46 min). Log `.sweeps/fast_screen_validation.log`, per-week `.sweeps/harness_weekly/fast_screen_validation_*.csv`.
START-ALL dRMSE, fast screen vs the full harness when the flag was added (ablations flip the sign):

| flag | full harness | fast screen | agrees |
|---|---|---|---|
| `v2_qb1_latest_game_starter` (ablate) | -0.092 | +0.016 [+0.002, +0.032] (START-QB +0.083) | yes |
| `v2_qb1_probable_starter_fallback` (ablate) | -0.028 | +0.013 [-0.012, +0.042] | yes |
| `v2_no_history_exclusions` (add) | +0.007, START-TE +0.047 | +0.012, START-TE +0.067 | yes |
| `v2_qb_style_blend_k80` (add) | +0.001 | +0.002 [+0.000, +0.004] | yes |
| `v2_venue_mult` (add) | 0.000 | -0.001 | yes |
| `v2_role_confidence_reversed_wrte` (ablate) | -0.004 | +0.000 | tie |
| `v2_expected_points_luck` (ablate) | -0.007 | -0.003 [-0.012, +0.008] | no |
| `v2_top_end_yardage` (ablate) | -0.006 | -0.005 [-0.012, +0.002] | no |

The screen's START-ALL CI half-width is about 0.010-0.015, larger than the typical gain (0.003-0.008). Use: it can catch a harm or a
large effect early and compare several variants cheaply, but small candidates go straight to the full harness, and candidates should
share one full run (one base build per week). The two flips are not necessarily screen noise: ablating a shipped flag on today's
base measures what it is worth now (top-end yardage was added on base 54, the luck step on base 58), so both get a full-harness
re-check (step 6) before anything is concluded.


### 2026-10-21 - Audit lead L2 (WR part): `v2_vacancy_lead_share_050` (CANDIDATE) and a step-6 re-check, pre-set bars

`v2_vacancy_lead_share_050` (off): when a WR/TE is out, the room's lead pass catcher gets weight 0.5 of the next man up's in the
vacancy split instead of 0.24 (`RECEIVER_VACANCY_LEAD_SHARE_CANDIDATE` in data/rb_role_allocator.py; the shipped 0.24 came from one
live case in August and was never swept; `tests/test_vacancy_lead_share_050.py` (2)). Offline (audit doc, L2 mechanism): WR1 +0.16
-> +0.04 targets per game, WR2 -0.17 -> -0.13, START-ALL -0.0036 [-0.0071, -0.0002] (4/5 seasons), START-WR -0.008 (3/5).

One full harness run, one base build per week shared by three variants (2022-2025 weeks 3-17, replay, base DEFAULT_FEATURES (60),
snap-guarded), queued after L3:

**Pre-set bars (written before the run).**
- `v2_vacancy_lead_share_050` (add): verdict not REJECT; START-ALL dRMSE <= -0.003; START-WR <= 0; START-QB, START-RB and START-TE
  each within +0.002; bias growth within 0.3. Shipping needs the user's sign-off.
- `v2_top_end_yardage` and `v2_expected_points_luck` (ablate, the fast-screen flips): each stays shipped unless removing it is
  SHIP-ELIGIBLE (START-ALL CI below 0); if so it goes to the user as a removal candidate, not removed automatically.


### 2026-10-21 - L1 result: `v2_qb_implied_td_boost` meets its pre-set bar in full (SHIP-ELIGIBLE, not turned on)

Harness v2 (2022-2025 weeks 3-17, replay, base DEFAULT_FEATURES (60), snap-guarded;
`.sweeps/harness_qb_implied_td_boost_2022-2025_wk3-17.log`, per-week `.sweeps/harness_weekly/v2_qb_implied_td_boost_*.csv`):
VERDICT SHIP-ELIGIBLE. START-QB 7.497 -> 7.449 (-0.048, CI [-0.079, -0.017], 40-20 weeks; pairwise +0.005, CI [+0.000, +0.010]);
START-ALL 7.615 -> 7.607 (-0.008, CI [-0.014, -0.003], 40-20 weeks); START-RB -0.000, START-WR -0.001, START-TE -0.000; whole-pool QB
-0.044; bias growth -0.031 (START-QB bias -0.014 -> +0.162). By season (pooled from the per-week file): START-QB -0.059 / -0.041 /
-0.073 / -0.024, START-ALL -0.010 / -0.007 / -0.014 / -0.005 (2022-2025), better in 4 of 4. The offline estimate (-0.040 START-QB,
-0.007 START-ALL) matched: QB TDs and rushing are end-of-chain, so the re-score was faithful. The 20-week fast screen read -0.003
START-ALL (CI spans 0), consistent with its validation. Against the bar: not REJECT, START-QB -0.048 <= -0.010 with 40-20 weeks,
START-ALL -0.008 <= -0.003, other positions within +0.002, bias growth -0.031: met in full. Shipping needs the user's sign-off.

Open check (does not change the paired result): this run's 2025 base boards differ slightly from fresh rebuilds and from the two
20-week runs (2025 week 4 whole-pool QB RMSE 7.957 here vs 7.996; 2022-2024 identical; today's earlier full runs C15 and K80 have
base QB 7.816 vs 7.821 here). Not reproduced by build order (week 4 alone, after week 3, after 2024 week 16 or 17, with base/variant
alternation: identical), nor by a simulated failure of any one nflverse download (pbp, team stats, schedules, rosters, players,
injuries, ff_opportunity, PFR). Both arms of a week are built back to back in the same process, so the paired delta stands; the L3
and shared L2 runs (same base) will show whether full runs reproduce each other.


### 2026-10-21 - L3 result: `v2_fallback_prior_fast_trust` meets its pre-set bar in full (SHIP-ELIGIBLE, not turned on)

Harness v2 (2022-2025 weeks 3-17, replay, base DEFAULT_FEATURES (60), snap-guarded;
`.sweeps/harness_fallback_prior_fast_trust_2022-2025_wk3-17.log`, per-week CSV in `.sweeps/harness_weekly/`): VERDICT SHIP-ELIGIBLE.
START-ALL 7.613 -> 7.607 (-0.006, CI [-0.009, -0.003], 41-19 weeks); START-RB -0.009 [-0.018, -0.002], START-TE -0.010 [-0.019, -0.002],
START-WR -0.003 [-0.008, +0.002], START-QB 0; whole-pool RB -0.007, TE -0.003, WR -0.002; bias growth -0.011. By season: START-ALL
-0.003 / -0.015 / -0.005 / -0.002 (4 of 4 better); RB, WR and TE each better in 3 of 4. Larger than the offline -0.0063 feared after
the capacity knock-on (it held up: the extra rookie volume was largely real). Fast screen: -0.008 START-ALL (CI [-0.015, -0.001]).
Against the bar: not REJECT, START-ALL -0.006 <= -0.003, START-RB and START-WR <= 0, START-QB 0 and START-TE -0.010 within +0.002,
bias growth -0.011: met in full. Shipping needs the user's sign-off.

**Reproducibility check (L1 entry above) resolved:** this run's base equals the 20-week runs' base exactly (every overlapping week),
fresh rebuilds, and the earlier full runs (whole-pool QB 7.816). Only the L1 full run differs, in every 2025 week from week 3 and
nowhere else: that process loaded some 2025 input differently (most likely a live nflverse download that returned altered data; no
single simulated failure reproduces it). L1's paired comparison used the same inputs in both arms; its 2025 slice (START-QB -0.024)
is being re-run on 2025 alone. Defence to add after tonight's queue: disk copies of the remaining live downloads (play-by-play, team
stats) so a finished season never depends on a download during a run.


### 2026-10-22 - L2 (WR part) result: `v2_vacancy_lead_share_050` meets its pre-set bar (SHIP-ELIGIBLE, not turned on); step-6 re-checks keep top-end yardage and the luck step

One full harness run, shared base (2022-2025 weeks 3-17, replay, DEFAULT_FEATURES (60), snap-guarded;
`.sweeps/harness_l2_lead_share_and_recheck_2022-2025_wk3-17.log`, per-week CSV in `.sweeps/harness_weekly/`).

- `v2_vacancy_lead_share_050` (add): VERDICT SHIP-ELIGIBLE. START-ALL 7.608 -> 7.604 (-0.004, CI [-0.007, -0.001], 35-25 weeks);
  START-WR -0.009 [-0.017, -0.001]; START-TE -0.004 (CI spans 0); QB and RB 0; pairwise START-ALL +0.001; bias growth -0.017. By
  season START-ALL -0.003 / -0.001 / -0.005 / -0.008 and START-WR -0.005 / -0.003 / -0.012 / -0.016 (4 of 4 each). Offline estimate
  -0.0036. Against the bar: not REJECT, START-ALL <= -0.003, START-WR <= 0, QB/RB/TE within +0.002, bias within 0.3: met in full.
  Shipping needs the user's sign-off.
- `v2_top_end_yardage` (ablate): INCONCLUSIVE, removing it +0.002 START-ALL (CI [-0.003, +0.007]); by season +0.010 / +0.000 / -0.003
  / -0.001. Stays shipped (bar: removal only if SHIP-ELIGIBLE).
- `v2_expected_points_luck` (ablate): INCONCLUSIVE, removing it +0.005 START-ALL (CI [-0.002, +0.014]), worse in 4 of 4 seasons
  (+0.015 / +0.002 / +0.004 / +0.001). Stays shipped.
The fast screen's two flips were noise, as its validation said.

**Reproducibility, update:** this run's base matches the L3 run in 2022, 2024 and 2025 and differs in every 2023 week. So it
recurs: in two of tonight's four full runs one whole season came out differently (2025 in the L1 run, 2023 here), always the same
"other" result inside a run, both arms alike. Ruled out: build order in short sequences, Python hash seed (eight seeds identical),
a failed download of any one nflverse source. Paired results stand (both arms share the state within a week); absolute RMSEs can
differ by a season between runs. Next: the harness saves each week's base board so the next occurrence can be diffed player by player.


### 2026-10-22 - L1 2025 re-run, and play-by-play / team stats cached on disk (data fix, no model change)

**L1 on 2025 alone** (`.sweeps/harness_qb_implied_td_boost_rerun_2025_wk3-17.log`): base identical to the normal 2025 (every week
matches the L3 run). START-QB -0.022 (CI [-0.071, +0.031]), START-ALL -0.004 (CI [-0.013, +0.005]); the anomalous run read -0.024 /
-0.005 for the same season. L1's result is unchanged: better in every season on clean inputs.

**D10: the remaining live downloads cached** (`data/loaders.py` `_cached_season_download`, the D9 contract generalised; snap counts
now go through it too): `load_pbp` and the weekly team stats (`_load_team_stats_week`, used by the pace, weekly-plays and
pass-attempts-faced loaders) are saved to `data/cache/pbp_{year}.parquet` / `team_stats_week_{year}.parquet`; a finished season
is never downloaded again, the current one refreshes after 6 h, a failed refresh keeps the copy. Verified output-neutral: a 2025
week-4 harness-style board built while downloading and again reading the cache equals the clean board in every numeric column.
Tests: `tests/test_season_download_cache.py` (3); `tests/test_loaders.py` now runs each test with a temporary cache folder (its fake
seasons would otherwise be saved to data/cache and read by the next test). Full suite 873 passed. This removes live downloads as a
possible cause of the one-season-per-run differences; the harness now also saves every base board, so if it recurs it can be
diffed player by player.


### 2026-10-22 - SHIPPED: `v2_qb_implied_td_boost`, `v2_fallback_prior_fast_trust`, `v2_vacancy_lead_share_050` (DEFAULT_FEATURES = 63)

User: "L1 L2 and L3 all look good to me. Turn them on." Each met its pre-set bar in full on the 60-flag base (result entries above):
L1 START-ALL -0.008 (QB -0.048), L3 -0.006 (RB -0.009, TE -0.010), L2 WR part -0.004 (WR -0.009), all better in 4 of 4 seasons. All
three act before the points line, so they are calibration inputs (CALIBRATION_INPUT_FEATURES follows DEFAULT_FEATURES) and are folded
into the next calibration re-fit; their harness gains were measured with the current v4 lines. Each was tested alone against the
60-flag base, so the combined set gets one confirming harness run (the three removed together vs the 63-flag default). Undo: remove
the flag from DEFAULT_FEATURES. MODEL_FEATURES = 96. The live app needs a restart to pick up the new default (ledger rows carry the new
feature hash).

**Confirming run, pre-set bar (written before it).** Harness v2 (2022-2025 weeks 3-17, replay, base DEFAULT_FEATURES (63),
snap-guarded), one variant with all three removed together (`--ablate-group`, new harness option): the combined ship is confirmed
if removing the three raises START-ALL (dRMSE > 0, CI above 0) and no START position gets better by more than 0.002 when they are
removed. The sum of the single-flag gains is about +0.018; a much smaller number means the three overlap, which goes back to the user.


### 2026-10-22 - Audit lead L2 (TE part): `v2_backup_te_activity` (CANDIDATE), pre-set bar

User: "check on backup TEs which you mentioned run high". On the capture traces (2021-2025 weeks 3-17), the backup TEs' high
projections are not a rate problem: in games with a box score line they run UNDER (TE2 2.15 targets actual vs 1.80 projected, TE3
1.36 vs 0.93). They run high once every game the model expected them to play counts: of TE2/TE3/TE4 rows with availability > 0.5,
9% / 20% / 51% took no offensive snap (inactive, healthy scratch) and 21% / 32% / 26% played snaps without a stat line (nflverse box
scores are stat-triggered; snap counts list every snap-taker). The participation curve keys on snap share over the last four
APPEARANCES, so weeks he did not play never count. By his last snap share: no snaps last game -> 89% take none again; under 15%
-> projected 0.59 targets vs 0.31 actual. The TE room's total is right (7.21 projected and actual per team-week), so the surplus
on the backups is exactly what the TE1 is short (+0.40 under, 5/5 seasons).

`v2_backup_te_activity` (off): a TE below the room leader (rank by expected snap share among non-sidelined TEs) is scaled by
BACKUP_TE_ACTIVITY_BANDS on his offensive snap share in his latest snap-count row this season (none 0.73, special teams only 0.25,
0-15% 0.53, 15-35% 0.85, 35-60% 0.95, 60%+ 1.08; actual / projected targets for those rows 2021-2025, steady by season), folded
into the participation factor; what it takes from the backups goes to the team's TE1 at his own catch rate, yards and TDs per target
(`transfer_te_backup_volume`), so the room total is unchanged before vacancy and capacity. In-season only. Tests
`tests/test_backup_te_activity.py` (4). Offline (factors held out by season, room totals kept): START-TE -0.028 [-0.054, -0.001],
START-ALL -0.0037, 5/5 seasons; every-game TE RMSE (zeros counted) -0.030; TE1 miss +0.40 -> +0.19. Board check, 2025 week 8:
TE1s +6.9 targets in total, TE2-TE4 -8.1, WRs +1.4. Caveats: the factors were fit on the 60-flag board (L3 since shipped) over
2021-2025, so the harness window is mildly in-sample; the harness scores box-score games only, where backups look under-projected,
so it can only credit the fix through the TE1.

**Pre-set bar (written before its harness run).** Harness v2 (2022-2025 weeks 3-17, replay, base DEFAULT_FEATURES (63),
snap-guarded): verdict not REJECT; START-TE dRMSE <= -0.010 and better in more weeks than worse; START-ALL <= -0.002; START-QB,
START-RB and START-WR each within +0.002; bias growth within 0.3. Shipping needs the user's sign-off.


### 2026-10-22 - The user's fill-in hypothesis: `v2_te_fill_in_role` (CANDIDATE), pre-set bars for a shared run

User: backup TEs look inflated because they "played in games where there was an injury and then when the other injured TEs
return their snap share and projection is inflated despite them being lower on the depth chart". Confirmed on the capture board
(2021-2025 weeks 3-17, TE room rank >= 2, expected to play): a backup's games played while a TE now ahead of him was out ran at
42.5% of snaps against 28.8% in his other games and 28.4% in the week projected. Targets actual / projected by history: no fill-in
games 0.92 (2,829 rows); some fill-in, 2+ normal games 0.86 (1,510); one normal game 0.71 (253); only fill-in games 0.61 (577).
TE2 with over half his games as fill-ins 0.78 (25% took no snap) vs 0.95 with none; TE3 0.68 vs 0.90; the same sign in 4-5 of 5
seasons. Weaker elsewhere: WR3 1.08 -> 0.90, RB2 partly, WR2 none, so TE only. (Separately noted: backup points run well under
projection even where their volume is right - TE2 with no fill-in history 0.95 of targets but 0.80 of points - a points-line
lead for low projections.)

`v2_te_fill_in_role` (off): for a TE ranked below the room leader, a game this season is a fill-in when a live teammate ranked
ahead of him this week took no offensive snap (snap counts, so statless games count); factor = his mean offensive snap share in
his normal games / in all his games (clipped 0.5-1.0), or FILL_IN_ONLY_FACTOR 0.61 when every game was a fill-in; folded into the
participation factor, the difference goes to the TE1 (`transfer_te_backup_volume`). Composes with `v2_backup_te_activity`
(multiplied). Tests `tests/test_te_fill_in_role.py` (3). Board check 2025 week 8: SF Kittle (back from a hamstring) 4.57 -> 6.29
targets, 9.98 -> 12.95 points; Tonges (the fill-in) 3.57 -> 1.80; with both flags Kittle 7.30, Tonges 0.95.

One shared harness run (2022-2025 weeks 3-17, replay, base DEFAULT_FEATURES (63), snap-guarded; new `--add-group` option), three
variants: `v2_backup_te_activity`, `v2_te_fill_in_role`, and both together. **Pre-set bars (written before the run):** each single
flag as written for `v2_backup_te_activity` above (not REJECT; START-TE <= -0.010 with more weeks better than worse; START-ALL <=
-0.002; QB/RB/WR within +0.002; bias growth within 0.3). Choice: if only one meets its bar it is the candidate; if both do, the pair
is preferred only when it meets the same bar and beats the better single flag on START-TE by 0.005 or more, otherwise the single
flag with the larger START-TE gain. Shipping needs the user's sign-off.


### 2026-10-22 - Confirming run for the 63-flag default: the three new flags add up (bar met)

Harness v2 (2022-2025 weeks 3-17, replay, base DEFAULT_FEATURES (63), snap-guarded; `--ablate-group` of the three;
`.sweeps/harness_confirm_l1_l2_l3_2022-2025_wk3-17.log`): removing them together makes the board worse, VERDICT (ablate) REJECT =
confirmed helping. START-ALL 7.586 -> 7.603 (+0.017, CI [+0.009, +0.024], 19-41 weeks); START-QB +0.048, START-RB +0.009, START-WR
+0.011, START-TE +0.013 (every position worse without them); whole-pool ALL +0.010; pairwise -0.001. The single-flag gains summed to
about 0.018, so the three do not overlap. Against the bar (removal raises START-ALL with the CI above 0, no START position better by
more than 0.002 without them): met. The 63-flag default stands.


### 2026-10-22 - Backup-TE candidates: none meets its pre-set bar (not shipped)

Shared harness run (2022-2025 weeks 3-17, replay, base DEFAULT_FEATURES (63), snap-guarded;
`.sweeps/harness_te_room_shared_2022-2025_wk3-17.log`), all three INCONCLUSIVE:

| variant | START-TE dRMSE (CI) | START-TE by season 2022-2025 | START-ALL | START-TE bias |
|---|---|---|---|---|
| `v2_backup_te_activity` | +0.002 [-0.043, +0.046] | +0.015 / -0.020 / -0.033 / -0.023 | -0.002 | -0.634 -> -0.210 |
| `v2_te_fill_in_role` | -0.001 [-0.041, +0.038] | +0.026 / +0.005 / +0.002 / -0.055 | -0.001 | -0.595 -> -0.336 |
| both | +0.024 [-0.036, +0.084] | +0.044 / +0.021 / -0.022 / -0.035 | +0.002 | -0.607 -> +0.010 |

Against the bars (START-TE <= -0.010 with more weeks better, START-ALL <= -0.002): none met; both flags stay candidates (off).
What they do: they move the TE level the right way (the TE1 under-projection mostly goes, START-TE bias to -0.2 / -0.3 / 0.0), but
the extra volume lands on the TE1s on average without picking which ones get it, so the START-TE error does not fall; the offline
-0.028 assumed every freed target found the right TE1. Recent seasons lean their way (activity better 2023-2025, fill-in better
2025), which goes to the watch list. Note the harness only scores box-score games (backlog L7), where backups run UNDER, so the part
these flags fix on the backups themselves (offline every-game TE RMSE -0.030) cannot show up here at all; if an every-game readout is
added (L7 option a), they get re-scored on it before anything else is concluded.


### 2026-10-22 - Every-game scopes in the harness (backlog L7 option a), and the backup-TE re-test on them

User: "Think we need to figure out how to test this including games where no stats were recorded right? Any way to test this?"
`scripts/harness_v2.py` EVERY_GAME_SCOPES: each scope again (EVERY-ALL, EVERY-QB ... EVERY-START-ALL) over every player the base
board expected to play (Availability > 0.5), a week with no box-score line counting as 0 points - statless snaps, healthy scratches
and surprise inactives included, as a lineup would have scored them. `backtest_component.py` reports them under the usual scopes
(per-week CSV too); the ship verdict stays on the box-score scopes. Tests `tests/test_harness_every_game.py` (2). Smoke (2025 week 8,
`v2_backup_te_activity`): EVERY-TE n=86 vs TE n=57; the base board's every-game bias is +0.21 (EVERY-ALL) where the box-score view
says -0.53 (ALL). Also fixed: the v1 harness loop had picked up the per-week logging lines (it has no such list; --harness v1
would have raised).

**Re-test, pre-set bar (written before the run).** Same three variants on the 63-flag base (activity, fill-in, both). Their
box-score results are already known (START-TE +0.002 / -0.001 / +0.024, START-ALL -0.002 / -0.001 / +0.002), so the bar adds only
the every-game part: a variant qualifies if EVERY-TE dRMSE <= -0.010 with its CI below 0, EVERY-START-TE <= 0, EVERY-ALL <= 0, and
its known box-score START-TE is within +0.010 and START-ALL within +0.002 (so "both", at START-TE +0.024, cannot qualify). Among
qualifiers the larger EVERY-TE gain wins. This is a second bar on a new metric after the first failed; the user asked for exactly
this test, and the first bar stands as recorded. Shipping needs the user's sign-off.


### 2026-10-22 - Every-game re-test result: the backup discount is right, the hand-off to the TE1 is not; `v2_backup_te_discount` (CANDIDATE), pre-set bar

Re-test on the 63-flag base with the every-game scopes (`.sweeps/harness_te_room_every_game_2022-2025_wk3-17.log`; box-score
scopes identical to the first run):

| variant | EVERY-TE | EVERY-START-TE | EVERY-ALL | qualifies |
|---|---|---|---|---|
| `v2_backup_te_activity` | -0.023 [-0.040, -0.007], pairwise +0.004 [+0.003, +0.005] | +0.008 [-0.037, +0.052] | -0.005 [-0.008, -0.001] | no (start pool > 0) |
| `v2_te_fill_in_role` | -0.012 [-0.025, +0.001] | +0.015 | -0.002 | no |
| both | -0.019 | +0.043 | -0.004 | no (box-score START-TE +0.024) |

None qualifies under the bar written before the run; both stay off. Reading: discounting the backups is right (every-game TE error
down, ranking up, CI below 0), and handing their volume to the TE1 is what hurts the start pool: the TE1 level improves on average
but the extra targets do not land on the right TE1s. The every-game view also shows the board running OVER on average once zero
games count (EVERY-ALL bias +0.44, EVERY-WR +0.56), where the box-score view says under (ALL -0.27) - backlog L7.

`v2_backup_te_discount` (off): the BACKUP_TE_ACTIVITY_BANDS factor on a backup TE's final receiving line, after vacancy and capacity,
nothing handed on (the bands were fit on final, post-capacity projections). Board check 2025 week 8: only the 53 backup-TE rows move
(TE2 targets 46.9 -> 42.6, TE3 23.4 -> 21.2, TE4 8.4 -> 5.1); TE1s and every other position identical.

**Pre-set bar (written before its run).** Harness v2 (2022-2025 weeks 3-17, replay, base DEFAULT_FEATURES (63), snap-guarded):
EVERY-TE dRMSE <= -0.010 with its CI below 0; EVERY-START-TE and box-score START-TE each within +0.002; START-ALL and EVERY-START-ALL
each within +0.002; EVERY-ALL <= 0; bias growth within 0.3. (It is built not to touch starters, so the start pools should not move;
its value is the deep bench.) Shipping needs the user's sign-off.


### 2026-10-22 - `v2_backup_te_discount` result: every criterion met except box-score START-TE, which misses by 0.0001 (not shipped; the user's call)

Harness v2 (2022-2025 weeks 3-17, replay, base DEFAULT_FEATURES (63), snap-guarded;
`.sweeps/harness_backup_te_discount_2022-2025_wk3-17.log`, per-week CSV in `.sweeps/harness_weekly/`). Harness-style deltas
(weighted mean of weekly RMSE, unrounded from the per-week file):

| scope | dRMSE | bar | |
|---|---|---|---|
| EVERY-TE | -0.0312, CI [-0.038, -0.025], 57-3 weeks; by season -0.040 / -0.022 / -0.022 / -0.033 | <= -0.010, CI below 0 | met |
| EVERY-START-TE | -0.0031 | within +0.002 | met |
| START-TE (box score) | +0.0021, CI [-0.006, +0.010] | within +0.002 | **missed by 0.0001** |
| START-ALL / EVERY-START-ALL | +0.0005 / -0.0003 | within +0.002 | met |
| EVERY-ALL | -0.0054, CI [-0.007, -0.004], 57-3 weeks | <= 0 | met |
| bias growth | -0.000 | within 0.3 | met |

Every-game TE ranking +0.004 (CI [+0.003, +0.005]); every-game TE bias +0.403 -> +0.267. The box-score whole-pool TE scope reads +0.006
(backups run UNDER in games with a box-score line, so lowering them costs there - the L7 measurement effect, now visible side by side).
Against the pre-set bar it is short on one criterion by 0.0001, so it is NOT shipped on the bar; it goes to the user with the numbers.


### 2026-10-22 - SHIPPED: `v2_backup_te_discount` (DEFAULT_FEATURES = 64)

User: "yes ship it", after the result entry above (every criterion met except box-score START-TE, +0.0021 against a +0.002 limit).
Shipped on the user's call with those numbers on record: EVERY-TE -0.031 (CI [-0.038, -0.025], 57-3 weeks, 4 of 4 seasons),
EVERY-ALL -0.005, starters unmoved (EVERY-START-TE -0.003, START-ALL +0.000). Effect on the board: backup TEs (room rank 2+) show
fewer projected points (TE2 about 6%, TE4 about 25% on 2025 week 8); TE1s and every other position identical. It is a calibration
input (CALIBRATION_INPUT_FEATURES follows DEFAULT_FEATURES; the re-scored points line is applied after it). `v2_backup_te_activity`
and `v2_te_fill_in_role` stay candidates (off). MODEL_FEATURES = 99. The live app needs a restart to pick it up. Undo: remove the
flag from DEFAULT_FEATURES.


### 2026-10-22 - Backlog L7b: `v2_low_end_points_line` (CANDIDATE), pre-set bar

User: "yes start the points line refit". The v4 points lines were fit on games with a box-score line only; counting every game
the model expected the player to play (no box-score line = 0), the RAW projection is about right at the low end and the shown one
is not (TE raw 0.53 -> shown 1.20 vs 0.60 actual; WR 2-4 raw 1.95 -> 2.91 vs 1.93). The v5 re-fit of the WHOLE line on all rows was
reverted on 2026-10-01 because the box-score harness scored it worse, so only the low end changes: below a knot the line becomes
L(knot) + a * (raw - knot), continuous with the shipped line (`LOW_END_POINTS_LINE`, `points_line`, used at all three sites that
apply the line: the per-position pass, the re-score after vacancy/capacity, and the top-end yardage re-score; tests
`tests/test_low_end_points_line.py` (3)). Fit with `scripts/eval_low_end_line.py` on the 2026-10-21 board (2021-2025 weeks 3-17),
slope by grid search through the shipped late steps on four seasons, scored on the fifth: knot 4 / 6 / 8 -> every-game ALL -0.021 /
-0.025 / -0.026 (5/5 seasons), START pools 0.000 / +0.000 (TE +0.001) / TE +0.008; slopes the same in every fold (RB 1.1, WR 1.2,
TE 1.2). Chosen: RB and WR knot 6, TE knot 4 (at 6 it began to touch the TE START pool): every-game RB -0.028, WR -0.028, TE -0.031,
ALL -0.025 (5/5 each), every-game bias +0.50 -> +0.18; box-score and every-game START pools 0.0000-0.0001; QB untouched. Flag off is
identical to the shipped board (2025 week 8 equals the saved harness board exactly). Board check, flag on, 2025 week 8: WR shown 2-4
3.06 -> 2.39, RB 0-2 0.59 -> 0.21, TE 2-4 2.76 -> 2.38; 8+ points unchanged.

**Pre-set bar (written before its harness run).** Harness v2 (2022-2025 weeks 3-17, replay, base DEFAULT_FEATURES (64),
snap-guarded): EVERY-ALL dRMSE <= -0.010 with its CI below 0; EVERY-RB, EVERY-WR and EVERY-TE each <= -0.005; box-score START-ALL,
START-RB, START-WR and START-TE each within +0.002; EVERY-START-ALL within +0.002; bias growth within 0.3. The box-score whole-pool
scopes (ALL, RB, WR, TE) are expected to get worse - they only count games with a box-score line, where low projections that record
a stat outscore their raw number - and are reported, not part of the bar. Shipping needs the user's sign-off.


### 2026-10-22 - `v2_low_end_points_line` result: every criterion met except box-score START-TE (+0.0026 vs +0.002), from one season (not shipped; the user's call)

Harness v2 (2022-2025 weeks 3-17, replay, base DEFAULT_FEATURES (64), snap-guarded;
`.sweeps/harness_low_end_points_line_2022-2025_wk3-17.log`, per-week CSV in `.sweeps/harness_weekly/`). Harness-style deltas:

| scope | dRMSE | by season 2022-2025 | bar | |
|---|---|---|---|---|
| EVERY-ALL | -0.0235, CI [-0.027, -0.020], 56-4 weeks; bias +0.412 -> +0.080; pairwise +0.001 [+0.001, +0.002] | -0.027 / -0.019 / -0.022 / -0.023 | <= -0.010, CI below 0 | met |
| EVERY-RB | -0.031, CI [-0.037, -0.024] | -0.031 / -0.029 / -0.024 / -0.026 | <= -0.005 | met |
| EVERY-WR | -0.030, CI [-0.037, -0.023] | -0.037 / -0.019 / -0.030 / -0.028 | <= -0.005 | met |
| EVERY-TE | -0.020, CI [-0.026, -0.014] | -0.016 / -0.020 / -0.017 / -0.022 | <= -0.005 | met |
| START-ALL / RB / WR | +0.0002 / -0.0000 / +0.0001 | | within +0.002 | met |
| START-TE | **+0.0026**, CI [-0.002, +0.008] | -0.003 / -0.004 / **+0.016** / -0.003 | within +0.002 | missed by 0.0006 |
| EVERY-START-ALL | +0.0001 | | within +0.002 | met |
| bias growth | +0.000 | | within 0.3 | met |

QB untouched (0.000 everywhere). As expected the box-score whole-pool scopes, which count only games with a box-score line, get worse
(ALL +0.024, RB +0.019, WR +0.029, TE +0.040). Against the pre-set bar it misses one criterion by 0.0006, from a single season (2024),
so it is NOT shipped on the bar; it goes to the user with the numbers.


### 2026-10-22 - SHIPPED: `v2_low_end_points_line` (DEFAULT_FEATURES = 65)

User: "ship as is", after the result entry above (every criterion met except box-score START-TE, +0.0026 against a +0.002 limit,
all from 2024). Shipped on the user's call with that on record: EVERY-ALL -0.023 (CI [-0.027, -0.020], 56-4 weeks, every season),
EVERY-RB -0.031, EVERY-WR -0.030, EVERY-TE -0.020, every-game bias +0.41 -> +0.08; START-ALL/RB/WR flat; QB untouched. Effect on the
board: low projections (RB/WR under about 6 raw points, TE under 4) are shown lower, close to what such players score once every
expected game counts (2025 week 8: WR shown 2-4 3.06 -> 2.39, RB 0-2 0.59 -> 0.21, TE 2-4 2.76 -> 2.38); everyone at 8+ points
unchanged. It is part of the calibration step (inert without 'calibration'); any future re-fit of the v4 lines has to re-fit
LOW_END_POINTS_LINE with it (scripts/eval_low_end_line.py). MODEL_FEATURES = 100. The live app needs a restart to pick it up.
Undo: remove the flag from DEFAULT_FEATURES.


### 2026-10-23 - Leanness check: family ablations of the 65-flag default (plan and decision rule, written before the run)

User: compare the app with CFB Scholar and check whether "we have so many different parameters ... some of them overlapping or
redundant ... see if potentially a more minimal version is better". One full harness run (2022-2025 weeks 3-17, replay, base
DEFAULT_FEATURES (65), snap-guarded; `--ablate-group`, now taking several named groups that share the base build), each variant
removing one FAMILY of flags (core mechanisms - role_volume, calibration, v2_vacancy, v2_defense_prior, QB1 selection, the
contracts/guards - stay), plus `v2_pff_alignment_matchup` alone (its 2026-09-23 re-ablation said removing it helped, -0.011,
left as a user decision):

| group | flags removed together |
|---|---|
| rate_trust | v2_adaptive_volume, v2_role_change_by_stat, v2_stat_k_by_pos, v2_role_confidence_reversed_wrte, v2_fallback_prior_fast_trust, v2_offense_prior_blend |
| participation | v2_wrte_participation, v2_rb_participation, v2_rookie_backup_wr_dampen_narrow, v2_uncalibrate_zero_rows, v2_backup_te_discount |
| script | v2_offense_script_pool_blend, v2_script_neutral_volume, v2_script_neutral_level_fix, v2_rb_rush_yards_script_neutral |
| rb_conservation | v2_rb_carry_budget, v2_rb_carry_budget_keep_tds, v2_rb_in_season_share_conservation, v2_rb_depleted_room_fill |
| pass_capacity | v2_pass_capacity, v2_pass_capacity_injury_neutral_claim, v2_pass_capacity_keep_tds, v2_pass_capacity_matchup_flex |
| vacancy_modifiers | v2_vacancy_absence_decay, v2_vacancy_bump_cap, v2_receiver_vacancy_pecking_order, v2_vacancy_lead_share_050 |
| defense_extras | v2_channel_matchups, v2_continuous_roles, v2_pff_alignment_matchup, v2_scheme_matchup, v2_pff_defense_prior_blend, v2_defense_blowout_discount |
| td_extras | v2_td_prior_credibility, v2_td_two_year_prior, v2_xtd, v2_xtd_rush_outside_zone |
| late_points | v2_season_anchor, v2_questionable_workload, v2_expected_points_luck, v2_top_end_yardage, v2_low_end_points_line |
| qb_rates | v2_qb_volume_blend, v2_qb_td_blend, v2_qb_implied_td_boost |
| environment | v2_game_total_elasticity_perstat, v2_weather_adjustment, v2_pace_alpha_cap |
| alignment_only | v2_pff_alignment_matchup |

Not measurable in this window (cold start / weeks 1-2 only, inert in weeks 3-17): v2_preseason_rb_allocator,
v2_receiver_cold_start_vacancy, v2_opening_week_stat_calibration.

**Decision rule (written before the run).** A family whose removal is REJECT (removing hurts, START-ALL CI above 0) earns its keep.
A family whose removal is SHIP-ELIGIBLE (removing helps) is a removal candidate. A family whose removal moves START-ALL and
EVERY-START-ALL each by less than 0.002 and EVERY-ALL by less than 0.003 is a simplification candidate (no measurable value).
Candidates go to a second run that removes them together (interactions), and nothing is removed from DEFAULT_FEATURES without the
user's sign-off.

### 2026-10-23 - Leanness run relaunch, and a team-only build (no change to any projection)
The family-ablation run above started at 13:16 and died out of memory at 13:47, before its first week finished (CFB Scholar's
ablation runs, two Streamlit apps and two comparison servers were on the machine with it). Same groups, same rule; restarted at 18:43
(a waiter held it behind the CFB jobs, which ended about 14:45, then waited on a 12 GB free-memory bar that never came free).

`build_weekly_projections(..., only_teams=, league_context=)` (user: a ruling should re-project only its team, as CFB Scholar's
board does): the position pool is cut to those teams right after it is built; the four numbers a position pass takes over its
whole projected pool (the 15th-percentile default snap share, the pooled per-game rate, the pool total behind the per-full-snap
rate, the pooled efficiency ratio) are recorded by a full build in `meta['league_context']` and read back from it, so a team gets
exactly what a full build gives it. `ui/board_pin.merge_team_board` swaps the team's rows, explanations and ledgers into the board
and recomputes the boom/bust bands and chart axes on the merged board (`board_distribution` / `set_distribution_axes`, now shared
with the build's own last step). Checked exactly before shipping: full builds after the change equal the saved before-builds
(2025 weeks 7 and 12: board, four ledgers, every band); team-only builds equal the full build's rows for those teams and the merge
equals the full board (KC+LV 2025 wk 7, SF 2025 wk 12, BUF+LA 2026 wk 8). A team-only build takes ~15 s against ~35-45 s for a
full one (the league-wide preparation stays). Display only beside it: `data/points_fit.py`, a two-way points fit for the Weekly
Rankings GAMES view's MODEL column (2023-2025 weeks 3-17 team points MAE 7.56 vs the market's 7.29, margins correlated 0.85);
no projection reads it.

### 2026-10-23 - Leanness check result (family ablations), and the second run's bar (written before it)
Result (2022-2025 weeks 3-17, 65-flag base; Δ RMSE when the family is REMOVED, START-ALL / EVERY-START-ALL / EVERY-ALL):

| group | START-ALL | EVERY-START-ALL | EVERY-ALL | verdict | reading |
|---|---|---|---|---|---|
| rate_trust | +0.011 [+0.006,+0.017] | +0.011 | +0.004 | REJECT | earns its keep |
| participation | +0.013 [+0.007,+0.019] | +0.009 | +0.033 | REJECT | earns its keep |
| script | +0.022 [+0.010,+0.033] | +0.023 | +0.013 | REJECT | earns its keep |
| rb_conservation | +0.009 [-0.000,+0.019] | +0.013 | +0.008 | INCONCLUSIVE | keep: START-RB +0.036, CI excludes 0 |
| pass_capacity | +0.007 [-0.015,+0.030] | +0.033 | +0.032 | INCONCLUSIVE | keep: every-game WR +0.063, START bias -0.19 -> +0.37 |
| vacancy_modifiers | +0.001 [-0.013,+0.015] | +0.006 | +0.005 | INCONCLUSIVE | keep: every scope leans worse without it |
| defense_extras | -0.004 [-0.009,+0.001] | -0.004 | -0.002 | INCONCLUSIVE | removal leans helpful on every scope |
| td_extras | +0.024 [+0.011,+0.038] | +0.037 | +0.029 | REJECT | earns its keep |
| late_points | +0.028 [+0.012,+0.046] | +0.053 | +0.050 | REJECT | earns its keep |
| qb_rates | +0.023 [+0.010,+0.037] | +0.019 | +0.009 | REJECT | earns its keep |
| environment | +0.033 [+0.021,+0.045] | +0.043 | +0.025 | REJECT | earns its keep |
| alignment_only | -0.003 [-0.008,+0.000] | -0.004 | -0.002 | INCONCLUSIVE | most of defense_extras' effect; START-RB -0.005, CI excludes 0 |

By the rule written before the run: no family is a removal candidate (no removal is significant) and none is a simplification
candidate (defense_extras / alignment_only move 0.003-0.004, outside the no-value band, on the side where removing helps). Ten of
twelve families measurably earn their keep. The one family that adds nothing is the defense extras, and inside it
`v2_pff_alignment_matchup` (its 2026-09-23 re-ablation said the same, -0.011).

**Second run (bar written before it).** Three leaner variants against the same base, each judged as an ablation (`--variant`, new:
removes and adds in one variant):
- `subtract3` = + v2_no_td_matchup, v2_no_qb_rush_script, v2_no_pace (the strength audit's three subtractions);
- `lean_alignment` = subtract3 and - v2_pff_alignment_matchup;
- `lean_defense` = subtract3 and - the six defense_extras flags.
A variant is a simplification win when START-ALL, EVERY-START-ALL and EVERY-ALL each move by at most +0.002 / +0.002 / +0.003 and no
START position is worse by more than 0.010 with its CI above 0; it is better outright when START-ALL improves with the CI below 0.
Either way it goes to the user; nothing leaves DEFAULT_FEATURES without sign-off. defense_extras is in this run although it is not a
candidate by the letter of the first rule, because its removal leaned helpful on every headline scope in two separate runs.

### 2026-10-23 - A median beside every projection (Average / Median view; no change to any projection)
User: "the median version toggle that the cfb app has ... by general position, value, but also specific to that player's history
... average for fantasy, median as a reference for floor and the median for O/U bets." The board's numbers stay means;
`data/weekly_median.py` gives each stat (and fantasy points) a median: mean x ratio(position, stat, mean), ratio = a + b log(mean)
clipped to [0.35, 1.25], fit by `scripts/eval_stat_medians.py` on the 2022-2025 weeks 3-17 base boards (played games, full role, at
least a minimum projection of the stat so fringe box-score rows do not bend it). Touchdowns, interceptions and small unfitted counts
use the Poisson median. Every median is continuity-corrected (counts read as spread over [k - 0.5, k + 0.5]), so it compares with an
x.5 line directly.

Leave-one-season-out over 2022-2025 (fit three seasons, score the fourth), share of results above the median (0.500 is right) and
MAE: the mean used as a median scores 0.38-0.54 (RB receiving yards 0.399, QB rushing yards 0.381, WR points 0.430); the fitted
median scores 0.495-0.512 for every one of the 23 (position, stat) pairs, with an equal or lower MAE everywhere (one tie: TE
receiving yards 18.005 vs 17.993). The player's own history - his own median over his own mean, against the curve at his
own mean, shrunk by n / (n + K) games - did not help out of sample: K = 20 pushed several over-rates to 0.52-0.54 (TE/WR targets),
K = 80 converged to the curve, MAE changes in the hundredths. So the median depends on position and projected level only; a player's
own spread still sets the width of his boom/bust band.

UI: Weekly Rankings has a Projection: Average / Median switch above BOARD / GAMES. Median swaps the model's points and stat line for
the medians before ranking and colouring; GAMES' player tables and team totals follow it; the GAMES props table always compares the
median with the line. The ledger, the projection dialog and the other tabs keep the means.

### 2026-10-24 - Leanness second run result: the leanest variant costs nothing measurable (user's call)
Same window and base. Δ RMSE of each leaner model vs the 65-flag default (START-ALL / EVERY-START-ALL / EVERY-ALL; START positions):

| variant | START-ALL | EVERY-START-ALL | EVERY-ALL | START QB / RB / WR / TE | bar |
|---|---|---|---|---|---|
| subtract3 | +0.002 [-0.006,+0.009] | +0.003 | +0.001 | +0.002 / +0.010 / -0.002 / -0.004 | misses (EVERY-START-ALL +0.003 > +0.002) |
| lean_alignment | -0.000 [-0.008,+0.007] | +0.000 | +0.000 | +0.002 / +0.006 / -0.001 / -0.013 | meets the simplification bar |
| lean_defense | -0.001 [-0.009,+0.007] | -0.000 | -0.000 | +0.003 / +0.006 / -0.001 / -0.016 | meets the simplification bar |

No START position is worse with a CI above 0 in either lean variant (RB +0.006, CI [-0.007,+0.019]). `lean_defense` - the six
defense_extras flags out of DEFAULT_FEATURES and v2_no_td_matchup, v2_no_qb_rush_script, v2_no_pace on - removes nine mechanisms
(channel matchups, continuous roles, PFF alignment, scheme matchup, PFF defense prior blend, blowout discount, the matchup multiplier
on TD stats, QB rushing game script, pace) at no measurable cost on any headline scope. The three subtractions alone cost a hair
(+0.002/+0.003); removing the defense extras with them nets to zero. Not shipped: the user's call.

### 2026-10-24 - Mechanism-by-mechanism run (bar written before it)
User: keep `v2_pff_alignment_matchup` ("I like to keep that context"); look deeper at the strength-audit subtractions and the other
defense extras, "a truly conclusive explanation of what each does, its effect, and your recommendation". One run, same window and
base, one variant per mechanism: the five other defense extras ablated one at a time (v2_channel_matchups, v2_continuous_roles,
v2_scheme_matchup, v2_pff_defense_prior_blend, v2_defense_blowout_discount) and the three off-switches added one at a time
(v2_no_td_matchup, v2_no_qb_rush_script, v2_no_pace), every variant's board saved (`--variant-boards`) to measure how far each moves
the projections.

**Rule, per mechanism (Δ = without it minus with it):** it HOLDS ITS OWN when removing it worsens START-ALL with the CI above 0, or
EVERY-ALL with the CI above 0, or a START position with its Holm-adjusted p under 0.05. It is HARMFUL when removing it improves
START-ALL with the CI below 0. Otherwise it is NEGLIGIBLE, reported with the CI that bounds it and its footprint (players moved, mean
|Δ points|); the recommendation then weighs what it adds as context against its code.

### 2026-10-24 - Mechanism-by-mechanism result (full write-up: docs/mechanism_review_2026-10-24.md)
Same window and base; Δ = switched off minus on (START-ALL / EVERY-ALL; the notable position): v2_channel_matchups 0.000 exactly
(no gating code - a dead flag); v2_continuous_roles -0.001 [-0.004,+0.002] / -0.000; v2_scheme_matchup +0.000 / +0.000, START-TE
+0.007 [-0.014,+0.028], every TE stat worse without it (+0.2 to +0.5%); v2_pff_defense_prior_blend +0.001 [-0.000,+0.002] / +0.000
[+0.000,+0.001], START-TE +0.005 [+0.001,+0.010] (Holm p 0.24); v2_defense_blowout_discount +0.001 [-0.001,+0.002] / +0.000;
TD matchup off +0.001 [-0.006,+0.008] / +0.002, TD stats 0.1-0.7% better without it, RB points 0.12% worse; QB rushing script off
+0.000 / -0.000, QB rushing attempts 2.41% and yards 1.01% better without it; pace off +0.002 [-0.000,+0.004] / +0.001, START-RB
+0.004 [+0.001,+0.007], Holm p 0.027. By the rule: pace HOLDS ITS OWN; none is harmful on points; the rest are negligible on points.
Recommended (user's call): drop the dead `v2_channel_matchups` name and turn off the QB rushing game script; keep the rest.
The run used the harness's new per-week build-cache clear (memory flat at ~3 GB, against 11-12 GB and two out-of-memory deaths before).

### 2026-10-24 - SHIPPED: `v2_channel_matchups` out (dead flag), `v2_no_qb_rush_script` in (DEFAULT_FEATURES = 65)
User: "those two changes sound good". `v2_channel_matchups` had no gating code (0.000 on every player); `v2_no_qb_rush_script`
switches off the QB rushing game-script multiplier (QB rushing attempts RMSE -2.41%, yards -1.01% on the games it moved, QB points
unchanged; mechanism-by-mechanism run). The default set stays at 65 flags. A QB points-line re-fit is not needed (QB points moved
-0.017 on average; START-QB +0.002 [-0.010, +0.013]).

### 2026-10-24 - TD matchup: four strengths, one run (bar written before it)
User: "look into td matchup as it sounds it may have a poor effect. Need to adjust it or make a more detailed decision to get rid
of it." Why it may hurt: the TD stats already carry the market's implied team total (per-stat game-total elasticity with a wider TD
clip, and the QB implied-TD boost), and that total prices the opposing defense in - a defense TD-allowed multiplier on top counts
the defense twice. The strength audit's best strength was 0 for passing and receiving TDs and 0.5 for rushing TDs (RB 5/5 seasons).
One run on the new 65-flag default, 2022-2025 weeks 3-17, variants (`TD_MATCHUP_STRENGTH`): `v2_no_td_matchup` (all off),
`v2_td_matchup_audit` (passing/receiving off, rushing half), `v2_td_matchup_pass_rec_off` (passing/receiving off, rushing as is),
`v2_td_matchup_half` (all half); variant boards saved for the per-stat and anytime-TD reading (Brier of P(1+ TD) = 1 - exp(-TDs)).

**Bar.** A variant may replace the current TD matchup when START-ALL and EVERY-ALL each move by at most +0.002, no START position is
worse with a Holm-adjusted p under 0.05, and the TD stats it changes get more accurate (RMSE and anytime-TD Brier on the moved rows,
passing and receiving TDs together). Among those, the best START-ALL wins; a tie goes to the simplest (all off). If none qualifies,
the TD matchup stays as it is. The decision is the user's.

### 2026-10-24 - TD matchup result: half strength wins by the pre-set rule (user's call)
Pooled from the weekly records (Δ RMSE vs the 65-flag default, negative = better; 95% CI over weeks; weeks better-worse):

| variant | START-ALL | EVERY-ALL | EVERY-START-ALL | START-QB | START-RB |
|---|---|---|---|---|---|
| all off (`v2_no_td_matchup`) | +0.0002 [-0.0062,+0.0070] 29-31 | +0.0015 | +0.0025 | -0.0034 | +0.0077 |
| audit (pass/rec off, rush half) | -0.0006 [-0.0066,+0.0050] 28-32 | +0.0008 | +0.0011 | -0.0043 | +0.0059 |
| pass/rec off, rush as is | -0.0008 [-0.0063,+0.0050] 30-30 | +0.0004 | +0.0005 | -0.0028 | +0.0033 |
| half (`v2_td_matchup_half`) | -0.0016 [-0.0051,+0.0017] 33-27 | -0.0002 | -0.0006 | -0.0060 (36-24) | +0.0033 |

No position is worse with a Holm-adjusted p under 0.05 in any variant (START-RB p 0.49). Every TD stat gets more accurate on the
rows each variant moves (RMSE and anytime-TD Brier, P(1+) = 1 - exp(-TDs)): passing TDs -0.70% RMSE / -0.72% Brier with the
matchup off, -0.54% / -0.47% at half; receiving TDs -0.13% to -0.26% RMSE and -0.26% to -0.39% Brier (WR, TE, RB); rushing TDs
-0.04% to -0.15%. All four meet the bar; the best START-ALL is `v2_td_matchup_half`, which is also the only one better on every
pooled scope and moves projections least (30% of players, mean 0.12 points, largest 0.81 vs 1.63 for all off). RB points are a hair
worse in every variant (+0.003 to +0.008, CIs include 0): the defense TD matchup still carries a little for running backs. Not
shipped yet: the user's call.

### 2026-10-24 - SHIPPED: `v2_td_matchup_half` (DEFAULT_FEATURES = 66)
User: "yeah ship half strength". The defense matchup on TD stats runs at half strength (numbers in the entry above). Undo: remove
the flag.

### 2026-10-25 - Silent games: in the history and in the backtest (CANDIDATES), pre-set bar
User: "Refit the points scale ... Count silent games ... essential for making sure the model is accurate and that our backtests are
accurate ... especially for players who get less volume." Silent games first (they change both the history and what a backtest
counts as played), then one re-fit of the points scale on the result.

**What a silent game is** (data/silent_games.py): a regular-season game the snap counts put a RB/WR/TE on the field for (offensive
snaps > 0) with no box-score row; nflverse box scores are stat-triggered. QBs are left out (2%, kneel-downs and one-snap reliefs,
and the QB1 rules read QB rows). Measured 2021-2025 (scripts/diag_silent_games.py): of offensive-snap games with no box-score row,
TE 24-28% (64% at a 5-15% snap share), WR 10-13%, RB 11-15%; for low-volume players a per-game rate over box-score games runs about
33-44% high (TE targets), 20% (WR targets), 6-15% (RB carries); starters 1-4%.

**Backtest (harness, not a flag).** The verdict scopes now score everyone who PLAYED - a box-score row or a silent game, which
scores 0 (`harness_v2.played_actual`). The old box-score-only scopes stay as BOX-* (comparable with every earlier run); EVERY-* is
unchanged.

**Model.** `v2_silent_games`: a silent game joins the player's history (this season, last, two back) as a game with every stat 0
at its real snap share, so every rate, games count, snap share and appearance count sees it. The participation layers were fit on
"has a box-score row", which counts a silent game a second time once it is in the rate: `v2_silent_participation` reads the WR/TE
curve as P(any offensive snap | share) instead (data/participation_curve_silent.json, refit on the same 2019-2021 weeks 3-17 with
silent games as appearances: e.g. 0.76 at a 25% share against 0.58). The RB participation model and the backup-TE bands are fit on
board captures; whether they still earn their place under silent games is what the third variant asks.

**Run** (2022-2025 weeks 3-17, base = the 66-flag default + replay, variant boards saved for the re-fits):
`silent` (+v2_silent_games), `silent_snapcurve` (+v2_silent_games, +v2_silent_participation), `silent_snapcurve_lite`
(+v2_silent_games, +v2_silent_participation, -v2_rb_participation, -v2_backup_te_discount).

**Pre-set bar (written before the run).** The points scale (v4 lines, LOW_END_POINTS_LINE) is NOT re-fit in this run and silent
games move the level of low projections, so the bar reads where silent games live and leaves the level to the re-fit: a variant
passes when PLAYED ALL dRMSE < 0 with its CI below 0 (the whole pool, where silent games are); EVERY-ALL dRMSE <= 0; PLAYED START-ALL
dRMSE <= +0.003 and START-ALL pairwise not worse than -0.002; no START position worse with a Holm-adjusted p under 0.05. Among
passing variants the best PLAYED ALL goes on to the points-scale re-fit (v4 lines and LOW_END_POINTS_LINE fit on played games, the
new definition), and then one confirming run of [silent + re-fit] against today's model decides. If none passes, silent games stay
off and the re-fit is done on today's model. Shipping needs the user's sign-off.

### 2026-10-25 - Points-scale re-fit, pre-set bar (written before the dump and the fit)
User: "Refit the points scale." One re-fit of the whole scale on the model as it will ship (with silent games if they pass
their bar, else today's 66 flags): the v4 lines (QB/RB one line, WR/TE weeks 1-4 / 5-18) on PLAYED rows (box score or silent
game = 0; every live row), and LOW_END_POINTS_LINE's knots and slopes below them. Dump: scripts/calibration_lab.py (2021-2025
weeks 1-18, the exact harness base arm + v2_historical_ourlads for week 1); fit and held-out check: scripts/fit_points_scale.py
(each season predicted from the other four, scored against the dump's own shipped pipeline; harness-style paired pools, weeks
3-17). Variants: strength k = 0.5 (shipped) and 1.0; low end fit on every expected game (the user's L7b choice) or on played
games; season-anchor s kept or re-fit.

**Bar.** A variant is a candidate when, held out: PLAYED START-ALL dRMSE <= 0 with the CI upper bound below +0.003, no START
position worse by more than +0.005, and PLAYED ALL and EVERY-ALL both <= 0. Among candidates the best PLAYED START-ALL wins; a tie
(within 0.001) goes to the simpler one (k = 0.5, s kept, low end on every game as shipped). The winner's constants go behind a
flag (`v2_points_scale_v6`) and face one confirming harness run against today's model (2022-2025 weeks 3-17), where the usual
rule decides (verdict not REJECT, START-ALL not worse, no START position Holm-significantly worse). If no variant is a candidate,
the shipped scale stays and that is the finding. Shipping needs the user's sign-off.

### 2026-10-25 - Silent games result: all three variants pass; `silent_snapcurve_lite` goes on to the re-fit
Harness v2, 2022-2025 weeks 3-17, base = the 66-flag default + replay; Δ RMSE variant - base (negative = better), [95% CI over
weeks], weeks better-worse. PLAYED = the new verdict scopes (box score or silent game = 0).

| variant | PLAYED ALL | PLAYED START-ALL | START QB / RB / WR / TE | EVERY-ALL | BOX-ALL / BOX-START-ALL |
|---|---|---|---|---|---|
| `silent` | -0.009 [-0.014,-0.003] 39-21 | -0.008 [-0.016,-0.001] 33-27 | -0.003 / -0.012 / -0.006 / -0.011 | -0.016 [-0.022,-0.010] 46-14 | +0.003 / -0.009 |
| `silent_snapcurve` | -0.010 [-0.015,-0.005] 42-18 | -0.008 [-0.015,-0.001] 37-23 | -0.003 / -0.011 / -0.007 / -0.008 | -0.016 [-0.021,-0.010] 48-12 | -0.000 / -0.008 |
| `silent_snapcurve_lite` | **-0.012** [-0.018,-0.006] 43-17 | -0.007 [-0.014,+0.000] 35-25 | -0.003 / -0.004 / -0.008 / -0.018 | -0.008 [-0.014,-0.002] 42-18 (EVERY-RB +0.012) | -0.005 / -0.007 |

Pairwise ranking +0.001 on START-ALL and +0.002 on ALL in every variant; no START position worse (Holm p 1.0 everywhere); bias
growth negative (-0.04 to -0.11). Every variant clears the bar; by its rule the best PLAYED ALL goes on: `silent_snapcurve_lite`
(silent games in the history, the snap-appearance WR/TE curve, the RB participation model and the backup-TE discount off - two
layers fewer). Its cost is EVERY-RB (+0.012 [+0.004,+0.021]): without the RB participation model, backups who end up scratched
count against it; the re-fit's every-game low end and the confirming run speak to that. With only silent games added (`silent`),
the old box-score scope reads TE +0.022 worse - the same change read on the old definition, which never saw the games it fixes.
The base itself on the new definition: START-ALL 7.577 (box score 7.565), ALL 5.894 (box score 6.172).

### 2026-10-25 - Points-scale re-fit result: no variant beats the shipped scale; it stays
Dump: scripts/calibration_lab.py of the silent-games model (`silent_snapcurve_lite`), 2021-2025 weeks 1-18 (2021 week 1 left
out: no depth-chart archive), 45,019 rows, 31,579 played (3,746 of them silent games). scripts/fit_points_scale.py, each season
predicted from the other four, against the dump's own shipped pipeline (Δ RMSE, negative = better):

| variant | PLAYED START-ALL | START-QB / RB / WR / TE | PLAYED ALL | EVERY-ALL |
|---|---|---|---|---|
| lines on every row, k 0.5, low end every game | +0.0084 [+0.0016,+0.0152] | +0.023 / +0.004 / +0.002 / +0.021 | +0.0043 | -0.0079 |
| same, low end on played games | +0.0089 | (same) | -0.0064 | +0.0071 |
| same, anchor s re-fit | +0.0139 | | +0.0085 | -0.0038 |
| lines on every row, k 1.0, low end every game | +0.0046 [-0.0044,+0.0136] | +0.003 / +0.003 / +0.003 / +0.016 | +0.0029 | -0.0079 |
| k 1.0, low end on played / s re-fit | +0.0049 / +0.0101 | | -0.0093 / +0.0080 | +0.0075 / -0.0037 |
| *added after the first read:* lines on START rows, k 0.5 / 1.0 | +0.0046 / +0.0015 | | +0.0014 / +0.0025 | -0.0072 / -0.0043 |
| *added after the first read:* shipped lines, low end only (every / played) | -0.0003 / +0.0000 | | -0.0000 / -0.0108 | -0.0019 / +0.0112 |

No pre-set variant meets the bar (every one is worse on held-out START-ALL; the shipped lines were fit on all five seasons, so a
held-out re-fit starts behind, but none comes close). The two variants added after the first read (labelled) do not change that:
fitting the lines on the startable rows closes most of the gap but still trails, and a low-end-only re-fit (RB knot 6 -> 8; WR
and TE slopes 1.2 -> 1.1) is worth -0.002 every-game, too small for a change. Fit on every season, the lines land close to the
shipped ones where it matters (QB full-strength (0.695, 4.35) vs shipped (0.738, 4.15)); the lower intercepts of an all-rows fit
come from the low-projection bulk, which the low end already handles. The low-end target is a straight trade: fit on played games
it gains -0.011 on PLAYED ALL and loses +0.011 on EVERY-ALL; it stays on every game (the user's L7b choice, the fantasy reading).
**Finding: the shipped points scale still describes the model, with silent games in it. Nothing to ship from the re-fit;
`v2_points_scale_v6` stays unset.** The silent-games result above (run against today's model with the shipped scale) is therefore
also the confirming run for silent games.

### 2026-10-25 - SHIPPED: `v2_silent_games` + `v2_silent_participation` (DEFAULT_FEATURES = 68)
User: "sounds like refit WR/TE curve is best...but if you think there are pieces of the RB layer and backup TE discount maybe that
should be included too (mixed together in some way). But if not that is fine too." Shipped the `silent_snapcurve` pair (numbers
in the silent-games result above). Undo: remove both flags.

### 2026-10-25 - The RB layer and the backup-TE discount on the silent-games model (CANDIDATES), pre-set bar
Both were fit on "has a box-score row", so with silent games in the history they now take a backup's statless games off twice. On
the 68-flag boards (2022-2025 weeks 3-17, players expected to play): backup TEs come in UNDER their projections in every band
(actual / projected targets 1.11-1.63); RB3s get 10% more carries than projected, RB4+ 16% more. With each layer off they run over
instead (TE bands 0.39-1.21, RB3 0.87, RB4+ 0.81). Candidates (all against the new 68-flag default): `te_off`
(-v2_backup_te_discount); `te_pieces` (+v2_backup_te_bands_pieces: only the bands that still discount - no row 0.93, special teams
only 0.39, 0-15% 0.87 - the rest 1); `te_silent` (+v2_backup_te_bands_silent: the bands as re-read, 0.93 / 0.39 / 0.87 / 1.07 /
1.08 / 1.21); `rb_060` (+v2_rb_participation_060: the RB model at 0.6 strength, the strength that meets RB3 and RB4+ in the middle);
`te_pieces_rb_060` (both). The bands and the strength are read off the harness window (mildly in sample).

**Pre-set bar (written before the run).** A TE variant passes when START-TE and EVERY-TE both improve (dRMSE < 0), START-ALL and
EVERY-ALL are no worse than +0.001, and no START position is worse with a Holm-adjusted p under 0.05; the passing TE variant with
the best START-TE wins, a tie within 0.002 going to the simpler (te_off, then te_pieces, then te_silent). `rb_060` passes on the same
terms with START-RB and EVERY-RB. If a TE variant and `rb_060` both pass, they ship together - confirmed by `te_pieces_rb_060` when the
TE winner is te_pieces (START-ALL at least as good as either alone), otherwise on the additivity of two layers that touch
different positions, said so. Shipping needs the user's sign-off.

### 2026-10-25 - Players with every game excluded stay on the board (CANDIDATE), pre-set bar
User: "jakobi lane is not projected on my week 7 board? He missing in the data or just an error?" An error. The data has him (BAL
WR, weeks 1 and 6, 8 targets, 47% of snaps; active for week 7). annotate_player_history_participation excluded BOTH games as
"partial replacement after teammate exit" - week 6 (his return from IR) on its own, week 1 (his debut) once the prior-season snap
seed marks the teammate who left as established - so player_hist had no row for him, the in-season pool never took him, and the
returning-player fallback needs a prior-season role a rookie does not have: off the board, not projected low. Week 7: four RB/WR/TE
with every game excluded - Ja'Kobi Lane and Elijah Sarratt (BAL, rookies) off the board, Ben Yurosek (MIN TE, 0.00) and Audric
Estimé (CLE RB, 0.86) back from last season. Candidate `v2_keep_fully_excluded_history` (`keep_excluded`): a RB/WR/TE whose every
game this season was excluded keeps those games (_keep_fully_excluded_players); QBs are left to the QB1 rules. On the live week 7
build: Lane 5.16 (2.96 targets), Sarratt 1.30, Yurosek 0.78, Estimé 5.04 (one fill-in game, 24% expected snaps); BAL's other
receivers give up the volume (Flowers 14.43 -> 13.36).

**Pre-set bar (written before the run).** The harness scores players both arms projected, so a restored player is outside it; it
measures what the flag does to everyone else (teammates' shares, players like Estimé re-projected from their own games). It passes
when START-ALL and EVERY-ALL are no worse than +0.001 and no START position is worse with a Holm-adjusted p under 0.05 - a
structural error (a player who plays and is not on the board) needs no gain to be removed. The restored players themselves are
scored by scripts/eval_restored_players.py from the run's variant boards: it passes unless, on the games they played, their
projections are over by more than 1.0 point a game on average (that would mean the excluded games inflate them - why they are
excluded). Both pass: ship (the user's sign-off). The paired scopes fail: read the variant boards for who moved before anything else.

### 2026-10-25 - RB layer / backup-TE discount result: no variant passes; the 68-flag default stays
Harness 2022-2025 weeks 3-17 against the 68-flag default (.sweeps/harness_silent_layers_2022-2025_wk3-17.log), dRMSE (negative =
better), [95% CI]:

| variant | START-TE | EVERY-TE | START-RB | EVERY-RB | START-ALL | EVERY-ALL | BOX-TE |
|---|---|---|---|---|---|---|---|
| te_off | -0.006 [-0.015,+0.003] | +0.004 [-0.002,+0.011] | 0 | 0 | -0.001 | +0.001 | -0.021 |
| te_pieces | -0.005 [-0.013,+0.004] | +0.003 [-0.002,+0.008] | 0 | 0 | -0.001 | +0.000 | -0.018 |
| te_silent | +0.002 [-0.011,+0.015] | +0.011 [+0.003,+0.019] | 0 | 0 | +0.000 | +0.002 | -0.026 |
| rb_060 | -0.001 | -0.001 | +0.001 [-0.004,+0.006] | +0.007 [+0.003,+0.012] | +0.000 | +0.001 | -0.000 |
| te_pieces_rb_060 | -0.006 | +0.002 | +0.001 | +0.007 | -0.001 | +0.002 | -0.018 |

By the pre-set bar none passes: every TE variant makes EVERY-TE worse (te_off and te_pieces help START-TE and the box-score games,
but the discount still earns its keep on the weeks a backup TE does not play at all), and rb_060 makes EVERY-RB worse (CI clear of
0) for no START-RB gain. No START position was worse at any Holm-adjusted p (all 1.0). The double count measured on the played
games is real, but on every game the model expected the player to play the layers as shipped are the better trade. Nothing changes;
the three candidate flags stay off.

### 2026-10-25 - A lone lead back takes a quarter of an out backup's volume (CANDIDATE), pre-set bar
User, week 7 of 2026: Atlanta's Brian Robinson (8.8 carries a game) is out and Bijan Robinson gets all of the volume - "some of
the backup volume must be allocated to the third string (even though the third string doesn't have any evidence)". The board:
Bijan 17.1 -> 24.1 carries (24.83 pts, 100% of ATL's RB carries); Khalil Herbert and Jam Miller (practice squad, put on the board by
`v2_rb_depleted_room_fill`) at 0. Cause: the RB vacancy pass gives the surviving backs VACANCY_SURVIVAL (80%) of an out back's
volume by allocator share; with one survivor he takes all of it, and the practice-squad backs only get what the 2x growth cap
cannot place - nothing, for a lead back. TEN (Pollard, 97% of the carries) and CAR (Hubbard, 95%) have the same shape this week.

Evidence (scratchpad rb2_out_study.py; 2021-2025, weeks 3-17; an established RB2 = 5+ carries a game over his last games, 2+
games, played one of the last two; RB1 10+ carries; RB2 did not play, RB1 did; drift of the 948 both-played weeks removed):

| games | n | RB2's carries | RB1 picked up | rest of the room | room kept |
|---|---|---|---|---|---|
| all | 121 | 7.75 | 24% (+-16%) | 57% | 81% |
| no third back with in-season games | 56 | 7.54 | 8% (+-22%) | 62% | 70% |
| third back with games | 65 | 7.93 | 36% (+-22%) | 54% | 89% |
| RB1 already 15+ carries | 52 | 7.39 | -3% (+-21%) | 71% | 68% |

The RB1 picked up ~none of the RB2's targets (-0.04 of 1.81). The shipped model on the harness base boards (2022-2025, the RB2
known out): the RB1 runs +3.7 carries high where there was no third back (22 games; -2.3 where there was one, 24) - but his
points bias there is only -0.1 (+-3.6), so carries are clearly off and points are not clearly off.

Candidate `v2_rb_lone_lead_vacancy` (`lone_lead`): when the only surviving back with a role is the team's lead back (his carries
before any redistribution at least every out back's), he takes LONE_LEAD_VACANCY_SHARE (0.25, the all-games estimate - the
no-third-back estimate is 8% but noisy) of the out back's carries and targets, not 80%; the rest of the reusable 80% goes to the
team's practice-squad candidates as their expected-value split, else stays unallocated (call-ups nobody projects). Rooms with a
second healthy back, and a backup left alone because the LEAD is out (PHI week 5, Shipley), are untouched. Tests:
tests/test_rb_lone_lead_vacancy.py.

**Pre-set bar (written before the run).** The rule fires a few times a season, so the paired scopes can only show harm; the rows it
moves are scored by scripts/eval_changed_rows.py from the run's variant boards (every (year, week, player) moved by more than
0.05 pts: the lead backs, lowered, and the practice-squad backs, raised). It passes when (1) START-ALL and EVERY-ALL are no worse
than +0.001 and neither START-RB nor EVERY-RB is worse at a Holm-adjusted p under 0.05; and (2) on the moved rows, every game
they were expected to play (no game = 0), the variant's RMSE is lower than the base's (point estimate below 0). Both pass:
ship-eligible (the user's sign-off). (1) passes and (2) fails: the share is right in carries and wrong in points (the lead back's
efficiency or TDs rise when the backup sits) - read the lead backs' points vs carries before anything else; do not sweep the share
on the harness.

Added the same day (user: "if there is a market line available for one of the practice squad backs the volume should entirely or
partially go to that backup back instead of an even split. If there are no lines then an even split is fine"). Separate candidate
`v2_ps_line_routing`: when any of a team's practice-squad candidates has a posted line this week (any book, any market, any pull
archived for the week - data.odds_weekly.players_with_lines), the practice-squad share goes to the one(s) with a line, split
equally among them; with none, the even split stands. It reads only that a line exists, never its number, so the model's
projections stay its own (no model + market blend). It applies wherever the practice-squad share is handed out (the lone-lead rule
and the depleted-room fill). "Entirely" rather than "partially": a back the books price is the one expected to dress; a back
with no line is most likely not elevated, so his expected-value share is mostly wasted. Live ATL week 7: Khalil Herbert has lines
at four books (rushing yards 7.5, i.e. about 2 carries), Jam Miller none - Herbert takes the whole share. The books' carries line
for Bijan is 18.5-19.5 (the lone-lead rule puts him near 19; the shipped model 24.1). Herbert's share (~4.8 carries) is above his
line; that is the size of the pool (the 57-62% the rest of the room took in 2021-2025), not the routing.

No lines are archived before 2026 week 3, so the 2022-2025 harness cannot test the routing: in it the flag is a no-op. The bar is
a live check instead: over 2026 weeks 3-7 (and each week from here, in the ledger), a practice-squad candidate the routing picks
must play (a box score or a snap) in most of those games - if lined backs sit as often as unlined ones, the routing adds nothing
and stays off. The user's call either way. A board kept in the app re-projects a team when its injury rows change or on Build
board; a line posted after that reaches the board at the next one (to wire into ui/board_session.board_inputs at ship time).

Revised before any run (same day, from the live week 7 build): the lone lead's rest no longer goes only to practice-squad
candidates - TEN (Spears and Singleton out, Pollard the lone lead) and CAR (Brooks and Dillon out, Hubbard) are not depleted
rooms, so they have no practice-squad rows, and the rest vanished although active depth backs sat on the board at ~0 (TEN:
Michael Carter, Julius Chestnut, Kalel Mullings; CAR: Trevor Etienne, Anthony Tyus III) - the third string the user meant. The
rest now goes to the team's other healthy backs on the board (active depth backs and practice-squad candidates; not a FB) by
expected snap share (equal when none has one - the practice-squad rows all carry the same floor), with their dependent stats at
the league per-opportunity rates (DEPLETED_ROOM_LEAGUE_RATES); with `v2_ps_line_routing`, to the one(s) with a posted line
when any has one. Live week 7 (default -> candidates; the books' carries line, for reference only - not an input):

| team | lead back | carries | books | the rest went to |
|---|---|---|---|---|
| ATL | Bijan Robinson | 24.0 -> 19.2 | 18.5-19.5 | Khalil Herbert 4.8 (the only one with a line; Jam Miller 0) |
| TEN | Tony Pollard | 20.6 -> 17.3 | 16.5 | Michael Carter +1.9, Kalel Mullings +1.4 (Chestnut 0 snaps) |
| CAR | Chuba Hubbard | 19.7 -> 17.2 | 17.0 | Trevor Etienne +1.6, Anthony Tyus III +0.8 |

The pre-set bar above stands for the revised rule (no run had started).

Line routing, the 2026 check: practice-squad RBs (roster status DEV the week before) in weeks 3-6 - 170 without a line, 1 played;
1 with a line (Jaydon Blue, PHI week 6), did not play. Too few to say anything; the routing rests on its logic and the user's call,
and the ledger will build the record from here.

### 2026-10-25 - Players with every game excluded: result - the flag misses its bar; revised to players with no prior-season role
Harness 2022-2025 weeks 3-17 against the 68-flag default (.sweeps/harness_keep_excluded_2022-2025_wk3-17.log), dRMSE:
START-ALL +0.002 [-0.001, +0.005], EVERY-ALL -0.000 [-0.002, +0.002], START-TE +0.009 [-0.002, +0.021], START-RB +0.002,
START-WR -0.000; Holm-adjusted p >= 0.22 everywhere. The restored players (scripts/eval_restored_players.py, 116 player-weeks,
38 players): on the games they played, RB -1.12 / TE +1.13 / WR -0.99 pts a game (-0.51 overall: under, not over); RMSE 3.2 / 2.4 /
5.7 against 7.3 / 2.8 / 7.6 for leaving them off. So the restored players pass and the paired scopes fail by the bar (START-ALL
+0.002 against +0.001).

Who moved (scripts/eval_changed_rows.py, written for the next candidate, run on these boards: 1,866 rows on both boards moved >0.05
pts; every-game RMSE -0.005 [-0.029, +0.023]): the harm is veterans whose only in-season game the filter had excluded because it
was cut short - with the flag that game became their history and replaced their prior-season line. Xavier Worthy 2025 week 4
(one snap in week 1, then hurt): 7.81 -> 1.01, scored 17.1; Chris Godwin 2022 week 4 10.6 -> 4.6; Jonathan Taylor 2023 week 6
7.7 -> 4.7; Tyler Higbee 2024 week 17; Jeff Wilson 2023 week 8. TE rows the flag lowered: +0.035 [-0.008, +0.077].

Revision, candidate `v2_keep_fully_excluded_no_prior` (`keep_no_prior`): the same rule only for a player with NO eligible
prior-season game at his position (the returning-player rule's own test, by identity) - the one who would otherwise be off the
board. A veteran stays on his prior-season line. Live week 7: Lane 5.32, Sarratt 0.00 (on the board), Estimé unchanged (he has a
prior-season role). **Pre-set bar:** the first flag's bar, unchanged (START-ALL and EVERY-ALL no worse than +0.001, no START
position Holm-worse at p < 0.05; restored players not over by more than 1.0 pt a game on the games they played).

### 2026-10-25 - Lone lead back / keep-excluded (no prior role): results
Harness 2022-2025 weeks 3-17 against the 68-flag default (.sweeps/harness_lone_lead_keep_no_prior_2022-2025_wk3-17.log; exact
pooled deltas from the weekly file).

**`keep_no_prior` (v2_keep_fully_excluded_no_prior): passes its bar.** START-ALL +0.0005, EVERY-ALL +0.0003 (both within +0.001),
START-TE +0.003 [-0.006, +0.008], START-RB -0.000, START-WR +0.000; Holm-adjusted p >= 0.92. The veterans the first flag hurt
(Worthy, Godwin, Taylor, Higbee) are untouched. Restored players (42 player-weeks, 17 players; .sweeps/eval_restored_players_
keep_no_prior.txt): on the games they played RB -4.46 (2), TE +0.78 (1), WR -1.32 (12) pts a game - under, not over (-1.6
overall); RMSE 4.5 / 0.8 / 6.4 against 9.6 / 0.0 / 8.1 for leaving them off. Ship-eligible: the user's sign-off.

**`lone_lead` (v2_rb_lone_lead_vacancy): misses its bar on both parts.** It fires rarely: 31 player-weeks in four seasons (13 lead
backs lowered, 18 depth backs raised; 12 team-weeks). (1) START-ALL +0.0019 (> +0.001), START-RB +0.006 [-0.004, +0.018], EVERY-ALL
+0.0007; Holm p = 1.0. (2) The moved rows (.sweeps/eval_changed_rows_lone_lead.txt), every game: RMSE +0.40 [-0.64, +1.46]. Lead
backs: carries bias +5.07 -> +0.53 (projected 19.8 -> 15.3, actual 14.8) but points RMSE 8.85 -> 9.80 [-0.65, +2.05] - they scored
18.1 a game against 16.7 projected by the base (D'Onta Foreman 33.0 on 16 carries, Omarion Hampton 27.5 on 12, Jordan Mason 23.6
on 16). Depth backs: RMSE 6.54 -> 6.37, carries bias -2.08 -> +0.92.

The bar's next step - the lead backs' points against their carries - on the 121-game study (scratchpad rb2_out_points.py, same
definition, drift removed): the RB1 gains +1.83 carries (+12%), +11.2 rushing yards (+17%), +0.04 rushing TDs, +0.08 targets and
+1.62 PPR points (+-1.77, +11%) - about 22% of the RB2's 7.2 points; no third back: +0.98 points (+-2.57). Points follow carries;
no efficiency jump. The 13 harness games ran hot, inside a wide interval. So the evidence for the rule (121 games, carries and
points, and the books' carries lines on the live board) and the harness (13 games, which cannot see it) disagree; by the pre-set
bar it does not ship. The user's call, as with v2_backup_te_discount; the share is not swept on the harness.

`v2_ps_line_routing` was not in the run (no lines before 2026 week 3); the user's call on its logic.

### 2026-10-25 - SHIPPED: `v2_keep_fully_excluded_no_prior`, `v2_rb_lone_lead_vacancy`, `v2_ps_line_routing` (DEFAULT_FEATURES = 71)
User: "all three on yes". keep_no_prior on its bar; lone_lead on the user's call against its bar (the 121-game study and the books'
carries lines against 13 harness games); line routing on its logic (no archived lines to test it). Week 7 with the default: Bijan
Robinson 19.2 carries / 21.8 pts (was 24.0 / 24.8), Khalil Herbert 4.8 / 4.4, Tony Pollard 17.4, Chuba Hubbard 17.2, Michael
Carter 2.3, Trevor Etienne 2.5, Ja'Kobi Lane 5.3 pts (was off the board). The app: ui/board_session.board_inputs folds a
fingerprint of the week's RB lines (data.odds_weekly.rb_lines_fingerprint) into the build's cache key, and
ui/board_pin.ruling_snapshot adds each team's RBs with a line, so a line posted after a build re-projects that team. Undo: remove
the three flags from DEFAULT_FEATURES. Watch: the lone-lead rows in the weekly ledger (lead backs' points against their carries).

### 2026-10-26 - Model sense-check audit: the in-season share pulled toward last season's (CANDIDATE), pre-set bar
User: "dig through projections and try to find bugs in the model ... things that don't make sense in trying to accurately predict
future games". Lead from the audit: in season a RB/WR/TE's expected snap share is the plain mean of his last <=4 appearances
(`expected_snap_share`), and nothing pulls it toward his prior role - the prior season's per-game rate is rescaled by current share
/ prior share, so the share decides the prior side of every volume rate too. One odd game is a whole role: Dylan Sampson (CLE 2026
week 7) had one appearance, week 1 with 0 offensive snaps (kick returns), and projected 0.0 against a 27% share in 2025 (36% before
his 2025 absence); Raheim Sanders and Audric Estimé were out, Sanders' carries went to Judkins and McLaughlin, Sampson scored 10.7.

Offline screen (scratchpad share_shrink_study.py; nflverse snap counts 2022-2025 weeks 3-17; RB/WR/TE with a snap-table row that
week; history = offensive-snap games; prior = last season's share when active, 4+ games; 15,115 rows): predict next week's share by
(n x observed + k x prior) / (n + k), n = appearances in the 4-game window.

| pos | pooled k | share RMSE k=0 | shrunk | fit without each season, scored on it |
|---|---|---|---|---|
| WR | 0.75 | 0.1853 | 0.1771 | 4 of 4 better |
| TE | 0.75 | 0.1549 | 0.1505 | 4 of 4 better |
| RB | 0.25 | 0.1415 | 0.1397 | 3 of 4 (2022 a tie) |

Both directions regress: a first game 0.25+ below the prior (obs 0.20, prior 0.57) went on at 0.28; 0.25+ above (obs 0.71, prior
0.32) at 0.61. Candidate `v2_share_prior_shrink` (SHARE_PRIOR_SHRINK_K = RB 0.25, WR 0.75, TE 0.75): applied to the observed share
(never a percentile fallback) of a player with n >= 1 and a prior share, before the depth-chart and vacancy steps; n = 0 stays with
the returning-role restoration. The offline screen scores shares, not points - the rate blend, the participation curve and the
team budgets sit between the two, so the harness decides.

**Pre-set bar (written before the run).** Harness 2022-2025 weeks 3-17 against the 71-flag default: verdict not REJECT; START-ALL
dRMSE <= -0.003; EVERY-ALL <= 0; START-WR <= 0; START-RB and START-TE no worse than +0.002; START-QB within +0.002; bias growth
within 0.3. Ship-eligible on the user's sign-off.

### 2026-10-26 - Sense-check audit: an excluded partial game still shows the role (CANDIDATE), pre-set bar
Second lead from the audit. The partial-game filter (`annotate_player_history_participation`) leaves an established player's sudden
low-snap game out of his history ("abrupt partial role after established workload": median of his last 3 shares >= 0.65, this game
<= 0.50 and <= 0.6 x that), reading it as an injury exit after which the old role stands. The data say the role does not stand.

Snap counts 2019-2025 (scratchpad partial_exclusion_study.py; the rule replicated on offensive-snap games; 625 such games with a
next appearance): the next share is 0.47 from a 0.77 role when he plays the next week (464 games) and 0.57 from 0.79 when he returns
from a missed game (161). Predicting it from the last 4 appearances:

| next appearance | without the game (the model) | with it | with it at weight 2 |
|---|---|---|---|
| played the next week | RMSE 0.332, bias +0.24 | 0.275, +0.15 | 0.244 |
| back from a missed game | 0.294, +0.19 | 0.233, +0.06 | 0.227 |

Without the game is the worst reading in all 7 seasons, every position, both groups. In points (scratchpad partial_points_check.py,
the 68-flag base arm of the 2026-10-25 harness boards, 2022-2025 weeks 3-17, rows with Availability > 0.5 that played): rows whose
last appearance was such a game run +1.49 pts over (243, played the next week) and +0.91 (92, after a missed game), every other row
-0.25; projected share 0.68 vs 0.48 played (WR 0.72 / 0.48, TE 0.71 / 0.50, RB 0.53 / 0.54 but points +1.73); every season over
(+0.44, +2.25, +2.18, +0.44), every projection band. C15 (2026-10-21) switched every exclusion off for rates and shares alike and
lowered every position (a third of a game read as a whole one in the per-game rates). This keeps the game out of the rates and lets
only the role read it.

Candidate `v2_partial_game_role_carry`: a RB/WR/TE whose last <=4 appearances include such a game has his counting stats scaled by
expected_snap_share with the game over expected_snap_share without it (`partial_game_role_multiplier`, weight 1, floor 0.40); the
game rolls out of the window like any other. Other exclusion types (blowout rest, partial replacement, QB splits) are unchanged.

**Pre-set bar (written before the run).** It moves about 2% of rows, so the paired scopes mostly show harm or none: (1) START-ALL and
EVERY-ALL no worse than +0.000 (point estimates), no START position worse at Holm p < 0.05, START-QB unchanged; (2) on the rows it
moves (scripts/eval_changed_rows.py, games played) RMSE lower than the base and the bias closer to 0. Both parts to pass;
ship-eligible on the user's sign-off. Same harness run as `v2_share_prior_shrink`, each its own variant against the 71-flag default.

### 2026-10-26 - Sense-check audit: the latest game counts double in the share (CANDIDATE, backlog L6), pre-set bar
Third lead, found while scoring the partial-game rule (the next share is predicted better with the latest game at weight 2 than 1).
Offline on every player-week (snap counts 2022-2025 weeks 3-17, RB/WR/TE active that week with 1+ appearance; next week's share):

| pos | equal weights | latest x2 | latest x2 + v2_share_prior_shrink |
|---|---|---|---|
| WR | 0.1815 | 0.1763 | 0.1737 |
| TE | 0.1510 | 0.1474 | 0.1454 |
| RB | 0.1442 | 0.1415 | 0.1404 |

Better in all four seasons at each position, alone and with the shrink. Candidate `v2_share_recency`: `expected_snap_share` weights
the latest of the <=4 appearances SHARE_RECENCY_LAST_WEIGHT = 2 (3 scores a little better; 2 is the round step, not swept).

**Pre-set bar (written before the run):** the `v2_share_prior_shrink` bar (verdict not REJECT; START-ALL <= -0.003; EVERY-ALL <= 0;
START-WR <= 0; START-RB and START-TE no worse than +0.002; START-QB within +0.002; bias growth within 0.3). A third variant in the same
run. If two or more of the three pass, their combination is the next run (they act on the same share), not a ship of each.

### 2026-10-26 - Data fix: a played week whose snap counts are not posted yet reads as unknown, not 0% (not a model flag)
Found by the sense-check audit. `data/loaders.py` fills a box-score row with no snap match with 0 and sets `has_snap_match` per
season, so from a Sunday until the snap counts are posted every player's latest game reads as a 0% snap game. On Monday evening
2026-10-26 (snap cache refreshed 18:16) the week 7 box scores were in and the snap counts held only the Thursday game: a week 8
board built then would have cut 67% of the 128 RB/WR/TE with a 60%+ share by 15% or more (Garrett Wilson 0.96 -> 0.73), every team
but Chicago. `mask_unposted_snap_weeks` (called right after the silent-games join) blanks `weekly_snap_pct` on the rows of a
team-week the snap source does not have, so the expected share and the other snap reads (all NaN-skipping) use the last known
appearances while the box-score stats still count; the build's data contract lists the team-weeks (`snap_counts_not_posted`).
Regular seasons 2021-2025 have snap counts for every team-week (only playoff weeks are missing), so history and the harness are
unchanged; a CLE week 7 rebuild is identical to before; a NYJ week 8 build now reads Garrett Wilson at 0.962. The first version
crashed every build (a missing team is NaN under pandas' string dtype and broke the sort) for about 1.5 hours on 2026-10-26 before
it was caught by the audit's own rebuild and fixed; `tests/test_unposted_snap_weeks.py` (3) covers it.

### 2026-10-26 - Sense-check audit harness: shrink, partial-game carry and recency all miss their bars (none shipped)
Harness 2022-2025 weeks 3-17 against the 71-flag default (`.sweeps/harness_audit_share_partial_2022-2025_wk3-17.log`, run 21:29-23:04
after the first launch ran out of memory when four CFB week_review jobs started a minute after it; both arms include the 10-26 data
fixes below). Each variant against its pre-set bar (entries above):
- `v2_share_prior_shrink`: START-ALL -0.001 [-0.004, +0.001] (bar <= -0.003), EVERY-ALL +0.001 (bar <= 0). **FAIL.**
- `v2_share_recency`: START-ALL -0.001 [-0.004, +0.003], START-TE +0.003 (bar <= +0.002). **FAIL.** (Backlog L6: tested.)
- `v2_partial_game_role_carry`: part 1 passes (START-ALL -0.001, EVERY-ALL -0.006 [-0.010, -0.003], EVERY-WR -0.011, no START
  position worse at Holm p < 0.05, START-QB unchanged); part 2 fails - on the 6,250 played rows it moves RMSE falls 6.310 -> 6.299 but
  the bias moves away from 0 (-0.21 -> -0.27; WR rows it lowered +0.28 -> -0.34, TE -0.01 -> -0.48). **FAIL.** Its gain is on
  games the player then sits: the partial game is often the first sign of an injury, which the share cannot know.
The offline share studies were right about the share (next-week share RMSE -2% to -4%), but at points level each moves ~0.001: the
per-game rates, team budgets and vacancy rules absorb most of a share error. All three stay CANDIDATE, off.

### 2026-10-26 - Data fixes: same-name players (not model flags)
Found by the sense-check audit tracing Justin Jefferson (MIN), whose 2026 history was read through a CLE rookie linebacker of the same
name. Four places read players by name, each fixed where it happens; none changes a player whose name nobody else carries.
1. **Snap counts** (`data/loaders.py` `snap_name_collisions` / `apply_snap_name_collisions`): the snap table is pivoted by name with
   `aggfunc='mean'`, so two players with one name in one week were averaged (Jefferson's 89% read 44.5% in week 5; Michael Thomas
   NO 2022 30/38/34% for 61/76/68%). Those player-weeks are re-read by the game's team (`game_team`, else the merged team). Such
   player-weeks with an offensive player, 2019-2026: Michael Thomas 2019 (15), Lamar Jackson 2020 (11), A.J. Green 2021-2022 (24),
   DJ Turner 2023-2024 (20), Jefferson 2026 (1). `tests/test_snap_name_collisions.py` (4).
2. **Roster merge** (`load_year_data`): the roster was deduped by full name before the gsis_id join, so one of two same-named
   players lost his team and dropped off the board. Backtests had no Josh Allen in 2022 (a JAX LB shares the name) and no Quinshon
   Judkins in 2025 (a stray id-less GB row in week 18), nor Michael Carter 2022-2023, Michael Thomas 2022-2023, DJ Turner 2023, Russell
   Gage 2025, Xavier Weaver 2024 - 145 player-weeks, back in the 10-26 harness base. Deduped by gsis_id now; an id-less row is kept
   only if no identified player has its name. 2026 had no skill player with a blank team, so live boards did not move.
3. **Identity by name** (`_identity_by_name`): a shared name took the id of whichever row sorted last - in 2026 the linebacker - so
   Jefferson's totals carried an id with no 2025 season and his prior was the WR position average from week 6 on. The offensive
   player's id now wins (`OFFENSE_IDENTITY_POSITIONS`). Where both seasons picked the same wrong id the prior still matched (checked:
   Lamar Jackson 2025 has his own prior either way).
4. **Name-grouped history** (`drop_shared_name_defenders`, current and prior seasons): `expected_snap_share` and the other
   name-grouped reads averaged the linebacker's 0% week into Jefferson's window (0.705 for his own 0.935). A defender's rows go when
   an offensive player with a different id has his name; a two-way player (one id) stays; the build lists them
   (`shared_name_defenders_dropped`: 2026 Brandon Johnson, Cam Miller, Devin Neal, DeVonta Smith, Justin Jefferson).
   `tests/test_identity_same_name.py` (5).
Week 8 (live build), Jefferson: share 0.705 -> 0.935, prior WR average -> his own (8.4 targets), 11.66 -> 13.07 pts.
Also: `scripts/eval_today_vs_market.py` now skips a week that is not final (week 7 on Monday evening built as a live week with no
injury report at all; weeks 3-6 re-score: today 7.31, live 7.40, Market 7.13, start-worthy).

### 2026-10-27 - Data fix: snap counts found by PFR id when the name differs (not a model flag)
User: "join Bam and Zonovan Knight's id". Bam Knight (ARI) is "Zonovan Knight" in the snap counts, so every 2026 game read 0%
(sense check #8). After the two name tiers and the same-name re-read, a row still without a snap value is filled from the raw snap
counts by (PFR id, week) - the roster's `pfr_id` against the snap counts' `pfr_player_id` - and `has_snap_match` / `snap_pct_avg` /
`snap_games_played` get the same season-level fallback (`snap_pct_by_pfr_id`, `fill_snap_pct_by_pfr_id` in data/loaders.py). A row
the name match found is never overwritten. Skill-position rows changed: 2019 22 (Bisi Johnson, Benjamin Watson), 2020 9, 2021 12
(Dee Eskridge, Joseph Fortson), 2022 18, 2023 5, 2024 8, 2025 0, 2026 4 (Bam Knight: 6 / 8 / 44 / 53%).
`tests/test_snap_name_collisions.py`.

### 2026-10-27 - Season trend study: the league leans to the run late, the board follows (no change)
User: does passing volume start high and lean to the run as the season goes on, partly from weather?
`scripts/analyze_season_trend.py`, docs/season_trend_2026-10-27.md.
- **League (2020-2025 pbp, 3,230 team-games).** Per week: pass attempts -0.065, designed rushes +0.068, neutral pass rate -0.0018.
  Over a season that is about 1 pass turning into 1 run per team-game (~3%). The rate is flat through week 8 and falls after.
- **Weather.** Outdoors, temperature takes the week slope on neutral pass rate from -0.0022 to -0.0004 (temperature +0.00084 per
  degree F, wind -0.0012 per mph; team-season fixed effects). Indoors neutral pass rate barely moves, but attempts fall about as
  much as outdoors. Yards per dropback: +0.0096 per degree, -0.042 per mph.
- **Board (2022-2025 weeks 3-17 base).** No drift in team or QB passing volume, nor in QB, WR, RB or TE points, by week or by game
  temperature. Two stat-level drifts did not survive a fast screen (fit on two seasons, scored on the other two, four ways):
  - RB carries run under in cold outdoor games (0.945 at 32F and below). A cold carries lift picks no lift or hurts held out.
  - TE1 targets run under late (0.901 -> 0.823; the league TE target share rises, the board's does not). A week-growing lift
    helps 3 of 4 folds slightly and hurts one. Watch item W9.
- **2026.** Weeks 3-6 ran 2-3 attempts above recent seasons, more than the normal lean explains. The board reached 1.046
  projected/actual in week 7 as passing cooled (W1).
Temperature stays out of the model.

### 2026-10-27 - Recency-weighted calibration: a first read (no change)
User (an idea from the CFB app): weight the calibration toward recent seasons instead of giving every past season equal value.
- **Current state: not done.** Every season in the calibration window counts the same. The points lines (WEEKLY_CALIBRATION,
  WR/TE cold/rest) are an unweighted `np.polyfit` over 2021-2025. The low end, the season anchor's s, the weather slopes
  (2015-2025) and the median curves are pooled the same way. Recency lives only in the player projections: in-season weights,
  and the prior season against the current one.
- **Test** (`scripts/eval_recency_calibration.py`): forward-chained, so each of 2023-2025 is calibrated from earlier seasons only,
  as live 2026 is from 2021-2025. Season weights are decay ** (seasons back). The baseline is the same forward fit at equal
  weights. The low end and the anchor stay as shipped.
- **QB and RB:** each season's own line bounces with no trend; recency only adds noise (RB +0.001 to +0.006).
- **WR and TE:** the in-season lines drift. The WR slope goes 0.950 (2021) to about 1.0 (2024-25); TE goes 0.990 to 1.03-1.06.
  Recent seasons want less shrink at the top.
- **Result, WR/TE lines only, decay 0.5:** START-ALL -0.0019 [-0.0033, -0.0006] (30-15 weeks), TE -0.0068, WR -0.0025,
  EVERY-ALL -0.0008. No season is worse (2023 -0.0001, 2024 -0.0035, 2025 -0.0023).
- **Size of the move for 2026** (decay 0.5 against an equal fit):
  - a WR rest-of-season raw 22 goes 21.79 -> 21.94;
  - a TE raw 15 goes 15.42 -> 15.69;
  - a TE raw 22 goes 22.49 -> 22.89.
- **Caveat:** it rides on a line re-fit, and the 2026-10-25 re-fit did not beat the shipped scale held out. A harness run cannot
  judge either, because the lines are fit on its seasons.

Backlog M11, candidate (not built).

### 2026-10-27 - Shipped: `v2_recency_calibration_wrte` (DEFAULT_FEATURES = 72)
User: "yeah do this for WR/TE" (follow-up to the first read above).
- **What it does.** The shipped WR/TE points lines (WEEKLY_CALIBRATION_BY_BUCKET cold/rest) get the difference between two fits on
  the 2026-10-25 `calibration_lab_silent` dump, 2021-2025: one weighting each season 0.5 ** (seasons back from 2025), one equal.
  - The deltas (RECENCY_CALIBRATION_DELTA, slope / intercept): WR cold -0.0036 / -0.0277, WR rest +0.0094 / -0.0614, TE cold
    +0.0004 / -0.0230, TE rest +0.0201 / -0.0348.
  - QB/RB lines, the low end and the season anchor are unchanged.
  - It is a `points_scale` dict, so every calibration call site reads it. A fit `v2_points_scale_v6` takes precedence.
- **Why the delta, not a re-fit.** The 2026-10-25 re-fit of the lines did not beat the shipped scale held out, so only the part the
  season weights add is moved onto the shipped lines.
- **Evidence for this exact form** (forward-chained: each of 2023-2025 takes its delta from earlier seasons only, scored against the
  shipped lines):
  - START-ALL -0.0008 [-0.0022, +0.0005] (27-18 weeks);
  - START-TE -0.0049, START-WR -0.0005, ALL -0.0008 [-0.0016, -0.0001], EVERY-ALL +0.0001;
  - by season: 2023 -0.0002, 2024 -0.0023, 2025 -0.0000;
  - TE bias -0.63 -> -0.58.
  - This is smaller than the first read's re-fit-against-re-fit -0.0019. A harness run cannot judge it, because the lines are fit
    on its seasons.
- **2026 week 6 rebuild, on against off.**
  - Top WRs rise +0.05 to +0.08 (Nacua 22.41 -> 22.49) and top TEs +0.22 to +0.26 (McBride 17.37 -> 17.63, Kittle 15.31 ->
    15.54).
  - QB and RB points are unchanged except through the vacancy pass, which runs after calibration and weighs recipients partly by
    calibrated points. On SF and PHI (players out), seven pass catchers moved +/-0.07 targets and Dameon Pierce -0.37 carries.
- **Note for later re-fits:** a new calibration dump's `final` includes the flag, so `fit_points_scale.py`'s shipped-pipeline
  reproduction will differ on WR/TE rows unless it adds the delta.
- `tests/test_recency_calibration_wrte.py` (5).

### 2026-10-28 - Calibration audit, plan and pre-set bars (written before the dump and any analysis)
User: "check and make sure we are calibrating to the best of our ability, this is the final step of the model essentially and it
can really complete the accuracy but can also really falter and fail so make sure we are doing it completely and accurately. If you
think of any new ideas/changes do it for the other positions as well."

The calibration step is everything between the stat line and the shown total: top-end yardage (weeks 3+), the points lines
(WEEKLY_CALIBRATION, WR/TE cold/rest + RECENCY_CALIBRATION_DELTA, half strength), the low end, the sidelined/zero restore, the
opening-week stat lines (weeks 1-2), the season anchor, the Questionable cut and the expected-points luck step.

**Found before any data (code read).**
- The last two calibration checks (the 2026-10-25 points-scale re-fit and the 2026-10-27 recency deltas) used
  `calibration_lab_silent.csv`, a dump of `silent_snapcurve_lite`: the RB participation model and the backup-TE discount OFF. What
  shipped (`silent_snapcurve`) keeps both, and three flags and the 10-26/27 data fixes came after. Those layers act on low RB/TE
  projections, where the low end works. So nothing has yet checked the calibration on the model as it ships.
- Every call site (the per-position pass, the re-score after vacancy/capacity, top-end yardage, the anchor) reads the same
  `points_scale(feats)` and low-end switch; the order is the documented one.
- The lines are fit on Full PPR and applied in every scoring mode. All 27 live ledger boards are Full PPR, so the record is not
  affected; Half-PPR/Standard boards get Full-PPR intercepts.

**Dump.** `.sweeps/calibration_lab_v8.csv`: today's 72-flag default as the harness base arm (+ the replay flags, +
v2_historical_ourlads for week 1), 2021-2025 weeks 1-18, every stage recorded (scripts/calibration_lab.py).

**Part 1, is today's calibration still fit to today's model (in sample, all five seasons).** Each fitted set re-fit on the v8 dump
with its own structure and target: the points lines (played rows, k 0.5) with the recency delta re-derived, the low end (every
expected game), the anchor s, the Questionable factor, the luck factors. A set is called stale when its re-fit gains more than
0.002 RMSE on its own scope (START-ALL for the lines and anchor, EVERY-ALL for the low end, START-WR for the Questionable cut,
START-WR/TE for luck); a stale set then needs the held-out check below before any change. Also read: bias by projection band and
position, the slope of actual on shown points by position and season phase (weeks 3-4, 5-8, 9-12, 13-17), and weeks 1-2 and 18.

**Part 2, new ideas, every position.** Forward-chained (each of 2023-2025 from earlier seasons only, the way 2026 is predicted),
the idea re-fit against the shipped structure re-fit on the same seasons, scored harness-style (PLAYED START pools = union of both
arms' top-N, PLAYED ALL, EVERY-ALL; weeks 3-17; 95% CI over weeks):
- recency-weighted lines at QB and RB (re-derived on v8; WR/TE re-derived too);
- season-phase lines at QB and RB, and the cold/rest boundary (week 4 now) at 5-8, and three phases;
- a top-end knot (its own slope above a high knot, the mirror of the low end), every position;
- a shrink that depends on the evidence behind the projection (games this season), every position;
- a low end for QB (QB has none: a QB projected 1-5 raw points gets the 4.15 intercept);
- the post-line steps at the positions that do not have them: anchor s for QB, the Questionable cut for RB/TE/QB, luck for RB/QB.

An idea passes when START-ALL dRMSE <= -0.001 with the CI upper bound below +0.001, no START position worse by more than +0.002,
ALL and EVERY-ALL no worse than +0.0005, and no test season worse than +0.001 on START-ALL. An idea aimed at another scope (the QB
low end: EVERY-QB/ALL) passes when that scope improves with its CI below 0 and START-ALL moves less than 0.0005. A passing idea's
shippable form (moved onto the shipped constants, as the recency delta was) must then be no worse than shipped on START-ALL
forward-chained, with no season worse than +0.001. Each goes behind a named flag and ships only on the user's sign-off.

**Added before the v8 run, after a debug run of the script on the old dump** (so these were written having seen that dump's
reliability table: week 18 runs +0.7 to +1.8 high at every position, and the QB low end's knot of 12 reached the START pool):
- the QB low-end knot grid is 4 / 6 / 8 raw points (12 touched startable QBs; the idea is about QBs projected a few points);
- a week-18 line at every position, scored on week 18 alone, forward-chained: same bar as the other ideas, read on week 18
  (small samples: about 100 START rows per position across the three test seasons);
- the shippable-form check runs automatically for each passing idea: a line idea moves onto today's constants as the delta (idea
  minus reference, fit on earlier seasons only), any other part is taken as fit; bar: START-ALL <= 0 against today's pipeline, no
  season worse than +0.001.
- added after reading the 2026 live boards (weeks 3-7, pre-kickoff, paired START pool, n 715): the calibration step helps a little
  overall (raw 7.346 -> shown 7.321; QB 6.775 -> 6.608, RB 7.256 -> 7.236, WR 7.680 -> 7.674, TE 7.190 -> 7.249), but the slope of
  actual on the shown number is 0.75-0.82 at every position against the market's 0.90-0.99: the board's spread is too wide. The
  lines calibrate the raw number; the anchor, the Questionable cut and the luck step then move it, and nothing calibrates the
  number that is shown. Idea: a **final-stage line** - after every step, actual = a + b * shown per position (all weeks, or weeks
  3-8 / 9+), fit on START rows, k 0.5 and 1.0 - forward-chained under the same bar; and every idea is also scored on 2026 weeks
  3-7 rebuilt with today's code (`.sweeps/calibration_lab_v8_2026.csv`), fit on 2021-2025, as a read (one season, not a gate).
- added after the first v8 results and the 2026 read (written before this idea was run): a re-fit of the season anchor's single s
  (RB 0.75 -> 0.88, WR 0.69 -> 0.82, TE 0.84 -> 1.03) is mixed forward on history (2023 +0.016, 2024 -0.003, 2025 -0.010) but
  -0.036 START-ALL on 2026 weeks 3-7. The anchor's own write-up found the model's departure from a player's to-date mean
  right-sized in weeks 3-6 and too big only from week 7, yet one s is used from the second game on. Idea: **the anchor's s by the
  number of games in the player's mean** (2-3 / 4-6 / 7+), fit per position on training START rows; RB/WR/TE, and the same with
  QB added. Same bar, forward-chained on 2023-2025, then the 2026 read.

### 2026-10-28 - Calibration audit, results: two re-fits pass; the anchor is the user's call; everything else stays
Dumps: `.sweeps/calibration_lab_v8.csv` (today's 72 flags, 2021-2025 weeks 1-18, 45,270 rows) and
`.sweeps/calibration_lab_v8_2026.csv` (2026 weeks 3-7, 2,384 rows). scripts/audit_calibration.py; outputs
`.sweeps/audit_calibration_v8.txt`, `_v8_2026.txt`, `_v8_anchor_games.txt`, `_v8_2026_anchor_games.txt`.

**A dump bug found and fixed.** The replay of today's constants missed 33 rows by up to 1.5 points: A.J. Green (2021-22) and
Spencer Brown (2022). scripts/calibration_lab.py built the anchor's season mean by name without the 10-26 namesake drop, so a
defender's games got in; the board itself was right. Fixed in the dump script (drop_shared_name_defenders), and both dumps
patched (scripts/patch_dump_anchor_inputs.py, 61 + 1 rows). After that the replay reproduces the board to 0.015 on every row.

**Part 1, today's constants against an in-sample re-fit on today's model (weeks 3-17).**

| set | re-fit | gain on its own scope | stale (> 0.002)? |
|---|---|---|---|
| points lines (the shipped way, every played row) | QB (0.850, 2.13) etc. | START-ALL +0.0044 (worse) | no |
| recency delta re-derived | within 0.02 of shipped | - | no |
| low end | WR/TE slope 1.2 -> 1.1 | EVERY-ALL -0.0008 | no |
| anchor s | RB 0.88, WR 0.82, TE 1.03 | START-ALL -0.0018 | no (borderline) |
| Questionable WR | 0.79 | START-WR -0.0010 | no |
| luck WR / TE | -0.21 / -0.33 | START-WR -0.0002 / START-TE -0.0077 | **TE yes** |

Reliability (shown vs actual, weeks 3-17): every position within about +-0.5 in the bands that matter; the top of the pool runs a
little high (QB #1-3 +0.68, TE #1-3 +0.52, WR #9-12 +0.67); week 18 runs high at every position (+0.8 to +1.85, QB slope 0.42);
week 1 QB +1.34; weeks 3-4 are over-dispersed (slope of actual on shown WR 0.74, TE 0.48, RB 0.80).

**Part 2, ideas, forward-chained 2023-2025 against the shipped structure re-fit (bar above); then 2026 weeks 3-7 (fit 2021-2025).**

| idea | history START-ALL [CI], by season | verdict | 2026 read |
|---|---|---|---|
| lines fit on START rows | -0.0015 [-0.0038,+0.0007]; -0.0026 / -0.0007 / -0.0011 | **PASS**; shippable -0.0010, ALL -0.0050 | -0.0110 (TE -0.035) |
| luck step for QB | -0.0024 [-0.0043,-0.0004], QB -0.0136 | pass; shippable form misses (2023 +0.0011) | -0.0071 |
| recency at QB / RB (0.7, 0.5) | +0.0000 to +0.0001 | fail | ~0 |
| WR/TE recency off (equal weights) | +0.0013 (recency better: 2024, 2025) | fail | -0.0037 (equal better) |
| fit on the weeks the line applies | +0.0003 | fail | - |
| fit above the low-end knot | +0.0000 (ALL -0.0050) | fail | - |
| strength k 0.75 / 1.0 | -0.0005 / +0.0036 (seasons swing +-0.015) | fail | - |
| phase split, every position, cold <= 4/5/6/8 | +0.0010 to +0.0055 | fail | - |
| three phases | +0.0004 to +0.0021 | fail | - |
| top-end knot, any position | -0.0003 to +0.0018 | fail | - |
| slope by games this season | -0.0004 to +0.0012 | fail | - |
| QB low end | no change (nothing beats today's line on QBs under 8 raw) | fail | - |
| anchor for QB; Questionable cut for RB/TE/QB; luck for RB | +0.0004; -0.0004/+0.0020/+0.0011; +0.0060 | fail | RB luck -0.015, QB anchor -0.006 |
| final-stage line (k 0.5/1.0, one or two phases) | -0.0019 to +0.0058 (2024 worse) | fail | -0.012 to -0.019, CIs span 0 |
| week-18 line (scored on week 18) | -0.0081 [-0.070,+0.091] | fail | - |
| anchor s by games in the mean | +0.0061 / +0.0059 | fail | -0.024 / -0.031 |
| anchor s re-fit (single s) | +0.0008; +0.0159 / -0.0031 / -0.0105 | fail | **-0.0356** |

The stale TE luck factor, its held-out check (TE re-fit on earlier seasons only, today's other constants): START-ALL -0.0012
[-0.0033,+0.0006], START-TE -0.0092, better in all three seasons (START-TE -0.0083 / -0.0036 / -0.0151) - **passes**.

**The constants as coded** (`points_scale`, `expected_points_luck_factors`, `season_anchor_factors`), against today's board:

| flag(s) | history 2021-2025 (in sample) | 2026 weeks 3-7 (unseen) |
|---|---|---|
| `v2_points_lines_start_rows` | START-ALL -0.0026, every season better | -0.0110 [-0.0205,-0.0013] |
| `v2_luck_te_refit` | -0.0010 (EVERY-ALL +0.0020) | -0.0106 [-0.0150,-0.0043], TE -0.075 |
| both | -0.0031, every season better | **-0.0206 [-0.0322,-0.0090]**, TE -0.102, ALL -0.031, EVERY -0.025 |
| `v2_anchor_s_refit` | -0.0022; 2021 +0.010, 2022 -0.011, 2023 +0.008, 2024 -0.0075, 2025 -0.0106 | -0.0344 [-0.0392,-0.0270] |
| all three | -0.0045 | -0.0467 [-0.0643,-0.0260] |

The start-row lines act mostly in weeks 1-4 (history weeks 3-4 START-ALL -0.0055 and every game -0.0082; weeks 5-17 flat): the
WR/TE cold lines fit on every row were pulled by the low bulk (WR cold (0.859, 1.264) -> (0.754, 2.692), TE cold (0.818, 0.964) ->
(0.663, 2.704)). A rebuilt 2026 week 7 with all three flags matches the offline replay to 0.05 on 460 of 467 rows (the rest are
the vacancy pass's knock-on, up to 0.30, PIT/SF/GB); the biggest moves are TEs (+-1.3) and a few RBs (about 1).

**Status.** `v2_points_lines_start_rows` and `v2_luck_te_refit` passed their pre-set bars: candidates for the default on the user's
sign-off. `v2_anchor_s_refit` missed (2023 worse in every phase; 2024, 2025 and 2026 better): the user's call. Watch: QB luck
(near-miss), the WR/TE recency weighting (2026 so far prefers equal weights), week 18 (+1 high at every position; a week-18 line is
too noisy to fit). Not changed: Half-PPR/Standard boards still use Full-PPR lines (every live board is Full PPR).
`tests/test_calibration_audit_flags.py` (6).

### 2026-10-28 - Calibration audit, shipped: start-row lines, TE luck, a weaker anchor and QB luck (DEFAULT_FEATURES = 76)
User: "ok yeah go ahead and weaken the season anchor if that looks good" and "the QB luck correlation is really close and
generally helps? This is probably worthwhile". On: `v2_points_lines_start_rows`, `v2_luck_te_refit`, `v2_anchor_s_refit` and a
new `v2_luck_qb`. Checks made before shipping (scratch scripts on the v8 dumps, offline replay):

**How far to weaken the anchor.** s = shipped + f x (re-fit - shipped), on top of the start-row lines and TE luck, START-ALL
against that board:

| f | s RB / WR / TE | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 wk 3-7 |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.815 / 0.755 / 0.92 | +0.0028 | -0.0092 | +0.0020 | -0.0062 | -0.0069 | -0.0188 |
| 0.75 | 0.848 / 0.787 / 0.96 | +0.0064 | -0.0108 | +0.0049 | -0.0078 | -0.0090 | -0.0246 |
| 1.0 (shipped) | 0.88 / 0.82 / 1.0 | +0.0109 | -0.0108 | +0.0079 | -0.0081 | -0.0099 | -0.0284 |

Half costs the two bad seasons less but gains less in every season since 2023, and a fit on 2024-2025 alone is weaker still (RB
0.92, WR 0.88, TE 1.13): the full re-fit.

**QB luck, centered.** The feed over-expects QBs: their mean luck on the fit rows is -0.50 per game (2022 -1.26, 2025 +0.08; WR
+0.33, TE +0.36), so a plain b x luck nudges every QB up (START-QB bias +0.32 -> +0.38) and hurts every late scratch (actual 0):
EVERY-QB +0.015 [+0.003, +0.027] in sample. Centered, b x (luck + 0.50), the bias stays put. b = -0.11 (2021-2025 in sample; by
season -0.18 / +0.08 / -0.02 / -0.18 / -0.50, 2026 -0.30). Forward-chained (b and the center fit on earlier seasons) against
today's board, START-ALL by season:

| QB luck | 2023-2025 START-QB [CI] | EVERY-QB | 2023 | 2024 | 2025 | 2026 START-QB |
|---|---|---|---|---|---|---|
| plain | -0.0075 [-0.0154, +0.0006] | +0.0015 | +0.0007 | -0.0012 | -0.0034 | -0.0284 |
| centered (shipped) | -0.0072 [-0.0151, +0.0007] | -0.0019 | +0.0002 | -0.0006 | -0.0033 | -0.0273 |

In sample at -0.11 the QB step is worse in 2022 and 2023 (START-QB +0.028, +0.006): the newer seasons carry it. Typical move
+-0.3 points (QB luck sd 2.8 per game). The board's "how the point total is built" row names the center.

**TE/WR luck under the weaker anchor.** The in-sample luck fit moves to TE -0.24, WR -0.13 once the anchor is weaker; 2021-2025
prefers TE -0.24 (START-TE -0.004) but 2026 weeks 3-7 prefer -0.33 (START-TE +0.018 at -0.24), and the TE fit has grown more
negative season by season (fit on seasons before 2023/24/25/26: -0.14/-0.17/-0.19/-0.24). Kept at TE -0.33, WR -0.18.

**The four together against today's (72-flag) board:**

| scope | 2021-2025 (in sample) | 2026 weeks 3-7 (fit 2021-2025 only) |
|---|---|---|
| START-ALL | -0.0053 [-0.0157, +0.0043] | **-0.0505 [-0.0737, -0.0214]** |
| START QB / RB / WR / TE | -0.004 / -0.011 / -0.001 / -0.008 | -0.032 / -0.055 / -0.033 / -0.111 |
| ALL / EVERY-ALL | +0.0010 / +0.0047 | -0.0447 / -0.0343 |
| EVERY-QB | +0.0268 [+0.0124, +0.0412] | +0.0001 |
| START-ALL by season | 2021 +0.0061, 2022 -0.0072, 2023 +0.0067, 2024 -0.0127, 2025 -0.0196 | |

On record: 2021 and 2023 are worse (the anchor), and in sample the every-game QB scope is worse (the start-row QB line lifts low
QB projections, backups and late scratches; the QB luck step adds a little), not in 2026. The audit script now replays the
constants of DEFAULT_FEATURES (`shipped_config(feats)`, the luck center included); the v8 dumps were built on the 72-flag model,
so replay them with `--replay-without v2_points_lines_start_rows,v2_luck_te_refit,v2_anchor_s_refit,v2_luck_qb`.

Wiring: 2026 week 7 rebuilt with the 76 flags (harness base arm) matches the offline replay to 0.05 on 460 of 467 rows (the rest
the vacancy pass's knock-on, up to 0.30, PIT/SF/GB). Mean |move| against the 72-flag board QB 0.15, RB 0.16, WR 0.20, TE 0.28;
the biggest are TEs (+-1.35) and a few RBs (about 1); QBs move up to +0.77 (Brissett, Jones: unlucky so far). Suite: 1001 passed.

### 2026-10-28 - Deep audit, and a prop probability engine (tooling; no model flag changed)
User: "build a memory intensive test ... identify flaws, strengths, new factors we can't currently see ... the capability of
building prop specific accuracy for prop betting going forward". `scripts/deep_audit.py` rebuilt every board of today's model:
- 2021-2025 weeks 1-18 and 2026 weeks 1-7, with the harness injury replay;
- 97 boards, 48,609 player-weeks;
- each row joined to the result, the player's history, the opponent, team volume, the game's context and the teammates out.

Findings are in `docs/deep_audit_2026-10-28.md`. In short:
- **Points:** clean. A boosted residual model finds nothing held out, and game context shows no bias.
- **Stat columns:** they overshoot a player's own level.
  - Of the gap between the projection and the player's own average, only part comes true: WR targets 65%, TE targets 58%, RB
    carries 75%, QB rushing 43-51%. QB passing is about 100%.
  - The points layer absorbs this for points; backlog M13 is the board flag candidate.
- **Week 18 and week 1:** weak (backlog W10).
- **High calls:** information the market has, not spread.

New `data/prop_probability.py`:
- Recalibrates each stat projection per position. It is a ridge fit on the projection, the season to date, the last 3 games and
  last season. QB attempts, completions and INT are left as projected.
- Reads P(over) from the empirical spread of results at that level.
- The Poisson/Normal shape that data/market_devig.py assumes is too narrow for volume stats: its 50% interval held 35-43% of
  results.
- Engines are in `data/prop_engines.json`, fit 2021-2026.

2026 weeks 3-7, scored with an engine fit on 2021-2025 on the live pre-kickoff boards, closing lines (Pinnacle, then DraftKings):
- Brier 0.255 against the books' de-vigged 0.248; best shrink toward 1/2 is 0.34.
- The model's side at a 5%+ gap: receiving yards 55.0% (467), receptions 54.3% (519), rushing yards 53.8% (221), passing yards
  37% (54), attempts 38% (88).

`scripts/prop_scorecard.py` keeps the record weekly; `--sheet WEEK` writes a week's sheet. Neither the board nor the app's
numbers change. Suite: 1006 passed.

### 2026-11-01 - Stat columns pulled toward the player's own level (candidates, off), and the count-line shape
User: "yeah start working through this: Board flag v2_stat_recal_own_history (backlog M13) ... Also look into the too narrow
poisson shape for attempts targets and receptions".

**`v2_stat_recal_own_history` (weeks 3-17) and `v2_stat_recal_own_history_edges` (weeks 1, 2, 18), both off.** Each listed stat
moves to b + k (stat - b) on the if-active level (the stat / (Availability x Workload If Active), multiplied back):
- b = the player's box-score season to date after 3+ games, else last season's per-game after 4+ games; no b, no change.
- Only rows projected for 3+ points, the population k was fit on. Without that floor a player the board has near 0 (usually not
  expected to play) is pulled up: 2026 week 8, Van Jefferson at 0.00 points went from 0.06 to 1.36 targets.
- QB rows only for the projected starter. QB passing, completions and TDs are not touched.
- The point total is not changed, so the stat line no longer scores to 'Model Proj Pts' exactly (as with the points line, anchor
  and luck). The earlier value is kept in `_pre_recal_<stat>`; the ledger records it and `data/prop_probability.py` reads it,
  since the prop engine does its own recalibration. The Rankings popup shows the step as "Own-level pull Δ".

Bar set first (`.sweeps/stat_recal_bar.md`). `scripts/eval_stat_recal_own_history.py` on the deep-audit panel, k fit held out
by season, stat MSE on rows projected 3+ points (weeks 3-17):

| stat | k (up / down) | 2021-2025 pooled | seasons better | 2026 wk 3-7 |
|---|---|---|---|---|
| QB rushing attempts | 0.33 / 0.93 | -5.9% | 5 of 5 | -3.4% |
| QB rushing yards | 0.33 / 0.99 | -3.4% | 5 | -1.7% |
| RB carries | 0.80 / 0.69 | -1.8% | 4 | -1.6% |
| RB rushing yards | 0.85 | -0.3% | 4 | -0.5% |
| RB targets | 0.76 | -0.9% | 4 | -1.4% |
| RB receptions | 0.61 / 0.92 | -1.0% | 4 | +0.1% |
| RB receiving yards | 0.67 / 0.96 | -0.5% | 5 | -1.3% |
| WR targets | 0.64 | -2.3% | 5 | -1.6% |
| WR receptions | 0.58 / 0.78 | -1.3% | 4 | -2.1% |
| WR receiving yards | 0.76 | -0.7% | 4 | +0.2% |
| TE targets | 0.59 | -2.7% | 5 | -5.1% |
| TE receptions | 0.58 | -2.4% | 5 | -2.5% |
| TE receiving yards | 0.69 | -1.0% | 5 | +0.5% |

QB passing attempts and yards failed (k 0.98 / 1.00; 1 and 0 seasons better). Asymmetric k only where it beat one k in 4 of 5
seasons and pooled.

Weeks 1, 2 and 18 sit under their own flag, with one symmetric k per week. Their asymmetric fits went negative or above 1 (TE
week-2 receiving yards up -0.40, RB week-18 receiving yards down 1.37), so they take one k: stricter than the bar.
- 2021-2025: the week-1 board's departures from last season mostly do not come true. Week-1 k: WR targets 0.17, RB carries 0.27.
- Gains: WR week-1 targets -14% (5 of 5), RB week-1 carries -27% (4 of 5), TE week-2 targets -10%.
- **2026 went the other way for WR** (one week each, about 90 rows): week-1 targets +5.7% MSE, week-2 targets +6.7%. RB week 1
  improved (carries -19%).
- Left out: TE week 1 (k ~1), RB week-2 targets, RB week-1 receiving yards, week-18 RB rushing and WR.

Checks:
- The 2026 posted-line side record (board stat vs the market's implied mean, last priced line before kickoff) is not gated. ALL
  51.9% -> 51.7%; at a 5%+ gap 51.7% -> 52.7%. WR receptions went 50.2% -> 54.4% and WR yards 52.0% -> 52.8%; RB carries
  57.3% -> 54.1% and QB rushing yards 49.6% -> 47.1%.
- **Medians.** `data/weekly_median.py`'s curves were fit on unpulled means. On pulled means their absolute error is lower for most
  stats, but TE share above the median falls from 0.47-0.48 to about 0.45 and QB rushing rises from 0.50 to 0.53. If the flag
  ships, re-fit MEDIAN_CURVES on the pulled means.
- **Wiring.**
  - 2026 week 8 live, 76 flags with and without the flag: 'Model Proj Pts' and 'Raw Model Proj Pts' identical.
  - 83 carry rows and 186 receiving rows moved. Mean |move|: 0.11 targets, 0.07 receptions, 0.68 receiving yards, 0.18 carries.
  - Largest moves: Zay Flowers receiving yards 61.3 -> 71.0; Josh Allen rushing yards 49.2 -> 43.0; Savion Williams targets
    4.16 -> 2.98.
  - The popup stat lines match the board.
  - 2025 week 10 replay: the builder reproduces the offline formula, with the panel's history columns as baselines, on 1,646
    player-stat rows, 0 mismatches.
- If shipped, both flags join POST_CALIBRATION_FEATURES (the opening-week stat lines are fit on a dump's stat lines).
- Suite: 1016 passed.

**Count-line shape (`scripts/eval_count_line_shape.py`, bar `.sweeps/count_shape_bar.md`).** Only `data/market_devig.py`
inverts a count line with a Poisson. The model's count medians are an empirical curve, and the prop engine reads an empirical
spread. Neither uses a Poisson for volume counts.

The 2026 archive has priced lines for attempts, carries and receptions; there are none for targets or completions.

2026 weeks 3-7, last priced line before kickoff, NB size r fit leave-one-week-out:

| market | lines | r | log-lik/line Poisson -> NB | weeks NB better | 50% interval Poisson -> NB | implied-mean MSE Poisson -> NB | bias Poisson / NB / line |
|---|---|---|---|---|---|---|---|
| passing attempts | 145 | 25 | -3.789 -> -3.594 | 5 of 5 | 0.39 -> 0.57 | 72.87 -> 72.01 | -1.10 / -0.74 / -1.18 |
| carries | 235 | 15 (RB 12, QB Poisson) | -2.899 -> -2.810 | 5 | 0.44 -> 0.56 | 20.17 -> 20.34 | +0.18 / +0.42 / +0.04 |
| receptions | 768 | 10 (RB 6, TE 8, WR 15) | -2.079 -> -2.059 | 4 | 0.44 -> 0.50 | 4.603 -> 4.618 | -0.06 / +0.05 / -0.18 |

The shape is too narrow, but the implied mean (the only thing market_devig returns) barely moves: +0.4 attempts, +0.2 carries,
+0.1 receptions. Its accuracy differences are within 1-2 standard errors, and each direction traces to a market bias, not the
shape:
- **Attempts:** the NB's higher mean helps because 2026 QBs out-threw their lines (line bias -1.18). A wider symmetric shape fits
  attempts best (log-lik -3.573) but gives the worst mean.
- **Receptions:**
  - WR/TE, where the over is priced fairly (over rate 0.48 vs p_over 0.48-0.49): the NB removes a small low bias (-0.09 / -0.07 ->
    +0.02 / +0.03) at equal MSE.
  - RB: the over is overpriced (hit 0.43 vs 0.49), so the NB's higher mean loses.
- **Carries:** wider than Poisson but not right-skewed. A symmetric shape with variance 2 x mean fits RB carries best and the line
  alone is nearly unbiased. QB carries are narrower than Poisson.

By the bar only passing attempts switch to NB, and attempts carry no fantasy points: the change would move 'Mkt passing_attempts'
only, never Market Proj Pts. Not switched; proposed to the user.

### 2026-11-01 - Shipped: stat columns re-predicted from the player's own history (DEFAULT_FEATURES = 78); medians re-fit; pass attempts read as a negative binomial
User: "yes ship recal own history if you are sure this is the best it can get ... be sure that if there is any doubt in the
strength, implementation, etc that it is optimal before pushing. do the same with edges and let me know if you think week 1
and 2 2026 was just noisy/surprising data? Id switch passing attempts to the wider poisson as well".

**The form changed before shipping.** The candidate above moved each stat to b + k (stat - b). Six other forms were tested
against it on the same rows (`scripts/eval_stat_recal_forms.py`, bar `.sweeps/stat_recal_forms_bar.md`, set before the run,
with addenda set before each follow-up run). Held out by season on the deep-audit panel, weeks 3-17, rows projected 3+ points
with a baseline and 1+ game this season; score = stat MSE gain vs the board, mean over the 13 stats:

| form | 2021-2025 pooled | seasons beating the pull | 2026 wk 3-7 |
|---|---|---|---|
| F1: the pull, b + k (p - b) | 1.88% | - | 1.37% |
| F2: the pull toward a blended baseline (g s2d + 6 ps) / (g + 6) | 2.52% | 5 of 5 | 3.85% |
| F4: the prop engine's form, const + projection + season to date + last 3 + last season | 2.99% | 5 | 4.27% |
| **F4B: F4 plus the blended baseline** | **3.18%** | **5** | **4.68%** |
| F4B without last 3 (its sign flips by fold) | 3.08% | 5 | 4.66% |
| F4P: F4 fit separately for weeks 3-8 and 9-17 | 3.04% | 5 | 4.62% |

F4B ships for weeks 3-17 (`STAT_RECAL_OWN_HISTORY`, seven coefficients per stat, fit on 2021-2026). By stat, pooled / 2026:

| stat | pull | F4B | F4B seasons better | pull 2026 | F4B 2026 |
|---|---|---|---|---|---|
| QB rushing attempts | 5.9 | 7.7 | 5 of 5 | 3.4 | 12.3 |
| QB rushing yards | 3.4 | 4.9 | 5 | 1.7 | 10.2 |
| RB carries | 1.7 | 3.4 | 5 | 1.3 | 2.3 |
| RB rushing yards | 0.4 | 0.8 | 4 | 0.5 | -0.7 |
| RB targets | 0.9 | 2.4 | 5 | 1.2 | 5.2 |
| RB receptions | 1.1 | 2.2 | 5 | -0.2 | 5.3 |
| RB receiving yards | 0.5 | 2.3 | 5 | 1.3 | 4.3 |
| WR targets | 2.2 | 3.1 | 5 | 1.5 | 2.8 |
| WR receptions | 1.3 | 2.2 | 5 | 2.1 | 2.1 |
| WR receiving yards | 0.7 | 1.3 | 5 | -0.2 | 1.3 |
| TE targets | 2.8 | 4.4 | 5 | 4.5 | 7.2 |
| TE receptions | 2.4 | 3.7 | 5 | 1.8 | 5.9 |
| TE receiving yards | 1.0 | 2.9 | 5 | -1.2 | 2.9 |

(% MSE reduction; positive is better.) RB rushing yards is the weak one: it passes the bar (pooled +0.8%, 4 of 5) but 2026 is
0.7% worse. Coefficients on season to date, last season and the blend trade sign across folds (they overlap); the held-out
gains do not move.

**Two rules found while checking the implementation.**
- **1+ game this season from week 2 on.** A player's first game back (no box score this season yet, about 21 rows per stat in
  weeks 3-17) lost badly under F4B held out (-14% to -116%) and about 0 under the pull. Week 2's first-game rows lost -12% to
  -49%. Those rows are left alone, and F4B was re-fit without them; it still won by the same rule.
- **3+ projected points** (kept from the candidate).
- **Catches never outrun targets.** Each stat has its own fit. On the panel, 44 moved rows ended with receptions above targets:
  - 40 were week-2 backs whose receptions moved and targets did not (RB week-2 targets failed the bar). RB week-2 receptions
    are now left out with them, giving up a 3.7% pooled gain that was 3.1% worse in 2026.
  - For the rest (3 week-1 WRs, 1 week-2 TE), the step keeps the board's own catch rate on the new targets.
  - Weeks 3-17 had none; the highest catch rate after the step is 0.995.

**Edges (`v2_stat_recal_own_history_edges`).** Per window, the pull against F4B, each fit held out by season on that window's
rows. A stat goes in only if its form gains pooled and in 4+ of 5 seasons.
- **Week 1: F4B (pooled 9.8% over its 11 stats vs the pull's 7.4%).** No game yet, so it collapses to const + projection + last
  season (`STAT_RECAL_OWN_HISTORY_EDGES[1]`).
  - The week-1 board runs high on these stats in almost every season (RB targets +4% to +20% in all six seasons, WR targets +7%
    to +23%). The fitted form is roughly unbiased season by season: a persistent correction, not one season's.
  - When every input agrees, week 1 still cuts 5-13% (RB 5-9%, WR 10-11%, TE 10-13%).
  - Gains: WR targets 16.8%, RB carries 26.9%. No QB stat passes.
- **Week 2: the pull toward last season, one k per stat** (pooled 6.7% over its 8 stats; F4B and the pull tie over all 13).
- **Week 18: dropped.** Only RB receptions and WR targets passed, each with a season of -12% to -17%.

**Were 2026 weeks 1-2 just noise?** Partly, not entirely.
- **2026 is still net better:** week 1 +2.5% over the 11 stats, week 2 +1.5% over the 8.
- **WR targets were the worst of the six seasons in both weeks:** week 1 +0.7% against +3.8% to +23.0%, week 2 -6.6% against
  +6.3% to +16.3%.
- **For WR, the history is outside 2026's own range.** On a player bootstrap, the 2021-2025 pooled gain lies outside 2026's 90%
  interval for week-1 targets and receptions and for week-2 targets. That is more than sampling noise inside one season.
- **But single seasons swing this much routinely:** 2023 week-1 RB targets -22.9%, 2024 week-2 TE targets -14.3%, 2021 week-1
  TE targets -10.6%.
- **What is measurably different:** the 2026 boards' early departures from last season tracked the results more closely than
  any replayed season. The correlation of (projection - last season) with (result - last season) was 0.45 in week 2 (2021-2025:
  0.17-0.32) and 0.29 in week 1 (0.02-0.20).
- **Likely reasons, unverified:** 2026 boards carry current inputs the replays lack (2026 PFF imports, the QB1 overrides, the
  injury report), and the model's 2026 tuning saw these weeks.
- **Read:** the early-week fits may pull a little harder than a live 2026 board needs. Both weeks still help on balance, so
  they ship; the week-1/2 ledger is the check.

**Medians of moved stats re-fit** (`scripts/eval_stat_recal_medians.py`, bar `.sweeps/stat_recal_median_bar.md`, set before the
run). Today's curves carry the board's overshoot: the ratio falls as the mean rises. On recal'd means they put the median too
high: share of results above the median TE 0.42, WR 0.46-0.47, QB carries 0.54.

The same fit on recal'd means (`MEDIAN_CURVES_RECAL`, used where a row has `_pre_recal_<stat>`), leave-one-season-out
2021-2025:
- share above the median 0.496-0.508 on all 13 stats (mean |share - 0.5| 0.040 -> 0.002);
- by third of the mean, 0.467-0.538 (today's curves 0.355-0.615);
- absolute error lower on all 13;
- 2026 (mean |share - 0.5| 0.029 -> 0.018) and weeks 1-2 (0.056 -> 0.018) closer to one half.
- Weeks 3-17 and weeks 1-2 are jittered by separate seeded generators, so the shipped constants reproduce from the script.

A quadratic in log mean passed the numeric rule narrowly (worst third 0.026; MAE up to +0.2%) but turns the wrong way outside
the fit range:
- WR receiving yards' ratio rises again below 15 yards.
- An RB at 8.9 targets would get a 7.1 median.

The curve is applied to moved rows below the fit's projection floor, so the straight form ships (an override of the rule,
recorded in the bar file). `scripts/eval_market_record.py` and `scripts/eval_posted_line_record.py` use the same curve choice
for ledger boards that carry `_pre_recal_`.

**Pass attempts read as a negative binomial** (`data/market_devig.py`, `_COUNT_NB_SIZE`, r = 25; backlog M14). This moves 'Mkt
passing_attempts' only, never Market Proj Pts.
- Dak Prescott's 33.5 with both books leaning under (p_over 0.481) now implies 33.69 (Poisson 33.39).
- An even 33.5 implies 34.12 (Poisson 33.67).
- Carries and receptions stay Poisson.

**Checks.**
- **Builder vs formula.** `apply_stat_recal_own_history` reproduces the F4B / week-1 / pull formula on panel boards with the
  panel's history (2023 and 2026, weeks 1-17): 16,772 moved values; the only difference is the one row the catch guard
  changed. Unmoved rows are unchanged, with `_pre_recal_` blank.
- **The build's own history.** In a 2025 week 10 replay build, all 780 moved rows equal the formula applied to the plain
  board's stats with the panel's history columns. So the live history is the one the constants were fit on.
- **Builds with and without the two flags:**

  | build | points max diff | moved rushing / receiving rows | popup mismatches |
  |---|---|---|---|
  | 2026 week 8 live | 0.0 | 82 / 185 | 0 |
  | 2025 week 10 replay | 0.0 | 90 / 200 | 0 |
  | 2025 week 1 replay | 0.0 | 50 / 179 | 0 |
  | 2025 week 2 replay (no RB receptions) | 0.0 | 57 / 131 | 0 |

  - No moved row catches more than it is targeted.
  - The smallest moved row on the live board projects 3.04 points.
  - Largest live moves: Lamar Jackson rushing yards 43.4 -> 32.6, Josh Allen 49.2 -> 39.0, Rhamondre Stevenson receiving yards
    52.3 -> 37.8, Kenyon Sadiq targets 2.0 -> 3.3.
- **Feature sets.** Both flags are in DEFAULT_FEATURES (78) and POST_CALIBRATION_FEATURES. CALIBRATION_INPUT_FEATURES is
  unchanged (68), so no calibration line needs a re-fit. The harness scores points, which do not move.
- **Tests.** `tests/test_weekly_projections.py`'s RB carry-budget test holds the recal flags off in both arms: it checks that
  the budget scales carries exactly, and the budget flag is not shipped. Suite passes.

### 2026-11-01 - QB stat columns read the game script (CANDIDATE `v2_stat_recal_game_script`, off; backlog M15)
User: "generally we are above the market for QB props on teams that are larger favoriates...generally because less close
games where they are forced to scramble or pass as they are running more with running backs to chew clock...lets work on
this". (Week 18 is out of scope by the user's call: teams resting starters is handled by judgement, not a rule.)

**What was wrong** (deep-audit panel, projected starters, weeks 3-17, 2021-2025):
- QBs favored by more than 7.5 implied points ran +5.9 rushing yards, +0.7 carries and +11.7 passing yards high on the board.
  2026 is worse on rushing: +14.2 yards.
- Holding the other fixed, the QB rushing miss follows the implied team total (-0.5 to -0.8 yards per point, 2023-2026). The
  passing-yards and attempts miss follows the margin (negative in 5 of 6 and 6 of 6 seasons).
- The board's passing yards also spread the QBs too wide: its top fifth by projection ran +19.7 high, its bottom fifth -12.8.
- QB points show no steady bias by spread, so this is a stat-column (prop) problem, not a points one.

**Test** (`scripts/eval_stat_recal_game_script.py`, bar `.sweeps/stat_recal_game_script_bar.md`, set before the run). Inputs
from `game_environment`:
- m = own implied points - the opponent's;
- t = own implied points - the week's league mean.

Forms, each fit held out by season on the same rows (2,137 starter rows with a line):
- F4B: the shipped recal form.
- G1: F4B + m + t.
- G2: G1 + max(m - 7, 0).
- H: F4B + max(m - 7, 0) only. This was an addendum for QB rushing, set before its run. The MSE rule barely sees a bias
  confined to the 10% of rows that are big favorites, so the addendum judges the big-favorite bucket directly and allows no
  loss on all rows.

Stat MSE gain vs the board, pooled 2021-2025 (2026 weeks 3-7):

| QB stat | chosen | gain | seasons better | 2026 | 7.5+ favorites' bias: board -> chosen (2026) |
|---|---|---|---|---|---|
| passing yards | G1 | 3.5% (F4B 2.1%) | 5 of 5; beats F4B 5 of 5 | 6.7% | +11.7 -> +3.5 (+11.0 -> +0.3) |
| passing TDs | G1 | 3.0% (F4B 1.5%) | 4 of 5; beats F4B 4 of 5 | 1.7% | |
| interceptions | F4B | 5.2% | 5 of 5 | 0.0% | |
| carries | H | 7.9% (shipped 7.7%) | 5 of 5 | 12.9% (12.3%) | +0.69 -> +0.04 (+1.94 -> +1.50) |
| rushing yards | H | 5.0% (shipped 4.9%) | 5 of 5 | 10.5% (10.2%) | +5.9 -> +1.6 (+14.2 -> +10.3) |
| passing attempts | none | G1 1.9% | 3 of 5 | | |
| completions | none | G1 1.6% | 3 of 5 | | |

- For passing yards, no spread bucket's |bias| grew by more than 0.94 (favored 3-7.5: +2.45 -> -3.39). The board's top fifth
  by projection goes from +19.7 to -1.3.
- For QB rushing, the H form's big-favorite bias was closer to zero than the shipped form's in 4 of 5 seasons (carries) and 5 of
  5 (yards). Its bucket MSE was lower and its all-rows gain higher.
- G1 and G2 did not beat the shipped form for QB rushing in 4 of 5 seasons.
- 2026's big favorites stay high (12 rows, +10.3 yards): those QBs ran far less than any form expected.
- RB/WR/TE stats were scored as a secondary check. Only WR receiving yards' G1 passed (+0.01% pooled), which is negligible, so
  it is left alone.

**In the flag** (`STAT_RECAL_GAME_SCRIPT`, fit on 2021-2026; requires `v2_stat_recal_own_history`; weeks 3-17 only).
- The linear table's QB entries take ten terms: the seven shipped ones, then m, t and max(m - 7, 0).
- In-sample mean change on the panel:

  | QB stat | underdog 3+ | pick'em | favored 3-7.5 | favored 7.5+ |
  |---|---|---|---|---|
  | passing yards | -1.2 | -4.5 | -5.1 | -7.5 |
  | passing TDs | -0.03 | -0.04 | -0.09 | -0.16 |
  | carries | -0.22 | -0.27 | -0.27 | -0.69 |
  | rushing yards | +0.2 | -0.9 | -1.6 | -4.5 |

- Rows without a line read m = t = 0.
- Attempts and completions do not move, so completions never pass attempts. A big favorite's yards per attempt comes down
  instead.
- Points are untouched.
- `_pre_recal_<stat>` is kept on the moved rows, so the prop engine still reads the board's stat.
- The existing median curves keep the share of results above the median at 0.46-0.54 by third of the mean for passing yards,
  the band the shipped re-fit accepted, so there is no re-fit.

**2026 posted lines** (reported, not gating; last line before kickoff):
- **Big-favorite rushing yards:** the board sat 4.2 yards above the market and H sits 0.8 above. The actual came in 5.3 below
  the market. The board's side won 1 of 10, H's 3 of 10.
- **Passing yards, everyone else (124 rows):** the side record falls from 0.476 to 0.427. G1 sits 0.1 above the market (the
  board 3.1 above), but 2026 QBs out-threw the market by 7.4, so any lower projection loses sides this season.
- **Big-favorite passing yards (12 rows):** 0.583 -> 0.667.

**Checks.**
- Builder vs formula on the panel boards: 10,685 QB values, 0 mismatches. Exactly the evaluator's 2,137 rows move per stat.
- Builds with and without the flag, 2025 week 10 replay and 2026 week 9 live:
  - points max diff 0.0;
  - only the five QB stats move (28 / 30 starters);
  - the m / t the builder passes equal the schedule's, computed independently;
  - formula mismatches 0 of 140 / 150; popup mismatches 0.
- **A big favorite in a high-total game can go UP in passing yards.** The margin pulls down (-1.65 yards a point) and the team
  total pushes up (+5.76 a point, against a 0.46 weight on the board's own number). Josh Allen, 2025 week 10 (favored by 8.5,
  team total 6.9 above average), goes 234 -> 254. Big favorites in ordinary totals come down (Sam Darnold, 2026 week 9:
  254 -> 247).
- **The form leans more on the game lines.** These are the spread and total the model already reads, not player prop lines.
  So its passing yards sit closer to the prop market: 0.1 yards above it on 2026 non-favorites, against the board's 3.1.

**Call: the user's.** The flag was built off; shipping it adds it to DEFAULT_FEATURES (78 -> 79).

### 2026-11-01 - Shipped: `v2_stat_recal_game_script` (DEFAULT_FEATURES = 79)
User, after the entry above: "sounds like it is good to push? Go ahead".
- **In DEFAULT_FEATURES and POST_CALIBRATION_FEATURES.** CALIBRATION_INPUT_FEATURES is unchanged (68): the step acts on the
  finished board and never changes points, so no line re-fit and no harness run (the harness scores points).
- **Caveats the user saw before the call:**
  - a big favorite in a high-total game can go up in passing yards;
  - the passing-yards column sits closer to the prop market;
  - 2026's big-favorite QBs still ran 10+ rushing yards under every form.
- **Undo:** remove the flag.
- **What to watch** on the Track Record page, weeks 9-17:
  - QB passing yards and rushing yards against posted lines, big favorites split out;
  - whether INTs (now pulled hard toward about 0.65 a game) keep their held-out gain live.

### 2026-11-01 - High-call audit, information-focused: no model lead (no flag)
User: "start with 1 and 2" (backlog next steps: the high-call audit and L5). Bar `.sweeps/high_call_audit_bar.md`, set before
the run, with an addendum set before its run; `scripts/audit_high_calls.py`.

**The rows.** 2026 live ledger, each player's last pre-kickoff board, weeks 3-7, START pool paired with the market:
- 105 high calls (model 2+ above the market); the model was closer to the result on 33%.
- Model 13.94, market 10.90, actual 10.92: on these rows the market is about fully right.
- Today's code, replayed on the same rows, still says 13.16.
- FantasyPros sided with the market on 69 of 103.

**Tags known before kickoff, and the rule.** A tag is a model lead only if three things hold:
- (a) 2026 high calls with the tag: 15+ rows, model closer on 25% or less;
- (b) on 2021-2025 (no market), the board over-projects that kind of row by 0.5+ points, pooled and in 4+ of 5 seasons;
- (c) the 2026 replay agrees.

| tag | high calls | model closer | share of the miss | history (actual - board), seasons at -0.5 or worse | verdict |
|---|---|---|---|---|---|
| returning player (missed 1 of the team's last 2) | 17 | 24% | 22% | -0.93, 2 of 5 (2026 replay +0.68) | information |
| vacancy beneficiary | 17 | 35% | 10% | -0.29, 2 of 5 | - |
| model 3+ over his season to date | 18 | 44% | 6% | -0.50, 2 of 5 | - |
| snaps down 10+ last game | 15 | 53% | 2% | -0.92, 4 of 5 | - (history only) |
| snaps up 10+ | 13 | 46% | 2% | +0.50 | - |
| TD-heavy projection | 11 | 36% | 12% | -0.52, 2 of 5 | - |
| Questionable / teammate back / rookie | 2 / 4 / 5 | | | | - |
| top fifth of the board (addendum) | 35 | 43% | 30% | weeks 3-7 -0.07, 2 of 5 | - |

**What it means.**
- No pre-kickoff fact the model has, and no level of the board, predicts these misses.
- On history the board shows no matching bias, so a rule fit to them would fit 2026's news, not a structural error.
- The high calls are information the market has and the model does not: practice and snap plans for returning players, game
  plans, role news.
- Low calls break even (progress summary 2026-10-27). Most news the model misses lowers a player's outlook.

**Process items, not flags.**
- Returning players are the worst group (24%). Check their news, and use the user's overrides.
- Re-pull injuries after inactives.
- Display-only option for the user: mark a row where the model is 2+ above the market as "market likely knows something",
  since history says it is right about two times in three. This is a diagnostic label, not a blend; the projection is
  unchanged.

**Seen on the way.** On 2021-2025 the board over-projects players whose snaps fell 10+ points last game (-0.92, 4 of 5
seasons). The 2026 replay goes the other way (+0.93). `v2_share_recency` (the last game counted double) already missed its
bar on 2026-10-26.


### 2026-11-01 - RB game script by spread: both arms pass the harness gate (CANDIDATE `v2_rb_game_script_rush`, off; backlog L5)
User: "start with 1 and 2" (the second item, L5). Earlier the user said big favorites are "running more with running backs to
chew clock". Bar `.sweeps/rb_game_script_bar.md`, set before stage 1, with an addendum set before the harness.

**Where the favored back's edge comes from** (deep-audit panel = today's points, START-RB, 2021-2025 weeks 3-17):
- Points: underdog 3+ -0.41, pick'em +0.03, favored 3-7.5 +0.69 (5 of 5 seasons), favored 7.5+ +0.62 (4 of 5).
- Favored 3+ minus the rest, by season: +1.07 / +1.28 / +0.99 / +0.75 / +0.34; 2026 +0.06.
- The channel is what the back does with his carries, not more carries (the team carry budget already reads the spread):
  rushing TDs higher in 5 of 5 seasons, rushing yards in 4 of 5 (yards per carry; carries 3 of 5), receiving yards lower in
  4 of 5.

**The candidates.** Each stat is multiplied by 1 + b * clip(m, -14, 14) / 7, where m = own implied points - the opponent's.
They apply right after the RB environment multipliers; weeks 1-2 cold start excluded. b per 7 points of margin, fit on
2021-2026:
- `v2_rb_game_script`: rushing TDs +0.0275, rushing yards +0.0215, receiving yards -0.0077.
- `v2_rb_game_script_rush`: rushing TDs and rushing yards only. Receiving yards' b flipped sign across the held-out folds.

Held-out START-RB points MSE vs the board: all three -0.076 (4 of 5; 2026 -0.010), rushing only -0.088 (5 of 5; 2026 -0.007).

**Harness v2** (played-only, 2022-2025 weeks 3-17, one run, both arms; RMSE change):

| scope | all3 | rush | gate |
|---|---|---|---|
| START-RB | -0.0052 (+0.0006 / -0.0025 / -0.0075 / -0.0112) | -0.0052 (+0.0006 / -0.0023 / -0.0077 / -0.0113) | < 0, 3 of 4: both pass |
| START-ALL | -0.0015 | -0.0014 | <= 0: both pass |
| START-WR / TE / QB | -0.0002 / +0.0004 / 0 | +0.0001 / +0.0003 / 0 | <= +0.002: both pass |
| EVERY-RB | -0.0028 | -0.0029 | <= +0.002: both pass |

- The START-RB 90% interval touches zero (-0.010 to +0.001). The size matches stage 2: -0.088 MSE is about -0.006 RMSE at
  this error level.
- **Addendum rule:** 'rush' is preferred if its START-RB change is at or below all3's. It is, by a hair (-0.005211 vs
  -0.005210), and it has one fewer moving part. The candidate is `v2_rb_game_script_rush`.
- **Changed rows** (`eval_changed_rows`, played, rush): backs moved up -0.012 RMSE (interval -0.021 to -0.002, 1,300 rows);
  backs moved down -0.001 (not significant, 1,149 rows). The gain is in raising favored backs.
- **Size on a board:** 2025 week 10 replay, favored backs +0.09 points on average, underdogs' -0.07. Only RB rows change in
  the build.
- **Stat columns:** the shipped own-history recal re-predicts RB rushing yards after points, so the displayed rushing-yards
  column carries only part of the change. Points carry all of it.

**Seen on the way: an order bug in the receiver vacancy split** (not this flag's doing).
- About 120 WR/TE rows in 48 team-weeks moved in both arms, by up to 1.25 points (Tyler Johnson, NYJ 2025 week 8). Team
  targets were conserved; the split between receivers changed.
- 45 of the 48 team-weeks have 2+ WR/TE out.
- When two receivers are out, `redistribute_rb_vacancy_with_allocator` hands out their vacated targets one source at a time,
  each pass seeing the last one's result. The order follows the board's row order after an unstable sort by points, and every
  out player sits at 0.00 points. Any change elsewhere on the board can reorder them, so the split is arbitrary.
- It is pre-existing, and the net effect here is neutral (START-WR +0.0001, START-TE +0.0003). It also adds noise to every
  harness comparison and to live boards with two receivers out. Flagged as its own task; it needs a deterministic source order
  behind a named flag.

**Call: the user's.** Both flags are off; shipping adds `v2_rb_game_script_rush` to DEFAULT_FEATURES (79 -> 80).

### 2026-11-01 - Shipped: `v2_rb_game_script_rush` (DEFAULT_FEATURES = 80); the receiving term stays off
User: "yes ship the running back favorites thing...if the receiving part helps with receiving stats specifically it can be
included but if not the rushing only is worth the ship by itself".

**The receiving-yards term, judged on receiving yards** (bar addendum 2, set before measuring):
- Held out, with b fit on the other seasons and the board's column before the recal: START-RB receiving-yards MSE was worse
  in all 5 seasons (+1.07 / +1.34 / +0.02 / +0.05 / +0.13). Only 2026 was better (-0.13). b flips sign across the folds.
- Harness boards, the final column after the shipped recal, all3 minus rush: START-RB +0.087 MSE pooled (worse in 3 of 4
  seasons), every RB +0.041.
- It fails both reads, so `v2_rb_game_script` stays off.

**Shipped:** `v2_rb_game_script_rush`, in DEFAULT_FEATURES.
- It moves points before calibration, so it is not a POST_CALIBRATION step. CALIBRATION_INPUT_FEATURES is unchanged (68),
  like the other points ships since the line fit.
- **Undo:** remove the flag.
- **What to watch:** favored backs' points and rushing yards in the weekly ledger, weeks 9-17. The harness gain is small and its
  interval touches zero.
- The user's running apps need a rerun to pick up the new code.

### 2026-11-01 - QB passing-yards median re-fit for the game-script numbers (median curve only; no flag)
User: "Next go with the qb passing yards median polish". Bar `.sweeps/qb_median_polish_bar.md`, set before the run;
`scripts/eval_stat_recal_medians.py --game-script`.

**Why.** Since `v2_stat_recal_game_script` shipped, QB passing yards on weeks 3-17 are re-predicted, so the median uses the
re-fit curve table (`MEDIAN_CURVES_RECAL`). That table had no QB passing-yards pair, so the median fell back to the old
curve. The old curve was fit on the board's old means, which ran high on high calls, so it fell too steeply: the median sat
too low for low projections and too high for high ones.

**Test.** Deep-audit panel, starters with a full role, weeks 3-17, the shipped table with each game's margin and implied
total. Each season held out, 2026 scored on a 2021-2025 fit. Share of results above the median (0.500 is right):

| QB stat | today, low / mid / high third | re-fit, low / mid / high | pooled | MAE | 2026 | verdict |
|---|---|---|---|---|---|---|
| passing yards | 0.450 / 0.518 / 0.539 | 0.484 / 0.523 / 0.492 | 0.502 -> 0.500 | -0.31% | 0.543 -> 0.536 | re-fit |
| carries | 0.503 / 0.510 / 0.495 | 0.505 / 0.515 / 0.499 | 0.503 | +0.14% | 0.471 | keep (already tight) |
| rushing yards | 0.490 / 0.515 / 0.486 | 0.486 / 0.504 / 0.495 | 0.497 | +0.19% | 0.475 | keep (already tight) |

**Shipped.** `('QB', 'passing_yards'): (1.3380, -0.0621)` in `MEDIAN_CURVES_RECAL`, fit on 2021-2026.
- The curve is close to flat: the median is about 1.02 times the mean at 166 projected yards and 0.98 times at 304.
- The old curve gave 1.10 and 0.92 at those points.
- Only the median columns change, and only for passing yards the game-script table moved.
- Means, points and the prop engine (which reads the means) are untouched.

### 2026-11-01 - Prop engine refit on the shipped stat columns (tooling; no model flag)
User: "...and then prop engine refit afterwards". Bar `.sweeps/prop_engine_refit_bar.md`, set before the run;
`scripts/eval_prop_engine_refit.py`.

**Why.** The prop engines (`data/prop_engines.json`, 2026-10-28) were fit on the board's stat columns before the own-history
and game-script steps re-predicted them. The engine read `_pre_recal_<stat>` and ran its own recalibration, a simpler version
of what the board now does. The engine never saw the game's margin and team total that the QB game script adds.

**Test.** Deep-audit panel, with today's columns rebuilt on it (the RB spread multiplier, then the shipped stat steps). Each
version is fit on the seasons before and scored on the next, 2023-2026. 2026's posted lines use the last priced line before
kickoff.
- E0: today's engine, the old column plus its own recalibration.
- E1: the new column plus a recalibration on top.
- E2: the new column as is.

| stat | E2 CRPS vs E0 (seasons better) | 2026 posted Brier change | side record at a 5%+ gap, E0 -> E2 | installed |
|---|---|---|---|---|
| passing yards | -1.23% (4 of 4) | -0.0007 | 0.381 (63) -> 0.415 (82) | E2 |
| rushing yards | -0.31% (4 of 4) | -0.0039 | 0.508 -> 0.506 | E2 |
| targets | -0.43% (4 of 4) | no posted lines | | E2 |
| receptions | -0.40% (4 of 4) | -0.0019 | 0.542 -> 0.539 | E2 |
| receiving yards | -0.45% (4 of 4) | -0.0010 | 0.516 -> 0.523 | E2 |
| passing TDs | -0.91% (2 of 4) | +0.006 | | E0 |
| interceptions | -0.09% (1 of 4) | +0.003 | | E0 |
| carries | +0.05% (2 of 4) | -0.004 | | E0 |

E1 beat E0 less often than E2 everywhere: two recalibrations in a row over-correct.

**Installed.**
- The five E2 engines are marked `"mean": "board"`: `prop_probabilities` reads the board's stat as is for those.
- The other engines still read the pre-recal value. Attempts and completions are not moved by the stat steps, so they were not
  re-scored.
- The old file is kept at `.sweeps/prop_refit/prop_engines_before_refit.json`.

**What it does not fix.**
- The books' close is still the better probability.
- Passing-yards leans still lose in 2026 (41.5%): 2026 QBs out-threw the market by 7 yards, so any lower projection loses
  sides this season.
- Live ledger boards from before 2026-11-01 carry the old columns, so `scripts/prop_scorecard.py`'s record for weeks 3-8 reads
  the new engines on old numbers. Judge the refit on week 9 onward.

### 2026-11-01 - Does QB rushing have a defense multiplier? Yes; checked, no change
The user noticed that QB rushing does not appear to have a defense multiplier anywhere in the model. This is a diagnostic
(no pre-set bar, no flag).

**In the calculation.** QB carries, rushing yards and rushing TDs each get a defense matchup multiplier.
- It comes from the QB rushing each defense allowed, measured against the norms of the QBs it faced. It is blended with last
  season by games / (games + 12) and clipped, the same estimator as other positions (`build_team_game_quality_adjusted_matchup`
  on QB rows; the role blend path).
- QB passing uses the overall team-game rating instead.
- 2026 week 9, the 30 projected starters: carries 0.92-1.15, rushing yards 0.85-1.16 (Purdy 0.85, Mayfield 1.13), rushing TDs
  0.91-1.11.
- The app's breakdown table shows it as "Defense multiplier".

**Why it looks absent.**
- `v2_stat_recal_own_history` and the QB game-script table rebuild QB carries and rushing yards from the board's number plus
  the QB's own history.
- They keep 0.35 (carries) and 0.40 (rushing yards) of the board's number, so the defense effect on the displayed column is cut
  to about 40%. A 1.16 multiplier ends near +6%, a 0.85 near -6%.
- Rushing TDs are not rebuilt; the TD matchup runs at half strength (`v2_td_matchup_half`).

**Is it the right size?** 2021-2025 projected starters, multipliers from the 2026-10-21 trace capture
(`.sweeps/matchup_capture.parquet`):
- **At full strength it adds nothing for QB rushing.** Rushing-yards MSE was the same as with no multiplier.
- **The best strength on the board's projection, y = base x multiplier^beta:**
  - rushing yards 0.50 (0.5 to 0.7 in 4 of 5 seasons);
  - carries 0.55 (noisy, -0.2 to 1.45);
  - rushing TDs 0.15 (-0.75 to 1.2).
  - For comparison, QB passing yards is 0.90.
- **Does the rebuild throw away real matchup information?** The test added the matchup-driven part of the projection as its
  own term in the shipped QB rushing form.
  - In-sample it is worth more than other departures: about 0.54-0.62 of its effect, against 0.29-0.35 for other departures.
  - Held out by season it does not help: carries +0.10% MSE, rushing yards +0.15%, better in 3 of 5 seasons each.
- **Verdict:** the QB rushing matchup is a weak, noisy signal, and the rebuild already sizes it about right. Nothing changes.

### 2026-11-01 - Backtest leaks D6 / N4: `v2_point_in_time_roster` (candidate, harness passed; awaiting the user's call)
Bar: `.sweeps/point_in_time_roster_bar.md`, set before the build. This is a leak fix judged on correctness: it would ship even if
the backtest looked worse.

**The leak.** A backtest read the season's roster merge, which gives every row a player's end-of-season team and status.
- A traded player sat on his later club all year:
  - McCaffrey 2022 weeks 3-6 on SF;
  - Cooper 2024 weeks 3-6 on BUF;
  - Daniel Jones 2024 on MIN, so NYG had no QB.
- In 2022-2025 weeks 3-17, 553 projected player-weeks were on the wrong team, about 2,371 points, moving both teams' target and
  carry budgets.
- The returning-player placeholder read the whole season, so a player first seen in week 9 (Hockenson 2024, on PUP) had a row
  from week 3.

**The flag (historical targets only; a live board is unchanged):** the week-W nflverse weekly roster sets each rostered player's
team and status as of week W (a gameday inactive reads as active).
- Rows before W keep the team of that game. Later and undated rows take the week-W team.
- The board's Team is the week-W team.
- A placeholder needs the player on the week-W roster with an eligible status.
- The QB1 room and the returning-starter roster use the week-W team.

**Harness run 1** found a bug in the fix. The QB1 room took each QB's team from his last game:
- Brett Rypien's week-9 start for LA won LA's job while his board row was on SEA, so Stafford projected 0 in 2023 week 11;
- NYG 2024 week 15 lost two-thirds of DeVito's volume.
- Both team-weeks were traced and fixed, and the two boards now match the flag-off ones.

**Harness run 2** (2022-2025 weeks 3-17):
- START-ALL 7.470 -> 7.446 (-0.024, CI [-0.041, -0.007], better in 39 of 60 weeks). QB -0.056, RB -0.007, WR -0.022, TE -0.026;
  no position worse.
- By season: 2022 -0.038, 2023 -0.017, 2024 -0.045, 2025 +0.007.
- Every team-week that moved by more than 15 projected points (12, all raised) is a player put back on his real team. The
  largest falls (DET 2023 week 5, KC 2022 weeks 3-4) are players taken off a team they had not yet joined.

**If shipped:** every harness base arm changes from then on. Base arms before and after the ship are not comparable, and older
deltas keep their meaning only against their own base.

### 2026-11-01 - Shipped `v2_point_in_time_roster` (DEFAULT_FEATURES = 81)
User: "yeah go ahead and ship". Evidence is in the entry above (harness run 2: START-ALL -0.024 CI [-0.041, -0.007], no
position worse, every large team-week move traced).
- **Live boards:** no change. The flag acts only on a historical target.
- **Harness base arms change from this commit.** A delta measured before 2026-11-01 compares only with its own base. To
  reproduce an older base, remove the flag from the feature set.
- **Undo:** remove the flag from DEFAULT_FEATURES.

### 2026-11-02 - Receiver vacancy row-order bug: `v2_vacancy_source_order` (candidate, off; harness re-queued)
User: "Do the receiver vacancy bug". Bar: `.sweeps/vacancy_source_order_bar.md`, set before the run.

**The bug.** The vacancy pass hands out each out player's volume one source at a time, and each pass reads volumes the earlier
ones already grew (the pecking order and the `VACANCY_MAX_GROWTH` cap both read current volume). The source order was the
board's row order. The board is sorted by points, and every out player has 0.00, so the order among them was arbitrary
(quicksort).
- An unrelated change could therefore re-split a team's vacated targets when 2+ receivers were out. The RB game-script harness
  moved ~120 WR/TE rows in 48 team-weeks with no WR/TE change (45 with 2+ WR/TE out; Tyler Johnson NYJ 2025 week 8
  11.29 -> 10.04).
- Repro: the same board in two row orders gave Deep 8.22 / 8.47 targets and Tight 5.73 / 5.59.

**The flag** (`redistribute_rb_vacancy_with_allocator(..., deterministic_order=True)`): sources by team, then pre-injury
carries + targets descending, then name; pecking-rank ties broken by name. Tests (`tests/test_vacancy_source_order.py`): any
row order gives the same split, and targets are conserved.

**Harness run 1 (2026-11-02) lost the arm.** `--variant` is not repeatable in `scripts/backtest_component.py`, so the second
`--variant` replaced the first and only the `pfs` arm ran (entry below). Re-queued with the semicolon form, same bar.

### 2026-11-02 - Points from the stat line: `v2_points_from_stat_line` passes the harness outright (candidate, off; user's call)
From the mechanism audit (`docs/mechanism_audit_2026-11-02.md` section 1). Bar: `.sweeps/points_from_stat_line_bar.md` (the
2026-10-23 simplification rule), set before the run.

**The idea.** Two systems now pull a projection toward the player's own level:
- on the points total: the points line (+ low end, start-row refit, WR/TE recency, zero-row rule), the season anchor (+ s
  refit) and expected-points luck (+ QB / TE refits);
- on the stat columns: the stat recal (`v2_stat_recal_own_history`, `_edges`, `_game_script`).

Neither feeds the other. The flag sets the weeks 3-17 total to the displayed (recal'd) stat line scored, times the WR
Questionable cut where it ran. The displayed points then match the displayed stats.

**Before the run** (deep-audit panel, played rows, weeks 3-17, recal refit leaving each season out): START 7.511 vs the
chain's 7.518; 2026 weeks 3-7 (out of sample for both) 7.341 vs 7.349.

**Harness v2, 2022-2025 weeks 3-17** (arm `pfs`; the chain's lines were fit in-sample here, which favours the base):

| scope | base | pfs | delta (CI) |
|---|---|---|---|
| START-ALL | 7.434 | 7.415 | -0.019 (-0.036, -0.001), 34 of 60 weeks better |
| START-QB | 7.429 | 7.357 | -0.072 (-0.140, -0.003) |
| START-RB / WR / TE | | | -0.010 / -0.007 / -0.020, CIs span 0 |
| EVERY-START-ALL | 7.581 | 7.554 | -0.027 (-0.043, -0.009) |
| EVERY-ALL | 5.282 | 5.261 | -0.021 (-0.031, -0.010) |
| pairwise (START-ALL) | 0.657 | 0.659 | +0.003 (+0.001, +0.004) |

- No position worse at any scope except EVERY-RB +0.001. The harness rule says SHIP-ELIGIBLE: the CI is below 0 and bias grows
  by 0.17, under the 0.3 cap.
- **Bias.** START-ALL +0.001 -> -0.173, almost all WR (+0.080 -> -0.367). Traced on the boards (played START WRs, actual -
  projected): the stat line runs 0.21 points low, from WR rushing yards and TDs (+0.17), receiving yards (+0.08) and receptions
  (+0.04), against receiving TDs (-0.09). The WR Questionable cut adds 0.15; it still holds on the stat line (actual / line
  0.85 on the 219 cut rows vs the 0.83 factor). The shortfall swings by season (2022 +0.01, 2023 +0.48, 2024 +0.98, 2025
  -0.05), so it is not a fix target.
- 21,935 player-weeks moved by more than 0.05 (948 players). QB rows the chain had high and the stat line lowers are the
  biggest gain (lowered QBs, every-game scope: -0.247).

**What it would retire.** In weeks 3-17 the chain's results are overwritten. The season anchor and luck (with their three
refits) run only from week 3. What they still touch with pfs on is the stat recal's gate (`Model Proj Pts >= 3` is read after
them). A `lean` arm (pfs minus those five flags) is queued with the vso re-run. The points line and the opening-week
calibration still set weeks 1-2 and stay.

**Checked alongside, no flag:** RB/WR/TE touchdowns are not in the recal and are spread too wide (START slope of actual on
projected: WR receiving TDs 0.58, RB rushing TDs 0.69, TE 0.41). A held-out TD recal (the shipped design, leaving each season
out) trims TD MSE 0.3-0.9% (3-5 of 5 seasons) but leaves START points flat (7.511 -> 7.513). Shrinking TDs lowers the top
players, so the START pool's level falls. Not worth a flag.

### 2026-11-02 - Stage sizing and error map of today's model (diagnostic); `v2_te_capacity_relief` (candidate, off)
Mechanism audit sections 5-6 (`docs/mechanism_audit_2026-11-02.md`). A capture of today's 81-flag model, 2021-2025 weeks 3-17
plus 2026 weeks 3-7 (`.sweeps/stage_capture*.parquet`), scored by `scripts/audit_stage_attribution.py`. Per stage, beta is the
share of its contribution that came true on played games, with held-out removal and rescale costs.

- **Sized right:** the matchup multiplier (not TDs), the carry budget, vacancy, the stat recal, top-end yardage, QB
  environment and weather, and the WR Questionable cut.
- **Already settled, not re-opened:** pace (negligible on stats, but the 2026-10-24 harness kept it) and the pass/receiving TD
  matchup (half strength since 2026-10-24).
- **Participation** scores low on played games because it is an every-game device.
- **The pass-capacity pass over-cuts tight ends:** beta 0.58-0.63 (WR 0.83-0.94), while the team total is right after it
  (35.6 claimed -> 32.0 vs 31.6 actual targets per team-week).
  - Simulated through the stat recal, a TE elasticity of 0.4-0.6 takes START-TE 6.797 -> 6.781 (4 of 5 seasons) and its bias
    +0.40 -> ~+0.1.
  - Candidate `v2_te_capacity_relief` (weeks 3+, TE_CAPACITY_ELASTICITY 0.5, nothing reassigned). Bar
    `.sweeps/te_capacity_relief_bar.md`; harness queued with arms `te` and `te_pfs`.
- **2026 out of sample:** the cut runs strong for every position (WR 0.53-0.76, RB 0.40-0.52). That is the low team pass
  volume of backlog W1, and the live WR receptions / yards gap to the market. Input for the W1 decision.

**Error map** (START, pfs points):
- rookie RBs +1.00 (5 of 5 seasons), concentrated early: weeks 3-5 +2.11 falling to +0.09 by weeks 14-17, through rushing;
- rookie WRs +0.95, late in the season;
- WR1 +0.71 against WR3 -0.17 (5 of 5);
- TEs +0.40.
- The QB miss with teammates out fades in 2024-2025 and is not a lead.

### 2026-11-02 - `v2_vacancy_source_order` re-run: passes its bar (candidate, off; user's call)
Bar `.sweeps/vacancy_source_order_bar.md` (set 2026-11-01, unchanged after run 1 lost the arm). Harness v2, 2022-2025 weeks
3-17, arm `vso` (semicolon form, run 2026-11-02 02:48-04:14).

| scope | base | vso | delta (CI) |
|---|---|---|---|
| START-ALL | 7.462 | 7.461 | -0.001 (-0.002, +0.000) |
| START-QB / RB / WR / TE | | | +0.000 / -0.000 / -0.001 / -0.001 |
| EVERY-ALL | 5.282 | 5.281 | -0.001 (-0.001, +0.000) |
| bias (START-ALL) | +0.027 | +0.027 | |

- Passes: no START position worse (bar: none worse than +0.01), START-ALL within +-0.005. As expected for a correctness fix,
  there is no accuracy gain to speak of. The harness wording ("INCONCLUSIVE ... keep it shipped as-is") is its generic ablate
  text.
- **Rows moved:** 584 player-weeks by more than 0.05 (313 players) in 249 team-weeks. On those rows RMSE 5.878 -> 5.857
  (-0.022, CI -0.044 to -0.000). RB 78, WR 360, TE 146.
- **Every moved team-week has 2+ vacancy sources.** 241 of 249 have 2+ receivers or 2+ backs out on the saved board. The
  other 8 were traced:
  - LAC 2023 week 4 and NYJ 2025 week 7: one back and one receiver out. The back's targets go to the same receivers.
  - Five team-weeks have extra out receivers on the reserve list. They are vacancy sources but never reach the saved board:
    - LA 2024 week 4: Nacua and Higbee, with Kupp;
    - NYJ 2024 week 13: Malik Taylor, with Lazard;
    - KC 2023 week 8: Richie James, Remigio and John Ross, with Justyn Ross;
    - TEN 2024 week 15: Colton Dowell, with Burks;
    - ATL 2025 week 7: Emory Jones, with McCloud.
  - WAS 2024 week 8 (Crowder the only receiver out): Luke McCaffrey's chain points moved 3.04 -> 2.94. That crosses the stat
    recal's 3.0 gate, so his whole stat line lost the recal (targets 2.17 -> 1.43). The 0.1-point move itself was not traced
    further. This one row is also the largest team-target difference between the arms (0.78; next entry for the gate).

### 2026-11-02 - `lean` arm: pfs without the season anchor, luck and their refits ties pfs (simplification passes)
Bar `.sweeps/points_chain_lean_bar.md`, set before the run. Arm `lean = +v2_points_from_stat_line, -v2_season_anchor,
-v2_anchor_s_refit, -v2_expected_points_luck, -v2_luck_te_refit, -v2_luck_qb`, same run as the vso re-run.

**lean vs base** (harness): START-ALL 7.438 -> 7.419 (-0.019, CI -0.036 to -0.001); START-QB -0.072 (CI below 0), RB / WR /
TE -0.010 / -0.007 / -0.019; EVERY-START-ALL -0.027 (CI below 0); EVERY-ALL -0.021 (CI below 0); pairwise +0.003; bias
-0.002 -> -0.176 (WR +0.083 -> -0.363). SHIP-ELIGIBLE, the same numbers as the `pfs` arm earlier today.

**lean vs pfs, board to board.**
- The two runs' base boards are identical: 30,012 rows, every points and stat column equal.
- Scored on the panel, START rows (the union of base, pfs and lean START sets) give identical RMSE at every position (QB
  7.4244, RB 7.4513, WR 7.6474, TE 6.7204 in both).
- Every game: ALL 5.0015 -> 5.0016 (+0.0001); played rows: ALL +0.0010 (WR +0.0016, TE +0.0009). Within the bar (+-0.002, no
  START position worse than +0.005).
- 358 rows differ (TE 176, WR 135, RB 47, no QBs), all around the recal gate (chain points 2.6-3.6 across the middle 90%):
  - Without the anchor and luck, the gate reads a slightly different number, and the recal switches on or off.
  - Example: Jake Tonges SF 2025 weeks 8-9, 2.6 -> 5.5 / 5.2.

So with pfs on, the five flags do nothing but nudge rows across the gate. The proposal is pfs plus the five removals as one
ship (DEFAULT_FEATURES 81 -> 77; the user's call). The points line and the opening-week calibration stay for weeks 1-2.

### 2026-11-02 - The stat recal's 3.0-point gate is a cliff (finding, no flag; backlog)
Seen in both runs above. The recal applies only to rows with `Model Proj Pts >= STAT_RECAL_MIN_POINTS` (3.0), read after the
points chain. It switches on in full at the gate.

Projected and actual targets per row either side of it (2022-2025 weeks 3-17, pfs boards). These rows are not sidelined,
and include games the player did not play:

| | 2.75-3.0 projected | 2.75-3.0 actual | 3.0-3.25 projected | 3.0-3.25 actual |
|---|---|---|---|---|
| RB | 0.78 | 0.84 | 1.23 | 1.08 |
| WR | 1.77 | 1.58 | 2.32 | 1.99 |
| TE | 1.31 | 1.38 | 2.00 | 1.55 |

- With pfs, projected points jump about one point across a quarter-point step in chain points: TE 2.27 -> 3.38 (actual
  2.43 -> 2.87), RB 2.59 -> 3.57 (actual 2.96 -> 3.04).
- **The recal is not the part that is wrong. The gate is.** On played games (stage capture, 2021-2026, rows the recal moved)
  the recal is right just above the gate, even a little low:

  | 3.0-3.5 band | before recal | after | actual | MSE change |
  |---|---|---|---|---|
  | TE targets | 1.47 | 2.05 | 2.17 | -16% |
  | WR targets | 1.94 | 2.41 | 2.70 | -9% |
  | RB targets | 0.95 | 1.30 | 1.22 | -5% |

  TE receptions and yards gain 9-15% there, the most of any band. The apparent overshoot in the first table comes from the
  games those players sat (12-18% of them).
  - So the rows just below 3.0 are the ones short of a recal that would help them when they play.
  - The gate exists to keep players not expected to play from being lifted. Example: Van Jefferson, 2026 week 8, 0.00
    points, 0.06 -> 1.36 targets.
  - Lowering or ramping the gate trades played-game accuracy against surprise DNPs.
- Only rows below START are affected (START RMSE is identical with and without the five flags above). It matters for EVERY
  scopes, and for props on backups.
- Possible fix: a ramp starting below 3.0 (for example 1.5 -> 3.0), scored on both played and every-game rows. Logged as
  backlog M19. Not built: no START gain is expected.

### 2026-11-02 - `v2_points_from_stat_line_edges` (weeks 1-2, RB/WR/TE) passes its bar (candidate, off; user's call)
Bar `.sweeps/points_from_stat_line_edges_bar.md`, set before the run. It extends pfs to weeks 1-2 for the positions the edges
recal re-predicts. QBs keep the points line, which helps them on the panel (3 of 5 seasons). Harness v2, 2022-2025 weeks 1-2,
arm `e12 = +v2_points_from_stat_line, +v2_points_from_stat_line_edges` (pfs alone does nothing in weeks 1-2).

| scope | base | e12 | delta (CI) |
|---|---|---|---|
| START-ALL | 7.370 | 7.295 | -0.075 (-0.157, +0.001), 5 of 8 weeks better |
| START-QB | 8.344 | 8.344 | 0 (untouched) |
| START-RB / WR / TE | 6.872 / 7.920 / 5.015 | 6.781 / 7.808 / 4.977 | -0.091 / -0.112 / -0.038 |
| EVERY-START-ALL | 7.423 | 7.355 | -0.068 (-0.155, +0.016) |
| EVERY-ALL | 5.890 | 5.875 | -0.016 |
| pairwise (START-ALL) | 0.657 | 0.663 | +0.006 |

- Passes every line of the bar: the harness rule is INCONCLUSIVE (not REJECT); START-ALL is under -0.02; no START position
  is worse; EVERY-START-ALL is better.
- **By season** (START-ALL): 2022 -0.139, 2023 -0.007, 2024 -0.081, 2025 -0.089. That is 4 of 4, and both weeks (week 1
  -0.097, week 2 -0.063).
- **TE is the weak spot:** -0.26 in 2022, then +0.04 to +0.05 in 2023-2025 (the panel had TE 3 of 5). RB -0.17 in week 1, flat
  in week 2. WR better in both weeks.
- **Bias:** START-ALL -0.167 -> -0.190; every-game WR -0.19 -> -0.48 (the same WR stat-line shortfall as weeks 3-17); TE
  +0.55 -> +0.22.
- 2,021 player-weeks moved by more than 0.05 (572 players); on them RMSE -0.027.
- **Largest moves are TE/WR re-levels.** Down: Jake Ferguson 2023 week 2, 10.7 -> 4.8 (actual 10.1). Up: Kupp 2022 week 2,
  21.2 -> 25.8 (actual 31.8).

With pfs and this extension both on, the points line runs only for QBs in weeks 1-2. The opening-week stat calibration stays:
it calibrates the stat line that the edges recal starts from.

### 2026-11-02 - Two more audit candidates: `v2_wr1_capacity_relief` and the xTD missing-prior fix (off; harness queued)
**WR1s run under, and it is the capacity cut, not concentration.** Error map: START WR1s +0.71 (5 of 5 seasons), in every
spread bucket (+0.62 to +0.91).
- The WR1's projected share of the team's WR targets is above actual in every season (0.438 vs 0.410 in 2021 ... 0.459 vs
  0.432 in 2026), so the split is not too flat at the top.
- Stage capture, played games: of the pass-capacity cut to the WR1's targets / receiving yards only beta 0.72 / 0.80 comes
  true (2026: 0.31 / 0.64), against WR2 0.95 / 1.16 and WR3 1.09 / 1.04. The vacancy pass also hands WR1s a little too little
  (beta 1.29).
- `v2_wr1_capacity_relief` (weeks 3+): each room's lead WR (most targets before the fit, name breaks ties) takes 1 + 0.6 x
  (factor - 1) of the uniform factor; nothing is reassigned.
- This is not the 2026-08-29 waterfall the user reverted: there the WR1/WR2/TE1 were fully protected and the tail absorbed
  everything.
- Simulated through the recal (pfs scoring): START-WR 7.643 -> 7.633 (4 of 5 seasons, 2021 +0.003); bias +0.33 -> +0.18;
  2026 7.479 -> 7.462. Bar `.sweeps/wr1_capacity_relief_bar.md`.

**Rookies' expected TDs were cut by a share-blend bug.**
- START rookie RBs in weeks 3-5 run +1.8 points. Two-thirds is rushing TDs (0.18 projected vs 0.38), and the rookie rate per
  carry is half the veterans' at every workload.
- With zero TD events (pure xTD) it is 0.009 vs 0.027 on the same carries; actual 0.035.
- **Cause:** `xtd_blended_rate` read a player absent from last season's zone usage as a 0.0 prior share. The value is finite,
  so the "current share only" branch never ran, and his real share was blended with the fake 0 at weight 4 / (games + 4).
  - That is 0.2x his xTD in week 2, about 0.43x after 3 games, and 0.75x after 12.
  - Jeanty 2025 week 4: 0.657 computed as 0.282.
  - Week-2 boards: Nabers 7.1 targets -> 0.02 receiving TDs, McMillan 8.0 -> 0.03.
- **`v2_xtd_missing_prior_share`:** an absent player has no prior share. **`v2_xtd_missing_prior_overall`:** his prior share
  is his current share of the team's opportunities over all zones, so a 3-game zone share is shrunk toward his overall role.
- The plain fix took Hampton (4 of 5 inside-the-5 carries) to 1.08 rush TDs on 16.8 carries; the overall variant gives 0.86.
- Approximation on the START rows (plain fix): START-RB -0.014 (5 of 5), rookie RB bias +1.00 -> +0.25, START-ALL -0.006.
- One-board smoke (2025 week 4): only absent players move (20 rows' rushing TDs, 55 rows' receiving TDs).
- Bar `.sweeps/xtd_missing_prior_share_bar.md`, plus a weeks 1-2 run (week 2 moves the most).

**Logged, not built:**
- M20, week-1 rookies get almost no volume. Backtests use the 15th-percentile share because the Ourlads floor is live-only;
  a diagnostic arm with `v2_historical_ourlads` is queued.
- M19, the recal gate (entry above).

### 2026-11-02 - `v2_te_capacity_relief` misses its bar (stays off)
Bar `.sweeps/te_capacity_relief_bar.md`, set before the run. Harness v2, 2022-2025 weeks 3-17, arms `te` and `te_pfs`.

| `te` vs today's default | delta (CI) | bar |
|---|---|---|
| START-TE | -0.003 (-0.041, +0.033) | <= 0, passes |
| EVERY-START-TE | **+0.010** (-0.030, +0.048) | <= 0, **fails** |
| START-ALL | -0.002 (-0.008, +0.003) | within +0.002, passes |
| START positions | WR -0.001, QB / RB 0 | none worse than +0.005, passes |

- **TE bias overshoots in the chain:** START-TE -0.276 -> +0.155 (harness sign; from 0.28 under to 0.16 over). The points
  line passes the relief straight into points, so a stat-level move that matched the stage's beta lands too far in points.
- **The pfs world** (reported, not gating; `te_pfs` against the earlier `pfs` arm, base boards identical, scored on the panel
  with harness-style START unions):
  - START-TE -0.014 (CI -0.040 to +0.010), every-game START-TE -0.005, START-ALL -0.002;
  - TE bias on played START rows +0.39 -> +0.13;
  - by season +0.028 (2022), -0.015, -0.023, -0.048.
  - On the stat line it does what the stage sizing said, but the gain is inside the noise.
- 4,282 player-weeks moved (433 players).

By its bar the flag fails, so it stays off. If pfs ships it could come back as a pfs-world test with its own bar (small
expected gain). The TE stage beta (0.58-0.63) stands as a finding.

### 2026-11-02 - `v2_vacancy_source_order` SHIPPED (DEFAULT_FEATURES = 82)
User: "receiver vacancy fix can be committed". Evidence in the re-run entry above: a correctness fix (the vacancy split no
longer depends on the board's row order), START-ALL -0.001 (CI -0.002 to +0.000), no position worse, RMSE -0.022 on the 584
rows it moves. It changes stat volumes before the points line; the calibration line is not re-fit for a move this small.

Every harness base arm changes with it. Board-to-board comparisons against base boards saved before this commit need the
`vso` arm's boards, not the old base. The 2026-11-02 weeks 1-2 runs queued behind the WR1/xTD run start after this commit,
so their base includes it. Undo: remove the flag.

### 2026-11-02 - pfs and the `lean` removals scored stat by stat (diagnostic; no change)
User: "did you test each stat for each position to check whether accuracy falls?" Boards of the 2026-11-02 runs (base and
`pfs` from the first vso run, `lean` from the re-run; 30,012 rows, 29,704 matched to the panel), 2022-2025 weeks 3-17, MSE
per stat by position (QB passing attempts / yards / TDs and rushing; RB rushing and receiving; WR receiving and rushing
yards; TE receiving), START (union of the three arms' START sets) and every row, every game and played games:
- **pfs changes no stat column on any row.** It only replaces the points total with the stat line scored, so every stat's
  accuracy is identical to today's.
- **lean changes 363 rows' stats** (rushing attempts / yards, targets, receptions, receiving yards; no QB passing, no TDs),
  all through the stat recal's 3.0-point gate. START: 0.0% change on every stat at every position. Every row: -0.07% to
  +0.11% (every game) and 0.00% to +0.24% (played; worst TE receptions +0.24%, TE targets +0.17%). Inside the noise.

### 2026-11-02 - TE capacity relief follow-up: why it overshoots, and why it stays off
User: "te capacity has potential maybe? it is lowering bias and error is small increase... see if you can get it correct".

**The overshoot is the points chain reading the stat line before the recal** (te boards against base, played START TEs,
2022-2025):
- the relief adds +0.18 targets to the final stat line (beta 0.73: most of it comes true);
- the recal'd stat line scores +0.27 points higher, and all of that comes true (beta 1.08). Bias 0.36 under -> 0.09 under,
  RMSE 6.743 -> 6.729;
- the chain's raw points come from the stat line *before* the recal, which carries the full relief (+0.45). The points
  line passes that through almost one for one (+0.43), so chain points end 0.07 over (every game 0.24 over).
- So with `v2_points_from_stat_line` the relief lands right on 2022-2025. That is the `te_pfs` result (START-TE -0.014).

**2026 says no.** Simulated through the recal on the 2026 weeks 3-7 capture (pfs scoring; 100 START TE rows): START-TE
7.342 -> 7.387 at elasticity 0.5, worse at every elasticity from 0.8 down. 2026 START TEs already run 0.36 over.

**Split by the TE's rank in his room** (stage capture, pass-capacity beta, played games):

| | targets 2021-2025 | by season | 2026 | receiving yards 2021-2025 | 2026 |
|---|---|---|---|---|---|
| TE1 | 0.67 | 0.50-0.98 (2022 0.98) | 0.82 | 0.60 | 1.33 |
| TE2+ | 0.32 | -0.06-0.66 | 0.07 | 0.38 | -0.01 |

- The cut that does not come true is the backup TEs'. The TE1 cut mostly holds, fully in 2022 and 2026: the two seasons
  where lifting every TE hurt START.
- A backup-only relief (TE1 unchanged; TE2+ elasticity 0.6 / 0.3 / 0) was simulated the same way. START-TE flat
  (+0.000 to +0.001). Every-game TE 3.9617 -> 3.9616 (2021-2025) and 4.4546 -> 4.4496 (2026). Played TE -0.011 / -0.012.
  Right in direction but worth almost nothing in points: a backup's cut is about 0.14 targets.
- No flag built, no harness run. `v2_te_capacity_relief` stays off. Revisit when 2026 has more weeks: the TE1 cut's beta
  ran 0.50-0.98 by season, so 2022-2025 alone cannot say which way it goes.

### 2026-11-02 - SHIPPED: points from the stat line (`v2_points_from_stat_line`, `_edges` RB/WR), anchor and luck retired (DEFAULT_FEATURES = 79)
User: "ship pfs and the 5 removals, edges RB/WR only". Evidence: the pfs, `lean` and `e12` entries above and the per-stat
check.
- **On:** `v2_points_from_stat_line` (weeks 3-17: the points total is the displayed, recal'd stat line scored, times the WR
  Questionable cut) and `v2_points_from_stat_line_edges` (the same in weeks 1-2, for RB and WR only).
- **Off (retired):** `v2_season_anchor`, `v2_anchor_s_refit`, `v2_expected_points_luck`, `v2_luck_te_refit`, `v2_luck_qb`.
  With pfs on, their only effect was to move 363 below-START rows across the stat recal's 3.0-point gate. They stay in
  POST_CALIBRATION_FEATURES, so a run that turns them back on keeps calibration dumps clean.
- **Edges positions** `POINTS_FROM_STAT_LINE_EDGE_POSITIONS = ('RB', 'WR')`. TEs were better only in 2022 in the weeks 1-2
  harness, so they keep the points line with the QBs. The RB/WR harness rows are unchanged by dropping TE (the flag
  changes no stats and acts per position): START-RB -0.091, START-WR -0.112.
- **What still uses the points line:** QBs and TEs in weeks 1-2. In every week it also sets the number that the recal gate
  (`Model Proj Pts >= 3`) and the vacancy pass read. Calibration and the opening-week stat calibration stay.
- **Stats:** pfs changes no stat column. The retirements move stats only on rows near the recal gate (START: 0.0% on
  every stat).
- CALIBRATION_INPUT_FEATURES is unchanged (71 flags). pfs and edges joined POST_CALIBRATION_FEATURES.
- **Harness bases change.** Every arm's base is now the 79-flag model. The 2026-11-02 WR1/xTD weeks 3-17 run was
  started on the 81-flag default; its `*_pfs` arms are the comparable ones. The weeks 1-2 runs queued behind it start on
  the new default.
- Tests updated: tests/test_points_from_stat_line.py, test_opening_week_stat_calibration.py, test_expected_points_luck.py,
  test_calibration_audit_flags.py, and the season-anchor build test in test_weekly_projections.py (now built without
  pfs).
- Undo: swap the flags back.

### 2026-11-02 - `v2_wr1_capacity_relief` and the xTD missing-prior fix pass their bars (candidates, off; user's call)
Bars `.sweeps/wr1_capacity_relief_bar.md` and `.sweeps/xtd_missing_prior_share_bar.md`, set before the run. Harness v2,
2022-2025 weeks 3-17, run 05:42-08:10 on the 81-flag default (before today's vso and pfs ships). Base boards identical to
the earlier 2026-11-02 runs (30,012 rows, every points and target value equal).

| arm vs the 81-flag default | START-ALL | START-RB | START-WR | START-TE | START-QB | bar |
|---|---|---|---|---|---|---|
| `wr1` | -0.005 (CI -0.011, +0.002) | 0 | -0.010 (EVERY-START-WR -0.005) | -0.001 | 0 | passes |
| `xtdp` (plain) | -0.006 (CI -0.010, -0.003) | -0.014 (CI below 0) | -0.001 | -0.003 | -0.005 | passes |
| `xtdp2` (overall) | -0.007 (CI -0.011, -0.004), 43 of 60 weeks | -0.017 (CI below 0) | -0.002 | -0.006 | -0.004 | passes |

- Bias growth within the cap: wr1 +0.077, xtdp +0.052, xtdp2 +0.053. Both xTD arms pass. By the bar's rule (the better
  START-ALL, a tie within 0.002 going to xtdp2) **xtdp2 (`v2_xtd_missing_prior_overall`) is the pick**.
- **Rows moved:** wr1 1,808 (173 players; played RMSE -0.023); xtdp 3,229 (RMSE -0.026 every game); xtdp2 3,514 (514
  players; every game -0.030, played -0.047; raised RBs -0.070 / -0.091).
- **Rookie rushing TDs** (played RBs with 5+ projected carries): per carry 0.0182 -> 0.0260 with xtdp2 (actual 0.0280);
  per game 0.177 -> 0.254 (actual 0.281). Veterans unchanged (0.0336 vs actual 0.0335).

**In the pfs world (today's 79-flag default).** Board to board against the `pfs` arm. An arm's pfs points = pfs points + Q
factor x (its stat line scored - the base stat line scored). The method matches the real `xtdp_pfs` arm within 0.0005 at
every position. START, union of the two arms' START sets, every game:
- xtdp2: ALL -0.006 (CI -0.011, -0.002), RB -0.016 (CI below 0; 4 of 4 seasons), WR -0.001, TE -0.003, QB -0.004.
- wr1: WR -0.011 (CI -0.022, -0.000; 4 of 4 seasons), ALL -0.005 (CI -0.009, +0.001). Played START WR -0.014, and the
  WR bias falls from 0.39 under to 0.26 under: the relief also offsets part of pfs's WR shortfall.

Not built here: a 2026 read for xtdp2 (the xTD rates need a rebuild). WR1 was simulated on 2026 weeks 3-7 before the run
(START-WR 7.479 -> 7.462). The weeks 1-2 xtdp / xtdp2 run follows on the 79-flag default. Both flags go to the user.

WR1 is not the 2026-08-29 waterfall the user reverted. There, the WR1/WR2/TE1 were fully protected and the tail absorbed
the cut. Here only the lead WR's cut is softened to 60%, and nothing is reassigned.

### 2026-11-02 - Weeks 1-2: `v2_xtd_missing_prior_overall` passes, the plain fix fails; the depth-chart diagnostic (M20, new M21)
Harness v2, 2022-2025 weeks 1-2, on the 79-flag default (run 08:10-08:26). Bar (set before the run): START-ALL <= 0, no
START position worse by more than +0.05.
- **xtdp2 passes:** START-ALL -0.003 (CI -0.015 to +0.009); RB +0.003, WR -0.002, TE -0.017 (CI below 0), QB -0.003. So
  `v2_xtd_missing_prior_overall` passes in weeks 3-17 and 1-2.
- **xtdp (plain) fails:** START-ALL +0.019 (CI +0.001 to +0.043; harness REJECT), WR +0.039, 0 of 4 weeks better. With 1
  game of zone usage, the raw share is too noisy; the overall-share shrink is what makes the fix safe in week 2.

**Depth-chart diagnostic** (arm `ho = +v2_historical_ourlads`; bar `.sweeps/historical_ourlads_rookies_bar.md`, a
diagnostic, not a ship test):
- It did not test the rookie floor. The flag opens the archived chart and the QB1 / roster overlay only. The role floor
  and the preseason RB allocator stay gated `not historical_target`. Rookie volume was unchanged (M20 stays open).
- **It found a QB gap (backlog M21).** START-QB -1.65 (CI -2.66 to -0.46), START-ALL -0.39. 44 of 247 week-1/2 starting
  QBs were projected under 5 points without the chart, 4 with it; all in week 1. Lamar Jackson 2022, Burrow 2024 and
  Lawrence 2025 were at 0.0: the backtest's week 1 picks the QB who finished last season. Live boards read the chart,
  so this is a backtest-realism gap.
- Consequences: weeks 1-2 harness scores and weeks 1-2 fits have used chart-less boards. With the chart, week-1
  starters run 0.7 over on average (by season +0.70, -2.61, -1.31, +0.44, actual - projected). That is consistent with a
  week-1 QB line inflated by the zeroed starters it was fit on. RB/WR are untouched (START-WR 0.000, RB -0.024), so the
  RB/WR edges ship stands.
- To do before 2027 week 1: force the chart on in weeks 1-2 harness runs, re-fit the week-1 QB line on chart-on dumps,
  and open the floor / allocator to backtests to answer M20.

App: the rankings tab's "How the point total is built" panel now ends with a "Stat line scored" row when
`v2_points_from_stat_line` set the total (tests/test_points_from_stat_line.py).

### 2026-11-02 - Live check of the 79-flag default (2026 week 9 board)
Built live (`apply_injury=True`, as of week 9) on today's default and on the pre-pfs set (the anchor and luck on). Output
in `.sweeps/live_smoke_79.txt`.
- 520 rows, no non-finite or negative totals.
- Every row's total equals its stat line scored (0 of 520 off by more than 0.06). No Questionable-cut rows this week.
- Top-24 by position, mean points: WR 14.85 -> 14.30 (-0.55), QB 17.18 -> 16.91, RB 14.72 -> 14.86, TE 10.10 -> 10.12.
  The WR drop is the stat-line shortfall seen in the harness (START WRs ran 0.2-0.4 under on the stat line);
  `v2_wr1_capacity_relief` would offset part of it at the top.
- Largest moves: Tanner McKee 13.1 -> 10.2, Colston Loveland 14.5 -> 12.1, Josh Allen 19.9 -> 22.2, Matthew Golden
  13.5 -> 11.3.
- The rankings detail for the top row carries `points_from_stat_line` (the app's new "Stat line scored" row).

### 2026-11-02 - SHIPPED: `v2_wr1_capacity_relief` and `v2_xtd_missing_prior_overall` (DEFAULT_FEATURES = 81)
User: "Ship wr1 relief and if you think rookie td fix is good go ahead". The xTD fix ships on that judgment: it removes a
real bug (an absent player's prior zone share read as 0) and passed its pre-set bars in weeks 3-17 (START-ALL -0.007, CI
below 0; START-RB -0.017; pfs world RB -0.016, 4 of 4 seasons) and weeks 1-2 (START-ALL -0.003). The plain
`v2_xtd_missing_prior_share` stays off (it failed weeks 1-2). Evidence for both: the two 2026-11-02 entries above.
Both move stat volumes before the points line, so pfs scores them; the points line is not re-fit (CALIBRATION_INPUT_FEATURES
71 -> 73, as with vso). No 2026 harness read exists for the xTD fix; the live board below is its only 2026 look.

**Live check** (2026 week 9, `apply_injury=True`, 81 flags vs 79; `.sweeps/live_smoke_81.txt`):
- 520 rows, no non-finite or negative totals; every row's total equals its stat line scored.
- Top-24 mean points: WR 14.32 -> 14.58 (+0.26, about half of pfs's -0.55 WR drop), QB +0.01, RB and TE 0.00.
- WR1 relief: 30 lead WRs moved, targets 6.90 -> 7.21, points 11.78 -> 12.25 (Nacua +1.0, Garrett Wilson / Flowers +0.9).
- xTD fix: 13 RBs' rushing TDs moved, 0.85 -> 1.43 in total, all rookies or players absent last season (Kaelon Black
  0.21 -> 0.33, Jeremiyah Love 0.07 -> 0.14); rookie WRs' receiving TDs too (KC Concepcion 0.13 -> 0.23).
- Two depth WRs jump more than either fix explains: Ted Hurst III 2.8 -> 4.4 (targets 1.86 -> 2.94) and Laquon Treadwell
  2.9 -> 3.8. Both sit at the stat recal's 3.0-point gate, and their xTD receiving TDs rose; most likely they crossed it
  (backlog M19, the gate cliff), not a fault in either flag.

### 2026-11-02 - Display changes: role-specific matchup, Deep Dive columns, centered tables, quieter text (no model change)
User's display notes. The 2026 week 9 default board is value-for-value identical on the old and new code (515 rows x 120
columns, 0 numeric cells differ); the data-layer edits only add fields to the explanation logs.
- **Board column `Def Rank` -> `Def Mult`** (and the games view's MATCHUP tone). Before it was one number per position and
  opponent. Now `_role_matchup_by_player` (ui/tabs/rankings.py) blends the model's own per-stat defense multipliers by the
  points each stat scores for THAT player: sum(points) / sum(points / multiplier). A QB who runs weighs the rushing multiplier,
  a slot WR / TE his alignment- and scheme-specific allowed multiplier, a back who catches passes the receiving one;
  interceptions weigh negatively. The colour is its percentile among the position's players projected for 3+ points. The
  position-wide rank still shows in the decomposition header.
- **Deep Dive player log:** `Result` and `Score` are one column ("W 59-37"); `Matchup %` (the opponent's multiplier for that
  stat as a percentile of all defenses in the log's matrix, 100 = softest, reversed for interceptions), `Snap %` and
  `Team plays` (the real count: `load_team_weekly_plays(discount_overtime=False)`, not the overtime-discounted one the model
  divides by; not loaded for a backtest). The `Allowed` cells of the defense tables are coloured by allowed / the offense's
  own average (green = more, red = less). A two-years-back log has no matrix, so no `Matchup %`.
- **Market lines tab:** a `Model median` column after De-vig (data/weekly_median.py).
- **Decomposition dialog:** the four header tiles share one height; the matchup line reads "BAL defense vs QB: #20 of 32
  toughest · 2026 37% + 2025 63%"; switching a Deep Dive stat tab no longer jumps to the top (the old script restored the
  scroll position after the dialog had already collapsed, and gave up when the new tab was shorter; the new one holds the
  dialog's height until the new panel has arrived).
- **Every `st.dataframe`** centers its cells (a wrapper adds `alignment='center'`; the index / player name stays left) and
  draws its header at weight 600 (a canvas script: Streamlit's theme gives header and cells one weight).
- **Explanatory text:** long captions (200+ characters in every tab, plus the long ones in the decomposition and the Live data
  hub) became `quiet_note` dropdowns: dim text with a small arrow, no outline.

### 2026-11-02 - Audit pass 2 (error-first): the model is right almost everywhere; one consistency candidate, a few parked leads
User: "keep working through the model ... find more things where we have the right idea, but we're making some small errors."
Scans, all on the 2021-2025 START pool (error map, pfs world) unless noted; scripts in the session scratchpad.
- **Residual scan:** 2,800 buckets (position x stat x 28 features, quartiles and categories); 104 clear |t| >= 3 with the same sign
  in 4+ seasons. Almost all are one lead seen many ways: QB passing attempts (-0.8, over-projected, 5 of 5 seasons) and the
  Questionable WR rows. Nothing else is above 0.35% of a position's MSE.
- **Stat level:** START mean bias is under 3% of the projection for every stat (WR targets +0.12 on 6.7, TE yards +1.5 on 42,
  QB attempts -0.77 on 33). **Team level:** summed projected attempts / carries / targets / TDs / yards are within 0.7-5.6% of the
  actual team sums; the touchdown slope on the implied team total is 0.91-0.96 of actual (receiving TDs 1.29).
- **Rookies:** the remaining rookie error was touchdowns only (RB rush +0.11, WR receiving +0.09, TE +0.12 per game). On the
  `xtdp2` harness arm it is +0.03 / -0.005 / +0.04, so the xTD fix (shipped today) covers it. Volume and yardage are unbiased.
- **Recency:** last-3 vs season-to-date form adds nothing beyond the projection for rookies or veterans in WR/TE/QB; the one hit
  is RB carries (vets +0.13 per carry of difference, t 2.9; 0.23 in games 4-6, t 2.4), one of ~30 tests, not built.
- **Live vs market (2026 weeks 3-8, pre-kickoff boards):** the ledger vintages sit 11% above the market on QB passing yards, but
  4 of 165 rows are teams the board had NO starting QB for (QB1 selection required, before the M6 fallback shipped): 14% of the
  QB passing SSE. Replaying today's model on weeks 3-7, starters only: RMSE 64.8 vs the market's 62.6, spread of QB yards 32.5 vs
  26.7 (the ledger vintages were 38-42; the board for week 9 is 28). So the M15 recal closed most of that gap.
- **Questionable WRs (built, off): `v2_questionable_stat_cut`.** With points from the stat line the WR points carry a 0.83 cut and
  the stat line does not: on the 278 Q-tagged START rows the stat columns run over (yards -7.6, receptions -0.49, TDs -0.15, 5 of 5
  seasons). The flag cuts the columns per stat (targets 0.926, receptions 0.888, yards 0.862, TDs 0.564) and scores that line.
  Held out by season the points RMSE is 6.841 against 6.808 for the shipped in-sample 0.83 and 6.849 for a uniform factor fit out
  of sample; stat bias goes to ~0 and stat RMSE falls 1-3%. Points-neutral by design, so the harness cannot see it; only props and
  the displayed stat line change. Needs v2_questionable_workload and v2_points_from_stat_line. User's call.
- **Parked (each under 0.2 of a point of MSE, or not a START problem):** QB passing attempts spread across QBs (slope of actual on
  projection 0.75 in 2021-2025, 0.56 in 2026 weeks 3-7; shrinking the deviation from the week's mean by 0.75 is -1.1% attempts MSE,
  4 of 5 seasons, and -2.7% in 2026, but attempts feed only attempts props); team targets 1.8% and receiving yards 3.3% under the
  actual team sums (the pass-capacity cut, beta 0.6-0.9); QB attempts too flat in the implied total (stage beta 3.8, team slope
  0.50 projected vs 0.68 actual); the stat recal's 3.0-point gate (M19); vet WR receiving TDs -9% over (t -3.6, 4 of 5).
- **Process note:** the 2026-11-02 UI commit (d1b11d5) broke four test files whose fake `st` predates quiet_note
  (test_opening_week_stat_calibration, test_stat_recal_own_history, test_top_end_yardage, test_questionable_workload); fixed in
  the next commit. The whole suite passes.

### 2026-11-02 - SHIPPED: `v2_questionable_stat_cut` (DEFAULT_FEATURES = 82)
User: "if the questionable thing helps prop accuracy I think we should include it". It does. Q-tagged WR START rows (278, 2021-2025
weeks 3-17, played); the per-stat factors for each season are fit on the OTHER four seasons; P(over) from the shipped prop engine
(data/prop_probability.py) at fixed lines, scored against the result (`q_prop_accuracy.py` in the session scratchpad):

| | uncut stat line | cut stat line |
|---|---|---|
| receiving yards, mean P(over) over 7 lines (25.5-85.5) vs actual over rate | 8-10 points too high at every line | 0.5-2 points off |
| receiving yards, Brier pooled | 0.2146 | 0.2128 (3 of 5 seasons) |
| receptions, Brier pooled | 0.1954 | 0.1946 (3 of 5) |
| anytime receiving TD, Brier (Poisson on the mean) | 0.1803 | **0.1694** (4 of 5); mean P 0.31 vs 0.22 actual -> 0.19 |

So the stat line a prop is priced on was biased high for these players, the probabilities were overconfident, and the cut fixes
the level. Brier on yards and receptions moves little because Brier on a 278-row sample is noise-dominated; the calibration
error and the TD Brier are the real gain. Points are unchanged in accuracy (pooled held-out RMSE 6.84 vs 6.81 / 6.85, see the
audit-pass-2 entry). Registered in POST_CALIBRATION_FEATURES (acts after the recal, like pfs).
- End to end on the 2024 week 8 backtest board with the injury replay: exactly the 8 Questionable WRs move (Hill 13.36 -> 12.90,
  targets 7.74 -> 7.17, yards 72.6 -> 62.6, TDs 0.61 -> 0.34), every one's points equal his stat line scored. The live 2026 week 9
  board has no Questionable WR yet (FantasyPros not pulled), so the live check is the backtest.
- The points panel drops the uniform "Questionable tag" row for these players (it no longer sets the total) and says the cut is in
  the stat line; the explanation carries `questionable_stat_cut` (stat -> before, after).
- The uniform 0.83 cut still runs first (it sets the points the stat recal's 3.0-point gate reads, unchanged); only the final
  scoring of the line differs. Undo: remove the flag.

### 2026-11-02 - Are targets and receiving yards too low? Levels are right in the backtests; the capacity cut is the one structural source
User: "figure out if we can get targets and yards a little higher closer to accuracy". Stage capture (2021-2025 weeks 3-17, 2026
weeks 3-7), played rows, START-like pools (top 55 WR / 20 TE / 40 RB by that stat's projection each week):

| actual - projected | WR targets | WR rec | WR yards | TE targets | TE yards | RB targets | RB rec yards |
|---|---|---|---|---|---|---|---|
| START 2021-2025 | +0.08 (+1.2%) | +0.04 | -0.1 (-0.2%) | +0.10 (+1.8%) | +1.1 (+2.6%) | +0.05 (+1.4%) | +0.1 (+0.6%) |
| START 2026 weeks 3-7 | +0.31 (+4.8%) | +0.27 (+6.3%) | +2.3 (+4.4%) | +0.08 | -3.8 (-8%) | +0.01 | +0.5 |

- **Backtest levels are right** (every |t| under 1.7). The 2026 WR shortfall is the passing surge (W1: QB attempts +5% over the
  projection in weeks 3-7), and the market is lower still on WR yards (-5.0 vs the model's -3.4 on the ledger).
- **Under-projection in the ledger is mostly the low-line tier** (WR yards: bottom line quartile -6.1 model / -8.9 market, top
  quartile -3.6 / -2.6): conditioning on a low line selects players who then beat it.
- **A level drift correction does not help:** pool bias over weeks 3..w-1 added to week w gets the next week wrong (MSE +0.1 to
  +1.4% for WR/TE/RB targets and yards in most seasons; QB attempts -1.0%). Week-to-week league level does not persist.
- **The pass-capacity cut is the structural piece.** Beta of the cut (fit without each season, START pools): RB targets /
  receptions / yards 0.71 / 0.69 / 0.65 in 6 of 6 seasons; TE 0.80 / 0.77 / 0.69 (4 of 6); WR1 0.73 / 0.75 / 0.81 (relief shipped);
  WR2+ 1.06 / 1.15 / 1.18 (not over-cut; left alone). Taking the rest back for backs: receiving-yards bias +0.55 -> -0.02,
  receiving points MSE -0.45% (6 of 6 seasons).
- **Built (off): `v2_rb_capacity_relief`** (each back takes 0.6 of the capacity factor's move, nothing reassigned), harness arms
  `rb6` and `rb6_te` queued (.sweeps/run_rb_capacity.bat, bar .sweeps/rb_capacity_relief_bar.md set first).
- Left for week 8 final: the 2026 team pass volume (W1 / M2).

### 2026-11-02 - `v2_rb_capacity_relief` harness result: levels fixed, points neutral, misses its bar by 0.004 (off; user's call)
Run 19:48-21:12, harness v2, 2022-2025 weeks 3-17, 82-flag default (`.sweeps/rb_capacity_relief_bar.md`, set before the run).

| arm | START-RB | EVERY-START-RB | START-ALL | START-TE | EVERY-START-TE | verdict |
|---|---|---|---|---|---|---|
| `rb6` (+rb relief 0.6) | +0.000 (CI -0.007, +0.008) | **+0.004** (-0.004, +0.011) | +0.000 | 0 | 0 | INCONCLUSIVE; fails the bar's EVERY-START-RB <= 0 by noise |
| `rb6_te` (+ TE relief 0.5) | +0.000 | +0.004 | -0.000 | +0.006 (-0.020, +0.031) | +0.014 (-0.012, +0.040) | INCONCLUSIVE |

- **Stat level, same START pool in every arm** (actual - projected, played): RB targets bias +0.063 -> +0.001 (MSE -0.9%),
  receptions +0.041 -> -0.008 (-0.8%), receiving yards +0.445 -> +0.076 (-0.5%). The relief puts the backs on level.
- **Points do not follow:** START-RB points bias +0.102 -> +0.179, because START backs' total is already slightly over (the
  rushing part runs high) and more receiving adds to it. The capture-based estimate of -0.45% receiving-points MSE did not
  reproduce on the harness (RMSE +0.000).
- **TE relief at 0.5 overshoots:** TE targets +0.080 -> -0.104, receptions +0.066 -> -0.062, yards +1.13 -> -0.42 (MSE -0.2 to
  -0.3%); START-TE points bias -0.27 -> +0.01. By interpolation an elasticity near 0.75 lands on level (targets about -0.01).
- Not shipped. For props the RB stat columns are better; for points it is a wash.

### 2026-11-03 - Pass-capacity relief screen: backs 0.6 confirmed, tight ends 0.75 (off; user's call)
Run 22:35-01:44, harness v2, 2022-2025 weeks 3-17, each arm alone vs the 82-flag default; base boards identical to the 0.6 run
(max diff 0.0). Bar and pick rule: `.sweeps/capacity_relief_screen_bar.md` (set first). Stat bias = actual - projected on the START
pool fixed by the base board's rank (RB 40, TE 20), played rows.

| backs, e | targets bias | receptions bias | yards bias | stat MSE (t/r/y) | START-RB | EVERY-START-RB | START-ALL | sq. bias (base 3.0) | eligible |
|---|---|---|---|---|---|---|---|---|---|
| 1.0 (today) | +0.063 | +0.041 | +0.445 | | | | | 3.000 | |
| 0.4 | -0.029 | -0.033 | -0.107 | -1.0 / -0.8 / -0.5% | +0.002 | **+0.007** | +0.000 | 0.922 | no (EVERY-START-RB > +0.005) |
| 0.5 | -0.014 | -0.021 | -0.015 | -1.0 / -0.8 / -0.5% | +0.001 | +0.005 | +0.000 | 0.307 | yes |
| **0.6** | +0.001 | -0.008 | +0.076 | -0.9 / -0.8 / -0.5% | +0.000 | +0.004 | +0.000 | **0.072** | yes - picked |
| 0.7 | +0.017 | +0.004 | +0.168 | -0.8 / -0.7 / -0.4% | -0.001 | +0.002 | -0.000 | 0.222 | yes |
| 0.8 | +0.032 | +0.016 | +0.261 | -0.6 / -0.5 / -0.3% | +0.000 | +0.002 | +0.000 | 0.760 | yes |

| tight ends, e | targets bias | receptions bias | yards bias | stat MSE (t/r/y) | START-TE | EVERY-START-TE | START-ALL | sq. bias (base 3.0) | eligible |
|---|---|---|---|---|---|---|---|---|---|
| 1.0 (today) | +0.080 | +0.066 | +1.132 | | | | | 3.000 | |
| 0.5 (old flag) | -0.104 | -0.062 | -0.422 | -0.2 / -0.2 / -0.3% | +0.006 | +0.014 | -0.000 | 2.708 | no |
| 0.6 | -0.067 | -0.036 | -0.117 | -0.2 / -0.2 / -0.3% | +0.002 | +0.009 | -0.000 | 1.025 | no (overshoot, EVERY-START-TE) |
| **0.75** | -0.013 | +0.002 | +0.342 | -0.3 / -0.2 / -0.3% | +0.000 | +0.005 | -0.001 | **0.118** | yes - picked |
| 0.9 | +0.042 | +0.040 | +0.809 | -0.1 / -0.1 / -0.2% | +0.001 | +0.003 | -0.001 | 1.155 | yes |

- Every arm's verdict is INCONCLUSIVE (no point-level effect; all CIs include 0). The choice rests on stat level, as the bar said.
- **Backs at 0.6:** MSE of all three stats lower in 4 of 4 seasons (-0.2 to -1.4%); bias by season targets +0.07/+0.15/+0.01/+0.03
  -> 0.00/+0.08/-0.04/-0.03. Targets and receptions cross zero near 0.6-0.67, yards near 0.5.
- **Tight ends at 0.75:** MSE lower in 3 of 4 seasons; 2023-24 (TEs ran 2.5 yards under) gain 0.4-1.1%, 2022 (already 0.5 over) loses
  0.6-1.1%, 2025 about even. START-TE points bias -0.285 -> -0.140. EVERY-START-TE +0.005 sits exactly on the bar's limit (CI
  -0.010, +0.019), and START-TE pairwise accuracy -0.002 (CI -0.005, 0.000).
- **Watch:** 2026 weeks 3-7 START TE receiving yards already run 8% OVER the board (-3.8, n=100); a TE lift pushes that further.
  START backs 2026: receiving yards +0.45 under, consistent with the lift.

### 2026-11-03 - SHIPPED: `v2_rb_capacity_relief` (0.6) and `v2_te_capacity_relief` (0.75) (DEFAULT_FEATURES = 84)

User: "yep 0.6 for backs and 0.75 for TE." Weeks 3+, the pass-capacity pass takes only part of its move from backs (`RB_CAPACITY_ELASTICITY`
0.6) and tight ends (`TE_CAPACITY_ELASTICITY` 0.75, was 0.5 as a candidate); the difference is not reassigned. The values come from the
screen above (backs 0.4-0.8, tight ends 0.5-0.9; pick rule in `.sweeps/capacity_relief_screen_bar.md`).

- **What changes:** START backs' targets / receptions / receiving yards bias +0.063 / +0.041 / +0.445 -> +0.001 / -0.008 / +0.076; START tight
  ends +0.080 / +0.066 / +1.132 -> -0.013 / +0.002 / +0.342. The stat recal and the points-from-stat-line total read these, so backs'
  and tight ends' points rise a little with them.
- **Points:** neutral and INCONCLUSIVE at every value tested (START-ALL +0.000 backs, -0.001 tight ends; EVERY-START-RB +0.004 and
  EVERY-START-TE +0.005, both inside the bar). The ship rests on stat level and prop accuracy, not on a points gain.
- **Weaker call, tight ends:** better MSE in 3 of 4 seasons (2022 worse), EVERY-START-TE on the bar's limit, and 2026 weeks 3-7 START TE
  receiving yards already run 8% over the board. Watch it; the undo is removing the flag.
- **Housekeeping:** the seven temporary screening flags (`v2_rb_capacity_relief_e40/50/70/80`, `v2_te_capacity_relief_e60/75/90`,
  `CAPACITY_RELIEF_SCREEN`, `_screen_elasticity`) are removed; they live in commit 7aedc76 if a screen needs re-running. Tests:
  `test_rb_capacity_relief.py` and `test_te_capacity_relief.py` now assert the flags ship and the constants. Not pushed.

### 2026-11-03 - Retired 34 off flags (code removal; no projection changes)

User: "work down the 34 flags... don't totally get rid of them... it's good to know what we've done before so we don't waste time and
energy on trying things that have already failed." The rejected / superseded / hook groups of `docs/mechanism_audit_2026-11-02.md`
section 2 were removed from `data/weekly_projections.py`, `data/pass_capacity_allocator.py`, `data/rb_role_allocator.py`,
`data/rb_carry_budget.py`, `data/qb_volume_blend.py` and `data/loaders.py`: `MODEL_FEATURES` 139 -> 105, `DEFAULT_FEATURES` stays 84.

- **The record:** `docs/retired_flags.md` - one row per flag with an evidence class (23 failed, 7 inconclusive, 2 hook, 1 superseded, 1
  untested), what it did, the numbers behind the verdict and the removing commit; the original registry comments verbatim. Eleven
  commits (f4bab1f .. 011dbe0), each revertable; the same eleven as patch files in `archive/retired_flags/patches/`; tag
  `retire-flags-base` is the last commit with all 34 live. Their sweep scripts and tests went with them (they are in the patches).
- **Retired is not ruled out.** `v2_new_team_starter_restoration` was never backtested (queued 2026-09-07, no result written down) and needs
  a real test before the 2027 opener. `v2_qb_style_blend_k80` looked good offline and failed the full harness. The page says which is which.
- **Kept on purpose:** `data/coaching_changes.py` (cohort labels, per-team prior-games function), `blend_defense_prior`'s per-team Series
  support, `QB_PASSING_TD_K` (the shipped `v2_qb_td_blend` uses it), the backup-TE bands and `backup_te_activity_multiplier` (the shipped
  `v2_backup_te_discount` reads them), `RB_GAME_SCRIPT_RUSH`, `game_env` (the legacy bundle flag) and the `chart_deprioritized` rule.
- **Verification:** the original code (`retire-flags-base`, rebuilt as reference modules) against the final code on 15 default-feature
  scenarios built back to back - historical 2022-2025 weeks 1, 2, 3, 5, 6, 9, 12 and 15, a 2025 week 1 with the Ourlads charts, and live
  2026 weeks 1, 2, 5 and 9 - every board column and every explanation payload identical (`.sweeps/board_identity.py`). Each commit was
  also checked alone (tests, pyflakes against the pre-retirement baseline, identity on the scenarios its code can reach). A live scenario
  differed once by 2-3 rows between a morning baseline and later builds: the live odds moved - the original code differed from itself
  ten minutes later, and built back to back with the final code it was identical. Compare live scenarios only as back-to-back pairs.
- **Not done:** the 5 flags retired by `v2_points_from_stat_line` (season anchor, its refit, expected-points luck, its TE refit, QB luck),
  the 5 ablation arms and the 7 legacy names still have branches; they need their own pass and the user's say-so.

### 2026-11-03 - SHIPPED: `v2_stat_recal_gate_ramp` (DEFAULT_FEATURES = 85; backlog M19)

User: "recalibration to smooth the ramp". The own-history stat recal gave a row with gate points >= 3.0 (`STAT_RECAL_MIN_POINTS`, the chain's
Model Proj Pts at the recal step) its whole move and a row under 3.0 none, and the move is large for a bench row: on the 2.5-3.0 band the
board's points were 2.40 and the recal would give 3.15. Now, weeks 3-17, a row with gate points from `STAT_RECAL_RAMP_START` (2.0) up to
the floor takes the share (points - 2.0) / (3.0 - 2.0) of the move: stat = board + w x (recal - board). Weeks 1-2 keep their hard floor.

- **Screen** (offline, `.sweeps/ramp_screen.txt`, `.sweeps/ramp_points.txt`): deep-audit panel, weeks 3-17, 2021-2026, the recal run with its
  floor at 0 so every otherwise-eligible row has its full value, blended at five start points (2.5 / 2.0 / 1.5 / 1.0 / 0.5), scored on
  the rows inside each ramp. Points = the stat line scored (what pfs ships). On rows that played: stat MSE -2.3% to -3.6% averaged over
  the 11 position-stats (every position, every season), points RMSE -0.7% to -1.1%. On every-game rows (no box score = 0): points RMSE
  +0.06% to +0.26% (noise) with the bias +0.23 -> about 0 (2.0: -0.05; 1.5 and below overshoot to -0.11); at the stat level WR targets /
  receptions are 2-4% worse there while yards and rushing are better, which nets out in points.
- **The pick (2.0)** was made after seeing five start points: it is the smallest ramp that improves played rows in 6 of 6 seasons, leaves
  the every-game points RMSE flat and the every-game bias closest to 0. 2.5 fails (2023, 2025, 2026 played rows get worse); 1.5, 1.0 and 0.5
  gain a hair more on played rows (-0.95 / -0.97 / -1.12%) but extend into players who mostly do not play. The differences among 1.5-2.0 are
  inside the noise; this is a continuity fix with a small, consistent accuracy gain, not a new edge.
- **Not harnessed.** START pools cannot move: their rows sit far above the floor (real boards, 2023 w3, 2024 w12, 2025 w6: 3.6%-6.4% of
  rows changed, all RB/WR/TE with points 1.3-3.0 before, none of the 186-233 rows at 4+ points; changed rows gain +0.3 to +0.4 points on
  average, max +1.5). The only scope it can move is EVERY-* (below START), which the points screen above stands in for.
- **Side effect to know:** a moved bench row now carries `_pre_recal_<stat>` and takes the recal-curve median (`MEDIAN_CURVES_RECAL`) even
  when it moved only part of the way; the prop engine reads the same column. Both are small for rows this far down.
- Registered in `POST_CALIBRATION_FEATURES`. Undo: remove the flag.

### 2026-11-03 - Retired 15 more off flags (wave 2; code removal, no projection changes)

User: "work through the other dead flags with the same rules as before... things still being worked through stay, don't get rid of
anything entirely and we need to be sure we keep the evidence and idea of what happened with those flags." `MODEL_FEATURES` 106 -> 91,
`DEFAULT_FEATURES` stays 85; the six flags still off are the three harness switches (`v2_historical_injury_replay`, `_reserve_replay`,
`v2_historical_ourlads`) and three ablation instruments (`v2_no_history_exclusions`, `v2_no_td_matchup`, `v2_no_pace`), kept on purpose.

- **Record:** `docs/retired_flags.md`, "Wave 2": per flag the evidence class (9 superseded, 3 failed, 3 hook), what it did, the numbers, the
  removing commit and the original registry note; six more patch files in `archive/retired_flags/patches/`; tag `retire-flags-wave2-base`.
- **Five were shipped and worked** (season anchor, `v2_anchor_s_refit`, expected-points luck, `v2_luck_te_refit`, `v2_luck_qb`): retired
  2026-11-02 because the stat recal plus `v2_points_from_stat_line` replace the weeks 3-17 total (the `lean` arm tied). Their code did NOT go
  to a patch: it moved verbatim to `data/retired_points_steps.py` (tested in `tests/test_retired_points_steps.py`, re-exported from
  `data.weekly_projections` because about a dozen calibration scripts import the names). If the total ever goes back to a calibration line,
  bring these back first.
- **Legacy names:** `volume_efficiency` (+0.051 MAE, rejected), `game_env` (+0.012 MAE as a bundle; `VENUE_MULT` and the flat multiplier
  removed, the per-stat implied-total channel untouched), `role_matchup` and `teammate_vacancy` (superseded by `v2_continuous_roles` and
  `v2_vacancy`), and three names that never had code (`redzone_tds`, `role_trend`, `volume_faced`).
- **Also retired:** `v2_xtd_missing_prior_share` (the plain fix failed weeks 1-2; the overall variant ships) and `v2_td_matchup_audit` /
  `v2_td_matchup_pass_rec_off` (two finished arms of the 2026-10-24 run; half strength won by the pre-set rule).
- **Kept:** the harness switches are needed by every backtest; the three ablation instruments are how a shipped, unflagged piece (the
  partial-game filter, the TD matchup, the pace multiplier) gets re-checked for whether it earns its place. Flagged to the user: wave 1
  retired `v2_new_team_starter_restoration` although it was never backtested - restorable from patch 05.
- **Verification:** the wave-2 starting point against the code after the first four commits, built back to back on 15 scenarios (historical
  2022-2025 weeks 1, 2, 3, 5, 6, 9, 12, 15, a 2025 week 1 with the Ourlads charts, live 2026 weeks 1, 2, 5, 9): every board column and every
  explanation payload identical, ignoring only the `efficiency_*` keys removed from the payload on purpose; the last commit on three
  scenarios. `.sweeps/check_script_imports.py` confirms every `from data.<module> import name` in scripts, tests, ui and data resolves, and a
  sweep for quoted `v2_` names found no stale condition (wave 1 had left one in the environment-loading condition; it was cleaned here).

### 2026-11-10 - Data fixes: the track record dropped every board since 2026-11-01; a cut-off props snapshot crashed the prop record (not model flags)

Found by the whole-model audit (`docs/audit_leads_2026-11-10.md`, D0 and D2). No projection changes.

- **D0.** `data/ledger_scorecard.infer_scoring` reads a ledger file's scoring mode by scoring its stat line against
  'Raw Model Proj Pts'. Since `v2_stat_recal_own_history` (2026-11-01) the stat columns are re-predicted after the raw points,
  so the shipped line missed by 0.31 pts on average (limit 0.05), every file from 2026-11-01 16:50 UTC on read as unknown, and
  `load_scored_ledger` dropped it: the Track Record page and every script that scores the ledger stopped at week 8, and week 8
  was scored from the 10-31 board. Fix: score the `_pre_recal_<stat>` columns where the file has them (error 0.011); new
  ledger files store a 'scoring' column (`record_board(..., scoring=)`), read first; a file that still matches no mode is scored
  as the majority mode and counted in `info['unknown_scoring']` (shown on the Track Record page). All 42 files now read Full PPR;
  week 9 is in the record (321 pre-kickoff player-weeks with a box score), week 8 takes the 11-01 16:50 board for 256 of 299.
  Start-worthy, paired: week 8 model 7.73 / market 7.58; week 9 model 7.06 / market 6.75; weeks 3-9 model 7.34 / market 7.11.
- **D2.** `external_data/props_archive/2026_wk09_20261103T001625Z.json` is cut off mid-write and crashed
  `scripts/eval_posted_line_record.load_archive` (used by `scripts/prop_scorecard.py`). Readers now skip and name an
  unreadable snapshot; `data/odds_weekly._archive_snapshot` writes a temp file and moves it into place. The bad file is kept.
- Tests: `tests/test_ledger_scorecard.py` (+3), `tests/test_prediction_ledger.py` (+1), `tests/test_props_archive_reader.py`
  (new). Full suite 1044 passed.

### 2026-11-11 - Data leads D1, D3, D4, D5 (no projection changes, no flags)

From the whole-model audit (`docs/audit_leads_2026-11-10.md`).

- **D1, the ledger saves what a bet decision needs.** `build_ledger_frame` / `record_board` now store, per prop stat: `Median <stat>`
  (`attach_medians`); the sharpest posted line and its book (`Line <stat>`, `Line Book <stat>`, book order
  `data.odds_projections.LINE_BOOKS`, moved there from `ui/games_view.py`); the sharpest priced line with both prices and the
  book's no-vig P(over) (`Priced Line`, `Priced Book`, `Over Price`, `Under Price`, `Book P Over`); and the model's P(over) at
  that line from the installed engines (`Model P Over <stat>`, `data.prop_probability.prop_probabilities`, with the history the
  Rankings tab now passes). New columns only; each part is wrapped so a failure never blocks the write; old files read as before.
  Checked on the week-10 board with the 11-11 04:35 snapshot: the ledger's P(over) equals the prop scorecard's own call on the same
  rows (max difference 0.0). The shrunk P(over), the tier and the flags wait on B2/B8, which define them.
- **D3, the end-of-season routine.** `scripts/end_of_season.py --year YEAR` checks the season reaches week 17 and prints the plan;
  `--run` does the scripted part in order (deep audit all stages, engine refit, back up the engines, install, re-install the
  "mean": "board" engines, the season's prop record), logs to `.sweeps/end_of_season_<YEAR>.log`, stops at the first failure.
  Heavy: launch it detached through `.sweeps/wait_then_run.ps1`. The hand steps (A10, B2/B8, week-1 M20/M21/A4, the watch items,
  D4) and the year-specific code to roll forward are printed with the plan.
- **D4, weekly PFF archive.** `scripts/pff_weekly_coverage.py` reads each `pff_imports/<year>/weekly/<n>` folder's real week from
  its receiving yards against the box scores (`data.pff_alignment.detect_export_week`: ~99-100% of players match the week the export
  covers, ~5% any other week), falls back to bye teams, and checks the manifest. 2024 and 2025: all 18 weeks complete and correctly
  labelled. 2026: folder 4 holds week 2 (a second copy of folder 2; week 4 is on disk nowhere), folder 9 is empty and folder 10
  holds week 9, so the week-10 board read no week-9 alignment data and weeks 5+ have read week 2 twice; the manifest misses 5, 7
  and 8. Cause of the folder-10 case: the upload box defaulted to the board's (upcoming) week. Fixes: the default is now the last
  played week, and saving is held (with a "save anyway" override) when the summary's yards match a different week. The PFF files
  were fixed later the same day with the user's OK: folder 10 moved to 9 (folder 9 was empty), folder 4 (byte-identical
  to folder 2, saved 10-05) moved to `pff_imports/2026/weekly_set_aside/`, the manifest rewritten to rows 1-3 and 5-9 (dates from the
  files, schema checked; old copy `.sweeps/pff_2026_weekly_manifest_before_fix_20261111.csv`). The user re-exported week 4 the
  same day (verified by its yards; manifest row added): 2026 weeks 1-9 are complete. 2022/2023 sit in a legacy `Weekly Data` layout the loader does not read. Gate: two full
  weekly seasons of the three needed to retry N2 / N5 / C1 / C1b; 2026 makes three once week 4 is re-exported and the folders fixed.
- **D5, role-state change point (study, stopped).** `scripts/eval_role_changepoint.py`: the default board (harness `base`,
  2022-2025 weeks 3-17) against box-score snap share, RB/WR/TE who played with 2+ earlier games for the team. A single best-split
  change point (penalty and minimum segment tuned on 2022-23) against the model's Expected Snap Share, held out on 2024-25, MAE in
  snap-share points: model 12.35, change point 12.17, model replaced by the post-split mean where a change is found 12.31 (paired
  -0.04, SE 0.06), last-three mean 12.00. The change point beats neither the model, once combined with it, nor plain recency, and
  the recency gain is the one `v2_share_recency` already showed (share error down, points not following; `docs/retired_flags.md`).
  Stopped per the lead's own rule.
- Tests: `tests/test_prediction_ledger.py` (+2), `tests/test_ledger_scorecard.py` (+1, the D1 round trip), `tests/test_pff_export_week.py`
  (new, 2).

### 2026-11-11 - B3: the prop record at the real price and against blind baselines (no projection changes)

From the whole-model audit (`docs/audit_leads_2026-11-10.md`, B3). The record graded every bet at -110 on the sharpest book's
line, which hid the blind under, the price lean and the softer book.

- **Code.** `data/prop_record.py` holds the record (archive reader, lines as of a time, scoring, tables), shared by
  `scripts/prop_scorecard.py` and a new props section on the Track Record page. One row per (player-week, stat, book) with both
  prices; a 'sharpest' flag marks the line the record has always used. `scripts/eval_posted_line_record.py` keeps `load_archive`
  under its old name (used by `scripts/deep_audit.py`).
- **Bar met.** On the sharpest-book view the new code reproduces the old output exactly: the same 7,639 line-results (weeks 3-9),
  identical line, book price, P(over) and result on every row, and identical Brier, calibration and bet tables. Underdog never
  appears: its full-game lines are all shaded and not scorable, as in the app.
- **Read (at board, weeks 3-9; at close is within a point).**
  - All stats, every line: blind under hits 51.9% (-2.6% ROI at the posted price); the model's side 50.5% (-4.1%); the model at
    5%+ edges 51.2% (-2.7%). The model adds nothing over the blind under (lift -1.4% ROI).
  - Receiving yards is the one stat with a real lift: 5%+ edges 53.2% (+1.3% ROI) against the best blind -3.3% (lift +3.4%);
    receptions at 5%+ 53.1% (+0.6%).
  - Rushing yards: blind under 56.8% (+7.7% ROI); the model's 5%+ side 51.1% (-3.3%). Carries: blind under +1.4%, model -8.4%.
    Passing stats: the model's side loses 10-20% ROI at 5%+ on ~65-117 bets each.
  - By book (5%+ against each book's own price): DraftKings 52.2% (-1.3%), Pinnacle 50.8% (-3.3%).
  - By side (5%+): model overs 49.2% (-5.4%), unders 52.2% (-1.3%).
  - The best shrink per stat was already in the summary (receiving yards 0.20, receptions 0.26, rushing yards 0.16, passing
    yards and attempts 0.0).
- These are inputs to B2 (a bettable tier) and B8 (no-bet rules), not changes: nothing moves a projection, and the blind
  baselines select nothing on their own.
- Tests: `tests/test_prop_record.py` (new, 4); `tests/test_props_archive_reader.py` now patches the module.

### 2026-11-11 - B2: prop tiers v0 in place of gap % as the bet read (no projection changes)

From the whole-model audit (`docs/audit_leads_2026-11-10.md`, B2). Definitions and bar fixed before scoring in
`.sweeps/prop_tiers_v0_bar.md`.

- **Rules (`data/prop_tiers.py`).** On the sharpest priced line, with the model's raw P(over) p and the book's no-vig q: No bet =
  passing yards / attempts / completions / TDs, interceptions, carries, or |p - q| > 0.25; A = receiving yards, receptions or a
  rushing-yards under, the model on the side the price leans to (q > 0.5 = over), gap 0.03-0.25; B = the same against the lean;
  Track = the rest. The shrunk P(over) (per stat, fit on earlier weeks only) and EV at the price are reported, not used to tier.
- **Forward only.** The rules were chosen from what weeks 3-8 showed, so the status counts only boards from 2026 week 10 on
  (`FORWARD_FROM`); a tier reads "bettable" only with 300+ such bets and ROI at the price with a 90% lower bound above 0, else
  "tracking". Weeks 3-9 are in-sample background: A 738 bets, 57.6% hit, +1.3% ROI at the price (90% low -4.0%; with the lean
  means the shorter price); B 1,174, 51.8%, +3.1% (-1.7%); Track 662, 45.8%, -13.0%; No bet 1,243, 47.7%, -9.2%. Closing-line
  value barely registers: about 3% of lines moved either way between the board and the close.
- **Display.** One TIER column on the game view's priced-props table, tiered rows first (A, B, Track, No bet, then the old
  largest-gap order), a header tooltip; the phone export, every board and every other column are unchanged, and a board without
  a market pull shows the table exactly as before. The Track Record props section gains the tier record (forward and in-sample).
- **Ledger.** New ledger files store 'Tier <stat>' beside the D1 columns. B8 row flags do not exist yet (v0 has none).
- Tests: `tests/test_prop_tiers.py` (new, 5); `tests/test_prediction_ledger.py` checks the stored tier.


### 2026-11-11 - B4, B5, B6, B10, C1 and the first offline studies A1, A2/A3, A6 (no projection changes, no flags)

From the whole-model audit (`docs/audit_leads_2026-11-10.md`). Nothing here moves a projection; the market selects and prices
bets only (the no-blend rule).

- **Line shift (`data/line_shift.py`).** A book's no-vig P(over) at one line is moved to another by centring the stat's empirical
  shape (`data/prop_probability.py` ratio tables) so P(over the book's line) matches, then reading it at the other line. Checked on
  PrizePicks demon and goblin lines (lines far from the sharp one): fair 0.219 vs hit 0.209 (3,774), 0.666 vs 0.669 (3,402).
- **B6 closing-line value.** Per tier bet: line value (points the same book's close moved toward the side) and price value (the
  sharpest book's closing fair chance of the side at the bet's line minus 1 / the price paid). Scorecard section 7 and "Vs close
  %" on Track Record. Weeks 3-9 read -2.8% on every tier: the vig, since board and close came from the same hand pull. The ledger
  files are the bet log. Scheduled pulls (`scripts/pull_props.py`, `scripts/schedule_tasks.ps1`) give a real open and close from
  week 10; PrizePicks and Underdog still come from the saved files, now stamped with the file's own time (`saved_at` in the
  snapshot status; `data/prop_record.load_archive` uses it).
- **B4 line shopping.** FanDuel joins the free weekly pull (event pages, about 3 calls a game). `data/line_shopping.py` gives the
  best price per side across priced books. `data/odds_api_props.py` spends The Odds API conservatively (3 markets, 1 region,
  cost checked on the free events call, one pull per 20 h, 100 credits kept) into its own folder so `v2_ps_line_routing` never
  reads it.
- **B10 pre-kickoff refresh.** `scripts/refresh_pre_kickoff.py` builds the board by the app's own call, records it to the
  ledger, and writes what moved since the week's previous board; scheduled 75 minutes before each window, skipped when a heavy
  job runs or free memory is under 4 GB. Week 10 live run: 130 s.
- **B5 pick'em legs.** `data/pickem.py`, payouts in `data/pickem_payouts.json`. Paired with the sharp price of their own time,
  flagged legs do not clear break-even (PrizePicks standard 54.8% on 454 against 54.7%); nothing surfaces.
- **C1 PROPS view.** `ui/props_view.py`, a third tab (not the default): the ledger's pricing per prop, the side, the shrunk P,
  fair odds, best price with EV, tier and its forward record, line move. Sorted by tier then EV; Track and No bet hidden by default.
- **A1 practice status and Questionable timing** (`scripts/study_practice_status.py`, `scripts/study_questionable_timing.py`,
  `scripts/screen_questionable_cells.py`). User rule: a Questionable player is assumed to play (Availability stays 1.0), so only
  production when he plays is read. Splits by final practice status, new vs ongoing listing, weeks in a row listed, injury type
  and (2026) the Wed-Thu-Fri pattern look different in-sample (ongoing and leg injuries lower) but none beats one factor per
  position held out by season. One factor per position: RB 0.93 better in 4 of 5 seasons on points (carries and rushing yards
  3 of 5); WR right with the shipped cut; TE, QB no. Candidate `v2_questionable_rb`, not built. FantasyPros injury pulls now
  archive the full records (`external_data/fantasypros_injury_archive`; the daily practice report exists for the current season
  only), backfilled for 2026 weeks 1-9.
- **A1 follow-up: the WR cut and the RB shortfall** (`scripts/study_questionable_wr_rb.py`). WR 0.83 holds: the name-only report
  join of the original fit moves it by 0.006, the model's own tag gives 0.835, a refit on today's model reads 0.86 (interval
  0.80-0.91, mostly because the pre-cut projection is 3% lower now) and held out by season 0.83 beats the refit and a split by
  projection level. WR stat factors: no change worth making. RB Questionable shortfall (0.92 points) is volume: carries 0.91 and
  snap share 0.92 of expected, yards per carry and the receiving line about 1; early exits double (7.9% vs 3.9%) and are about a
  fifth of it; the next game is missed barely more often (11.4% vs 10.0%). A cut on the rushing line beats no cut held out by
  season (points -1.2 MSE, 4-5 of 5 seasons). Built as candidate `v2_questionable_rb` (off): carries x0.927, rushing yards
  x0.892, rushing TDs x0.894 on Questionable backs projected to play, weeks 3-17, the line scored; availability unchanged.
  Harness 2022-2025 (bar in `.sweeps/questionable_rb_bar.md`): the 203 moved played rows RMSE -0.065 (points 4 of 4 seasons),
  carries bias +0.87 -> +0.15, START-RB -0.005, EVERY-START-RB -0.027, START-ALL -0.001, EVERY-ALL -0.004; other positions 0.
  `tests/test_questionable_rb.py`.
- **A2/A3 personnel** (`scripts/audit_personnel.py`): the missing share of a defense's secondary / front / linebackers or an
  offence's line explains at most 0.09% of a stat's MSE held out by season. Null.
- **A6 level check:** scorecard section 8; re-read after week 12.
- **Fix.** Track Record's cached record and scored ledger took their cache-key arguments with a leading underscore, which
  st.cache_data does not hash: a new board or snapshot showed only after the hour's TTL. Renamed.
- Tests: `tests/test_line_tools.py` (12), `tests/test_props_view.py` (3).

### 2026-11-11 - SHIPPED: `v2_questionable_rb` (DEFAULT_FEATURES = 86; audit A1 follow-up)

User: "build and run", then after the pass "push it". A back the injury feed lists as Questionable and who is projected to play
is still counted as playing (Availability unchanged); his rushing line is cut (`QUESTIONABLE_RB_STAT_FACTORS`: carries 0.927,
rushing yards 0.892, rushing TDs 0.894) and the total is that line scored (`v2_points_from_stat_line`). Receiving untouched.
Weeks 3-17. Shares the WR cut's eligibility (`_questionable_eligible`, `questionable_rows`) and `apply_questionable_stat_cut`.
- Evidence: `scripts/study_questionable_wr_rb.py` (the shortfall is volume: carries 0.91, snap share 0.92 of expected; yards per
  carry and the receiving line about 1; early exits about a fifth of it; no real re-injury effect).
- Harness v2 2022-2025 weeks 3-17 (bar set before the run, `.sweeps/questionable_rb_bar.md`): 203 moved played rows RMSE -0.065,
  points better in 4 of 4 seasons, carries bias +0.87 -> +0.15; START-RB -0.005, EVERY-START-RB -0.027 (CI below 0), START-ALL
  -0.001, EVERY-ALL -0.004 (CI below 0); QB / WR / TE 0.000. The factors are fit on the same seasons (in-sample).
- Live check: a week-10 build with one back injected as Questionable (in memory) moved only that row: carries 19.8 -> 18.4,
  rushing yards 89.7 -> 80.0, receptions unchanged, points 19.8 -> 18.5. No back is Questionable on the real week-10 feed yet.
- Popup wording: the Questionable note says a back gets fewer carries. Tests: `tests/test_questionable_rb.py` (5). Undo: remove
  the flag from DEFAULT_FEATURES.

### 2026-11-16 - Receiver role drift: alignment recency, WR and TE route rise SHIPPED (DEFAULT_FEATURES = 89)
User: a recency weight or detection for a receiver's role change, snaps and above all alignment (slot / wide / in line).
Study `scripts/study_role_alignment_drift.py` -> `.sweeps/study_role_alignment_drift.txt` (2024-2026 WR / TE who played; the
seasons with PFF weekly exports; route participation = routes / team dropbacks):
- Alignment: no consistent miss after a slot / wide / in-line move, any window, any season. The board's mix follows well enough.
- Route participation: the targets miss rises 0.3-0.6 targets from the bottom to the top quintile of the recent move every
  season, but always-on ratios gain at most 0.4% targets MSE and little on points. Drops: no lag (worse when acted on).
- A move in the latest game (rise of 0.15+ for TE, 0.20+ for WR) showed the clearest lag: those rows beat the board every season.
Round one (`.sweeps/alignment_recency_bar.md`, `.sweeps/te_route_rise_bar.md`): alignment decay 0.85 / 0.70 inert; route rise
at exponent 0.35 (TE) / 0.30 (WR) passed 2024-2025 and failed the 2026 weeks 3-10 rebuild (START-TE +0.025, START-WR +0.011).
Round two (`.sweeps/role_drift_v2_bar.md`; user: find the best decay and keep it as a push, keep chasing 2026, weight 2026 a
little less):
- `v2_alignment_recency`: decay chosen by next-game alignment-share error, WR 0.80 / TE 0.85 (flat 0.80-0.90). Harness: a push
  (START-WR -0.000 / -0.002, START-TE +0.001 / +0.002 for 2024-2025 / 2026, the rest within 0.001). A WR-only run gave identical
  numbers: the TE cost is WR mix changes moving a few TE rows 0.1-0.2 through team targets.
- `v2_wr_route_rise` (0.20+, exponent 0.15, refit on the miss relative to the WR pool): passes every line. START-WR -0.005 /
  +0.001, EVERY-WR -0.004 / +0.002, moved rows better 3 of 3 seasons (-0.068 / -0.073 / -0.001).
- `v2_te_route_rise` (0.15+, exponent 0.20): 2024-2025 START-TE -0.017, EVERY-TE -0.006; 2026 START-TE +0.007 (limit +0.010),
  EVERY-TE +0.005 (limit +0.003): fails one line. Pooled START-TE -0.012, moved rows 2 of 3.
Why 2026 read worse: the WR rule's gain sits in weeks 11-17 (pool-relative +1.67 / +1.38 in 2024 / 2025; weeks 3-10 a wash every
season), and the 2026 rebuild has weeks 3-10 only. The 2026 TE moved rows (+0.03 miss, n 46, SE 0.66) are within noise of
2024-2025 (+0.99), z = -1.1.
SHIPPED all three (user: "Alignment recency push .8 and .85. Wr route rise push 0.15. Te rout rise, push 0.2"), valuing the
smaller 2026 sample less for the TE arm's one missed line. Route rise reads the PFF weekly receiving export; the staleness guard
keeps it off for a team until that team's latest game is in the export (uploads land Tuesdays). Re-check both route arms on a
2026 rebuild once weeks 11+ exist.

### 2026-11-23 - SHIPPED: `v2_recal_pass_snap_trend` in place of the WR and TE route rises (DEFAULT_FEATURES = 88)
User: start accuracy ideas 1 (route-based targets) and 2 (route trend as a continuous signal) from
`docs/accuracy_ideas_2026-11-23.md`; keep the other eight in that doc's status ledger. Bar and result
`.sweeps/pass_snap_trend_bar.md`; scripts `.sweeps/accuracy_ideas_2026-11-23/`.
- The two ideas are one input. Idea 1's first read cancelled to targets per team dropback (his pass snaps over team dropbacks
  times his targets over his pass snaps), which the recal's season-to-date term already carries. Routes add something only as a
  change: his pass-snap share in his latest game over his earlier games for the team, minus 1 (clipped -0.8..1.5; 0 with fewer
  than 2 earlier games or when he missed the team's latest game).
- Source `data/pass_snaps.py`: pass-play snaps (on the field for a dropback), nflverse participation for 2016-2025 (cached in
  data/cache/pass_snaps_{year}.parquet), the PFF weekly exports' `pass_plays` for 2026. 2024-2025 per player-game share
  correlation 0.98, PFF about 7% higher; the ratio cancels a level offset (same-player trend ratios correlate 0.92-0.94).
- Form: the recal's WR / TE / RB targets, receptions and receiving yards add c x r x season-to-date stat, c fit on what the
  shipped recal leaves (2021-2025 panel), one weight for weeks 8-17 and one for weeks 3-7 (the gain sits in weeks 8-17 in every
  season; weeks 3-7 are a wash). Held out by season against the recal plus the route rises: WR/TE/RB points MSE -0.34% (5 of 5),
  START -0.15% (3 of 5); 2026 weeks 3-7 +0.16% / +0.03%.
- Harness v2, arm = the route rises off and the trend on, against the 89-flag default with the injury and reserve replay.
  2022-2025 weeks 3-17: START-ALL -0.006 (CI [-0.012, -0.001], every season better), START-WR / TE / RB -0.007 / -0.008 /
  -0.009, EVERY-WR / TE / RB -0.011 / -0.006 / -0.008, QB unmoved, SHIP-ELIGIBLE. Moved played rows -0.018 (CI [-0.025, -0.010],
  4 of 4 seasons; the falls carry most of it). 2026 weeks 3-10: START-ALL +0.0026 (bar +0.003), START-WR +0.009, EVERY-WR
  +0.007 (bar +0.010), INCONCLUSIVE; weeks 3-7 +0.004, weeks 8-10 -0.001. The weights are in-sample for 2022-2025.
SHIPPED (user: "Yes, ship it"): `v2_recal_pass_snap_trend` in DEFAULT_FEATURES and POST_CALIBRATION_FEATURES; `v2_wr_route_rise`
and `v2_te_route_rise` out of both and kept as off flags. Live 2026 week 12 and 13 boards, old and new sets back to back: identical
(the trend, like the route rises, waits on the PFF weekly export for the team's latest game; exports stop at week 9). Re-check
on a 2026 rebuild once weeks 11+ exist. Known gaps: PFF name suffixes (Sr. / Jr.) and midseason trades miss the join (about 3%
of 2026 rows); a player who left his latest game early comes down (priced in on average by the fit).

### 2026-11-24 - SHIPPED: `v2_receiving_yards_coherence` (DEFAULT_FEATURES = 89)
User: try idea 4 of `docs/accuracy_ideas_2026-11-23.md` (QB and pass-catcher passing yards made to agree) only if it is a
significant improvement. Bar and result `.sweeps/receiving_coherence_bar.md`; scripts `.sweeps/accuracy_ideas_2026-11-23/`
(`qb_coherence_v2.py`, `smoke_coherence.py`, `live_check_coherence.py`).
- Re-measured on the harness base boards (DEFAULT 88). Moving the QB's passing yards toward his receivers' sum, the first read's
  form, now fits at weight 0: the game-script recal (2026-11-01) took it. The other direction holds: the recal moves a QB's yards
  with the game script but never his receivers'. Held out by season, RB / WR / TE receiving yards 25-30% of the way toward the
  board QB1's line cut receiving-yard MSE 0.05-0.54% (5 of 5); down-moved and up-moved team-weeks both improve.
- The rule, weeks 3-17 (with `v2_points_from_stat_line`), the last stat-line step before the line is scored: each team's
  receiving yards x ((1 - 0.25) x total + 0.25 x QB1 / 0.956) / total, total = availability-weighted RB / WR / TE receiving yards,
  QB1 = most projected passing attempts. One factor per team (shares unchanged); yards only; the QB line never moves. Weight and
  K fit pooled on 2022-2025.
- Harness v2 against DEFAULT 88 with the injury and reserve replay. 2022-2025 weeks 3-17: START-ALL -0.006 [-0.011, -0.003],
  START-WR / TE / RB -0.010 / -0.013 / -0.003, EVERY-ALL -0.004, QB unmoved; by season -0.0006 / -0.0022 / -0.0116 / -0.0115.
  Moved played rows -0.013 [-0.020, -0.007], every position and both directions. 2026 weeks 3-10 START-ALL -0.003 [-0.014,
  +0.005]. The bar was moved from -0.005 to -0.003 by the user before any result existed; the run clears both.
- A team the board projects no QB for (36 harness team-weeks, mostly a starter ruled out with no backup line) gets its receivers
  cut about 25%. There it helped: 397 played receivers, RMSE 5.437 -> 5.358 (mean 5.68 -> 5.17, actual 5.20).
SHIPPED (user: "Yes, ship it"): in DEFAULT_FEATURES and POST_CALIBRATION_FEATURES. Live 2026 weeks 12 and 13, old and new sets
back to back: only `receiving_yards`, `Model Proj Pts` and `Calibrated Model Proj Pts` change, RB / WR / TE rows only (week 12
172 rows, -1.6 to +0.2, LV the -1.6 with no QB line; week 13 130 rows, -0.4 to +0.1). The first live build crashed on the live
board's Categorical Team column (the historical boards' is plain text); fixed and tested before the ship.

### 2026-11-24 - Accuracy idea 9 (man/zone matchups on free data): no signal in seven seasons, closed
User: "I like idea 9. Go ahead with that." It retries audit C1b (closed 2026-10-21 for lack of seasons). Gate and result
`.sweeps/manzone/first_read_bar.md`; scripts `.sweeps/manzone/`. Offline, no model change.
- Data: nflverse participation's `defense_man_zone_type` covers 99.5%+ of regular-season targets in 2018-2025 (2016-2017
  empty; 2026 not covered), joined to play-by-play targets.
- Read, held out by season 2019-2025 weeks 3-17, WR and TE: his man and zone yards per target (and his share of the team's
  targets on man and zone plays), each shrunk toward his overall rate, weighted by the opponent's man rate to date against
  the league rate. Pooled MSE change: yards TE +0.033% / WR +0.009%, targets TE +0.018% / WR +0.030%; better in 2-4 of 7
  seasons (gate -0.5%, 6 of 7). Every fold chose the heaviest shrinkage; the in-game oracle stays under 0.5%.
- Why: the man-minus-zone split does not persist (year-to-year r +0.07 WR, 355 pairs; -0.05 TE, 78 pairs), while defenses'
  man rates do differ (0.14-0.70, r 0.37). CLOSED; nothing built. The shipped PFF TE scheme matchup is unchanged (C1b: weaker
  settings were worse on 2024-2025).

### 2026-12-01 - Accuracy idea 10 (where the market disagrees) and SHIPPED: `v2_qb1_override_yields_to_newer_start` (DEFAULT_FEATURES = 90)
User: "Go with number 10...identify where the market disagrees with us and explain the results". Write-up and scripts in
`.sweeps/market_gap/` (`findings.md`). The market is a benchmark only.
- 2026 weeks 3-12, last pre-kickoff ledger board, START pool, 1,369 rows: market RMSE 7.03 against ours 7.34.
  - Where we differed, the result landed 0.93 [0.75, 1.08] of the way to the market.
  - 14 rows where the board had a playing player at 0 were 45% of the market's edge: 10 QB starts and 4 Out or zeroed WRs.
  - Without them the market still leads, 7.04 against 7.21. It is right on the within-team receiving split, on volume
    stats, on large gaps, on players with 0-1 games and on Questionable WRs.
  - It is no better on TDs, rushing yards, snap-drop cuts, rookies or returning players.
- The QB starts came from stale manual overrides, which always beat the latest-start rule:
  - BAL kept Fagnano while Brissett started.
  - LV kept Cousins after he left, with no LV QB volume at all.
  - CLE kept Sanders while Watson started.
- `v2_qb1_override_yields_to_newer_start`: an override is set aside, with a warning, when a different QB made a full-snap start
  in the team's latest game while it was in force and its QB was not listed out (`qb1_returning_inputs`' out_by_week, read even
  before this week's report). An injured starter's override stays. The first version without that condition moved SEA week 12
  to Lock while Darnold came back and started. The depth-chart control does not apply it (no injury history there).
- Evidence (live-only, no historical overrides): weeks 10-13 rebuilt with and without the flag, back to back.
  - BAL weeks 11-12 -> Brissett, LV 11-12 -> Mendoza, CLE 12 -> Watson, each the actual starter. These zeroed rows were 20%
    of the market's START edge.
  - Week 13: CLE -> Watson, MIN -> Cousins.
  - SHIPPED 2026-12-01 (user: "add the QB1 rule").

### 2026-12-02 - OFF: the Questionable WR cut (`v2_questionable_workload`, `v2_questionable_stat_cut`; DEFAULT_FEATURES = 88)
User: "i think we should remove the cut and add a reinjury note". A Questionable WR is now projected as healthy; the board
shows his re-injury risk instead (`ui/games_view.py` `QUESTIONABLE_EARLY_EXIT`: Questionable WRs leave the game early 10.4%
of the time against 7.5% for an untagged WR; RBs 7.9% against 3.9%). Display only, no projection moves.
- Why: the cut's held-out gain came from the games where he was hurt again (those who left early produced 0.24 of their
  projection). In clean games the 0.83 cut was no better than no cut, and 2026 Questionable WRs produced 0.99 of the
  uncut projection (`.sweeps/market_gap/findings.md`, follow-ups 1 and 3).
- Cost, harness v2 removal (bar set beforehand, `.sweeps/questionable_wr_removal_bar.md`):
  - 2022-2025 weeks 3-17: START-ALL +0.009 and START-WR +0.022, both over the cap (+0.005 / +0.015). The user removed it
    anyway, on the rule that a Questionable player is assumed healthy.
  - 2026 weeks 3-10: START-ALL +0.000.
- What moves: each Questionable WR's points rise about x1.21 (the 0.83 cut undone). His teammates fall 0.1 point, because
  `v2_receiving_yards_coherence` keeps the team's receiving yards near what its QB1's passing line implies. Nothing else.
- `v2_questionable_rb` stays: an RB's Questionable shortfall is lost carries, not injury risk.

### 2026-12-03 - FIXED: Rams/Jaguars injury tags and silent-game identities (audit findings 1-2; data joins, no flag)
User: "Yes, fix 1-2" (`docs/whole_model_audit_2026-12-03.md`). Both are join bugs, fixed in place like D1/D7, not flags.
- **Team codes.** `availability_overrides._team_key` mapped only OAK/SD/STL, so the FantasyPros feed's LAR/JAC never matched
  the roster's LA/JAX: every Rams/Jaguars tag was ignored all season. It now uses `odds_sources.standardize_team`; a code it
  can't resolve ("FA") stays as written, since a blank team turns off `_match_one`'s team filter.
- **Silent-game identity.** A player with no box-score game this season has only a roster row (week NaN). `silent_game_rows`
  took identity from box-score rows only, so his silent games got no player ID: two identities on one team, and the injury
  matcher dropped his tag as ambiguous. It now falls back to the roster row (a box-score row still wins). A name match must
  be a RB/WR/TE/FB, so a namesake at another position can't lend his identity (2024 NYJ WR vs LB Brandon Smith).
- **A second effect of the identity fix.** Prior-season totals are keyed by `_identity_key`. A prior season made only of
  ID-less silent rows got a `name:` key and never matched the player's ID, so it was invisible. It now counts, like every
  other player's: 2026 PIT Brandon Smith (one silent 2025 game) 2.1 -> 1.0, CHI Stephen Carlson 0.2 -> 0.0.
- **Live week 13** (Full PPR, old vs new code back to back, `.sweeps/audit_2026-12-03/fix12_board_diff.log`): 46 rows move
  more than 0.05 or change status (LA 13, SF 12, PIT 7, the rest 3 or fewer). Now Out: Ferguson 4.7, Davis Allen 4.5,
  Kirk 1.2, Stribling, Tonges, Whittington, Whyle, Wiley. Kyren Williams shows Questionable and takes the carries step
  (13.2 -> 12.4). Rams receivers take the vacated volume (Parkinson, Atwell, X. Smith, Daniels about +1 each). Ignored
  availability tags: 47 -> 20, and the 20 left are defenders or players on no roster.
- **Backtests** (four historical weeks, keyed compare): 7-33 rows move per week, mostly depth players; on the 85 moved rows
  mean abs error 3.47 -> 3.38 against actual points (new closer on 45, old on 40). Harness deltas from before 2026-12-03
  compare only with their own base. Not harnessed: a join fix, not a model change.
- Tests: 3 new (team codes, an unresolvable code, silent-row identity); each fails on the old code. Suite 1117 passed.

### 2026-12-04 - FIXED: a saved book file from an earlier slate no longer feeds the market (audit finding 3; no projection moves)
User: "Yes, do 3". A saved PrizePicks/Underdog/DraftKings file always won over the live fetch, whatever its age. The 11-13
files (the week-10 slate) fed every weekly pull from 11-17 to 12-02. The market columns, Market Proj Pts, the ledger's
`Mkt Market Pts` and the pick'em PROPS rows all read them. The model's own numbers never did (no blend).
- **Rule.** `fetch_weekly_props` skips a saved file written before `odds_weekly.slate_start`: the kickoff of the last game
  of the latest week that has fully kicked off. Not `posting_anchor` (Tuesday 15:00 UTC), which answers "when to refetch",
  and would have thrown out the good 11-10 files saved Tuesday at 14:20 UTC, after Monday night.
- **What happens next.** The book goes live. When live has nothing (PrizePicks: Cloudflare), its error says the file is from
  an earlier slate. A file the schedule can't date is not used. The status carries `stale_saved_at`, and the pull log names
  the skipped file.
- **Re-score** (`.sweeps/audit_2026-12-03/fix3_rescore.txt`, ledger untouched). Weeks 11-12's market was mostly those stale
  lines: without them, players with a full market line fall from about 100 to under 20 per board. Track Record pooled:
  7.31 vs 7.00 (n 1388) as saved; 7.47 vs 7.12 (n 1201) without them.
- Tests: 5 new, each failing on the old code. Suite 1122 passed.
- **Track Record** (user: "Yes, drop them"). The five boards built on those lines (`ledger_scorecard.STALE_MARKET_FILES`,
  every 2026 file checked in `fix3_stale_ledger_files.txt`) keep their model side, but their `Mkt ` columns are not scored.
  The ledger files are untouched. Model 7.42 vs market 7.17 (n 1159, weeks 3-10 and 13). The page's "How this is scored"
  names weeks 11 and 12. One new test; suite 1123 passed.

### 2026-12-04 - The scheduled refresh pulls FantasyPros' weekly projections every time (no projection moves)
User: "Yes, add the pull", then "Every refresh" (over "only when missing"). The weeks 11-12 boards had no FantasyPros
numbers: the refresh only copied them from an earlier board of the week, and only the app's 4-call button pulled them.
- **Why every refresh.** A copied pull goes stale. In week 10, 323 of 413 players moved between Tuesday's and Friday's
  pulls, by up to 13 points. In week 13, 288 of 440 moved between Wednesday's pull and Friday. The record scores each player
  from his last board before kickoff, so FantasyPros should be as fresh as the model and the market on that board.
- **How.** `scripts/refresh_pre_kickoff.fp_weekly_for`: 4 calls per refresh, about 24 a week against the 500/day cap. With
  no key, under 4 calls left today, or a failed pull, the log says why and the board keeps the previous board's numbers. A
  position that fails is named in the log.
- **Checks.** One new test covers the fresh pull, the budget skip, a failed pull and no key. Suite 1124 passed. A live pull
  for week 13 returned 590 players, and 444 of 525 board rows took a number.
- **Found, not fixed.** The ledger's FantasyPros join is exact-name only. Suffixed names (Patrick Mahomes II, James Cook
  III, Michael Pittman Jr., Kyle Pitts Sr.) never match: 12 players, 7 of them startable. Fixed in the next entry.

### 2026-12-04 - FIXED: the ledger's FantasyPros join drops suffixed names (no projection moves)
User: "Yes, fix the join". `build_ledger_frame` joined FantasyPros on the exact name only, while Weekly Rankings shows
FantasyPros through the app's two-pass match (exact, then suffix-stripped). Players FantasyPros writes with a suffix the
board lacks therefore had a FantasyPros number on screen but not in the ledger, and no FantasyPros side in the Track Record
all season.
- **Fix.** An FP name with no exact board match takes the board name with the same suffix-stripped key, but only when that
  key is unique on both sides (the guard `odds_projections` uses for the market). Two FantasyPros namesakes stay unmatched,
  and an exact match is never displaced.
- **Week 13** (`.sweeps/audit_2026-12-03/fp_suffix_join.txt`, a live pull, nothing written). The new pass matches exactly
  these 12: James Cook III, Patrick Mahomes II, Aaron Jones Sr., Kyle Pitts Sr., KC Concepcion Jr., Travis Etienne Jr.,
  Michael Pittman Jr., Pierre Strong Jr., David Sills V, Gregory Desrosiers Jr., Gardner Minshew II and Stetson Bennett
  IV. Every one is the same player at the same position. Startable rows with a FantasyPros number go from 132 to 139 of
  139.
- **Not recoverable.** Boards already saved never stored those numbers, and the ledger is append-only. The FantasyPros
  record gains these players from the next board on. The market join was already right.
- Tests: 1 new (suffixes both ways, namesakes, exact first). Suite 1125 passed.

### 2026-12-05 - CANDIDATE, kept off: v2_rain_adjustment (rain on the stat line; no projection moves)
User: "Yes, build it", after finding that weather was wind only and rain never reached a projection. Full write-up, bar
and results: `docs/rain_adjustment_2026-12-05.md`.
- **Rain input.** Open-Meteo's forecast precipitation over the 3 hours after kickoff
  (`data/weather.open_meteo_game_precip`). Backtests read Open-Meteo's archive of past forecasts
  (`scripts/build_precip_archive.py` writes `data/cache/game_precip_archive.parquet`, 2020-2026), never the rain that fell.
  A game is wet at 1 mm or more.
- **Step.** On the finished stat line, after the stat recal (an earlier cut would be re-predicted away) and before
  receiving coherence, scored by points-from-stat-line.
- **Fit**, 2022-2025, 30 wet-forecast games, on the shipped board:
  - Pass yards 0.941 [0.852, 1.041] and pass volume 0.995: neither clears the CI rule, so both stay 1.0.
  - RB carries 1.064 [1.000, 1.120]: kept, so `RAIN_STAT_FACTORS = {'RB': {'rushing_attempts': 1.064}}`.
  - One-week build (2022 week 12): only the wet teams' RB carries moved, and no points.
- **Why off.** The cut the user was after (passing and receiving) does not clear the pre-set bar. What survives moves no
  fantasy points, so the harness was not run. Wet forecasts are rare (about 8 a season), and a game-day forecast catches
  about half of the rain that falls. A day-ahead wet call held in 5 of 16 games.
- Tests: 5 new (game window across midnight, missing hour, archive keys and refusal, live feed outage, wet-team cut).

### 2026-12-06 - SHIPPED: v2_rain_adjustment, team passing yards and RB carries in wet games (DEFAULT_FEATURES = 89)
User: "for the wet weather i want to add in passing yards and rb carries in, while the passing yards includes zero, i
think that is a relatively clear movement, especially in a small sample". Details: `docs/rain_adjustment_2026-12-05.md`.
- **What moves.** A game forecast at >= 1 mm over the 3 hours after kickoff. Team passing yards x0.941 (the QB's
  passing yards and every RB/WR/TE's receiving yards, so coherence sees them cut alike) and RB carries x1.064, on the
  finished stat line, scored by points-from-stat-line. Pass attempts and TDs are untouched.
- **Evidence.** The pass-yards CI [0.852, 1.041] includes 1.0. It failed the rule set beforehand and ships on the
  user's call.
  - Out of sample, each 2022-2025 season left out: points RMSE 5.876 -> 5.862, QB passing yards 82.1 -> 80.9.
  - 2026 weeks 3-10: points 5.49 -> 5.46, QB passing yards 86.9 -> 79.4.
- **Feeds.**
  - A live board reads the Open-Meteo forecast, cached 6 h. A game whose forecast cannot be read is left dry, with a
    warning in the log.
  - A finished week reads the archive of past forecasts. The newest finished week is fetched on first use.
  - A schedule without game dates raises an error. The board unit tests stub the live forecast.
- **Note.** The board's Precip column still reads only the hour ending at kickoff. WAS@TEN week 13 shows heavy_rain
  there, but its game window is 0.7 mm (the rain ends around kickoff), so it gets no rain cut.
- Tests: suite 1132 passed (the archive test now covers fetch-on-first-use and an unplayed week).
- **Harness regression check** (ablation, DEFAULT vs DEFAULT minus the flag): INCONCLUSIVE in both windows, and no
  START scope gets better when the flag is removed. Taking it out raises START-ALL RMSE by 0.001 (2022-2025 weeks 3-17)
  and 0.003 (2026 weeks 3-10). Bar 2 passes.

### 2026-12-08 - FIX: a running app built boards on the stats it first loaded (no projection math changes)
The user's week 14 board (built Tuesday 7:08 AM) had no week 13 games except Thursday's KC@LA. The stats on disk were current.
The app had been running since Sunday 8:46 AM.
- **Cause.** `apply_scoring_and_percentiles` was cached on (year, scoring format) with no expiry, and the stats themselves were
  not part of the key. The first stats a process loaded were served until it restarted. Scheduled refreshes run in new
  processes, so they were not affected.
- **Fix.** `load_year_data` stamps each load with a version, and every cache built on the season stats keys on it
  (`data.transforms.stats_key`, `cache_by_stats`): scoring, points allowed, league percentiles, risers, rookie watch, and the two
  depth chart tables. The scored stats' version includes the scoring format, so points allowed and the percentiles now also
  follow the PPR setting (they kept whichever format was opened first).
- **Same flaw, also fixed.** The backup-TE snap shares were kept for the life of the process, and the silent-games memo did not
  look again when snap counts posted after the stats. The strength-of-schedule and pressure tables now hash their small inputs.
- **Downloads.** nflreadpy's own file cache expired after 24 h, under our 6 h refresh, so a refresh could be handed a day-old
  file. It now expires after 6 h. The game slate (final scores) is read again hourly instead of daily.
- **Ledger.** The one-board-per-hour throttle read local time as UTC, so it lasted 7 h in CST. The Sunday 12-06 10:45 AM and 1:50 PM
  refresh boards were not saved and cannot be recovered; the 8:47 AM board stands for the games before 6 PM.
- **Checks.** The 2026 week 14, 2024 week 12 and 2025 week 15 boards are identical on the old and new code in fresh processes.
  Seven of the eight new tests fail on the old code. Of 59 saved 2026 boards (weeks 3-14), the 12-08 7:08 AM one is the only one
  built on stale stats. Suite 1140 passed.
- **What remains.** Inside a running app, stats can still be an hour or two behind a new download, and a download is at most
  6 h old.

### 2026-12-08 - FIX: a QB1 saved for the week being projected wins over a returning starter (audit finding 6; no flag)
User: "Yes, fix it". Kirk Cousins was saved as MIN's QB1 for week 14, and the board still projected Carson Wentz.
- **Cause.** `resolve_inseason_qb1s` sets aside a fill-in choice when the regular starter is back, if the choice was saved between
  his first injured week and his last injured week + 1. A choice saved for the upcoming week is exactly last + 1, so the
  warning's advice to re-save it could not work.
- **Fix.** The rule only applies to a choice saved for an earlier week. A QB listed out or doubtful is still skipped. The warning
  now names the week to re-save for.
- **Bar, set before the run.** In week 14 only MIN's QB1 changes; seasons with no saved choices do not move. Met:
  - Week 14, old and new rule in one process: 13 rows move, all MIN. Cousins 0.0 -> 14.7, Wentz 12.3 -> 0.0, Jefferson 16.5 -> 17.6.
  - QB1 choices for 2026 weeks 3-13, 2024 week 12 and 2025 week 15: no change.
- **Not changed.** NO still projects Tyler Shough over the week 13 Spencer Rattler choice, because that one was saved for an
  earlier week. Saving Rattler for week 14 keeps him.
- Tests: 2 new, both failing on the old rule. Suite 1142 passed.

### 2026-12-11 - FIX: a QB1 pick saved after Thursday's game applied from next week (UI; no projection moves)
- **Cause.** The QB1 panel saved a choice from the league's latest week with any stats + 1. Once Thursday's game loaded,
  that was next week for every team, so a Friday pick for a Sunday team never reached this week's board.
- **Fix.** `ui/tabs/depth_charts.next_game_weeks`: each team saves from its next game without a final score in the schedule
  (`season_slate`). Byes are skipped. If the schedule can't be read, or a team has no game left, the save button shows an
  error instead of guessing.
- **Live check (12-11).** NO, ATL and TB save for week 14; MIN and NE (Thursday) for week 15.
- Tests: 4 new, all failing on the old code. Suite 1146 passed.
