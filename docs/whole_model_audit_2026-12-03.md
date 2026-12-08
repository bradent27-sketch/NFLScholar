# Whole-model audit (2026-12-03)

**Scope:** data entry, the model's calculations and outputs, the UI, and whether the display matches the model. The audit only
read and built; nothing in the model or data was changed.

- Board checked: 2026 week 13, built the way the app builds it (`ui/board_session.build_board`), in all three scoring modes.
- App checked: the test copy on port 8519 (`.sweeps/app_no_ledger.py`, no ledger writes).
- Scripts and outputs: `.sweeps/audit_2026-12-03/`
  - `build_boards.py`
  - `check_inputs.py`
  - `check_board.py` -> `check_board_wk13.txt`
  - `pytest.log`

Findings are ranked biggest first: correctness, then data validity, then reproducibility, then presentation.

## Findings

### 1. Every Rams and Jaguars injury tag is ignored (data entry, HIGH)

**FIXED 2026-12-03.** `_team_key` now uses `odds_sources.standardize_team`; a code it can't resolve ("FA") stays as written,
because a blank team would turn off the team filter. `ruling_snapshot` reads the same loader, so it now keys LA/JAX with no
change of its own. Test: `test_fantasypros_team_codes_match_the_nflverse_roster`. Week-13 effect: see the fixes note at the end.

**What happens.** The FantasyPros injury feed writes the Rams as `LAR` and the Jaguars as `JAC`. The roster uses `LA` and `JAX`.
`data/availability_overrides._team_key` only maps OAK, SD and STL. So `_match_one` filters the roster to team "LAR", finds
nobody, and drops the tag with a warning that nobody reads. This has happened every week of 2026: the feed has 5 to 21 LAR/JAC
rows a week.

**Week 13 board:**
- Terrance Ferguson (Out) projects 4.7 and Davis Allen (Out) 4.5, so the Rams TE room never gets their volume.
- Kyren Williams (Questionable) misses the `v2_questionable_rb` carries step.
- Only Puka Nacua and Davante Adams show Out, because you entered those two by hand.

**Past live boards** (last ledger board each week; Out/Doubtful players still projected):

| player | weeks | projected | actual |
|---|---|---|---|
| Puka Nacua | 10, 12 | 20.5 and 21.7 | did not play |
| Davante Adams | 9, 10, 12 | about 14 each | did not play after week 6 |
| Bhayshul Tuten | 12 | 14.3 | did not play |
| Parker Washington | 12 | 15.7 | did not play |
| Terrance Ferguson | weeks 4-13 | 3.6 to 5.2 | did not play after week 3 |

Across weeks 2-13 that is 44 rows: 28 Out/Doubtful and 16 Questionable.

**The re-projection path breaks too.** `ui/board_pin.ruling_snapshot` keys these rows by the raw code. An injury change would
re-project a team called "LAR", which is not on the board.

**Fix.** Make `_team_key` (and the ruling snapshot) use the existing `data.odds_sources.standardize_team`. That map already has
`LAR -> LA`, `JAC -> JAX` and `WSH -> WAS`. Add a test that a LAR/JAC feed row matches the LA/JAX player.
- This is a data-join fix, not a model flag, the same kind as D1 and D7.
- Only LA and JAX rows change.

### 2. Thirteen players' injury tags are dropped as "ambiguous" (data entry, HIGH-MEDIUM)

**FIXED 2026-12-03.** The real cause: these players had no box-score game this season, only a roster row (week NaN), and
`silent_game_rows` took identity from box-score rows only. It now falls back to the roster row (a box-score row still wins). A
name match must also be a RB/WR/TE/FB: with roster rows in the pool, 2024 NYJ WR Brandon Smith's silent game would otherwise
have taken LB Brandon Smith's identity. Silent rows with no player ID: 2025 31 -> 0, 2026 44 -> 0, 2022-2024 234 -> 67 (no
roster row either). Six players in 2022-2025 now carry their roster spelling, which joins their silent games to their own
history ("Ricky White" -> "Ricky White III", "Irv Smith Jr." -> "Irv Smith"). Test:
`test_silent_row_takes_the_roster_row_identity_but_not_a_namesakes`.

**What happens.** `with_silent_games` (`v2_silent_games`, shipped 2026-10-25) adds rows that have no `player_id` / `gsis_id`. The
availability roster pool then holds two identities for the same player on the same team: one with an ID and one without. The
exact-name match finds two candidates, and `_match_one` drops the tag as "ambiguous exact full name".

**Week 13 Out players affected:**
- SF: Christian Kirk 1.2, De'Zhaun Stribling 0.5, Jake Tonges 0.5
- KC: Jared Wiley
- GB: Josh Whyle

26 pool rows (13 players) are split this way. They are depth players, so the points are small, but their volume never moves to
teammates.

**Fix.** Copy the player's IDs onto the silent-game rows where they are built; that is the root cause. Because IDs feed other joins,
prove with `.sweeps/board_identity.py` that nothing else moves. The narrower alternative is to have the identity pool ignore a no-ID
row when an ID row exists for the same team and name.

### 3. Old PrizePicks/Underdog files feed the current week's market numbers (data entry, HIGH for the market benchmark)

**FIXED 2026-12-04.** `fetch_weekly_props` no longer reads a saved file (PrizePicks, Underdog or DraftKings) written before
the current slate began. The new `odds_weekly.slate_start` dates the slate from the kickoff of the previous week's final
game. It replaces the Tuesday 15:00 UTC anchor I first planned, which would have thrown out the good 11-10 files saved
Tuesday at 14:20 UTC.
- A skipped book goes live. When live has nothing, its error says the file is from an earlier slate. This is what
  PrizePicks will show, because Cloudflare blocks the live fetch.
- The status carries `stale_saved_at`, and the scheduled pull's log names the skipped file.
- If the schedule can't date the file, it is not used.
- 5 tests, each failing on the old code. Re-score: see the fixes note at the end.
- The Track Record no longer scores the market side of the five boards built on those lines (user, 12-04: "drop them").

**What happens.** In `data/odds_weekly.fetch_weekly_props`, a saved PrizePicks or Underdog payload always wins over a live fetch,
and nothing checks its age or which week's slate it holds.
- The files saved 2026-11-13 (the week-10 slate) were reused for both the week-11 and week-12 snapshots and stamped as those
  weeks.
- Both snapshots held the same 591 pick'em players.
- In the week-12 snapshot, Bhayshul Tuten and Parker Washington (both Out) had only PrizePicks/Underdog lines, so their
  week-12 "market" was a week-10 line.
- On 2026-11-29 the pull log says "saved file 375h old" and still writes the rows.

**Why it matters.** PrizePicks and Underdog carry 35 of 100 `BOOK_WEIGHTS` in the consensus, and 100% for a player only they
price. The stale lines reach:
- the `Mkt <stat>` columns
- Market Proj Pts and Market Rank
- the ledger's `Mkt Market Pts` (which the Track Record and the idea-10 market gap score)
- the PROPS rows from those two books

The model's own projections are untouched (there is no blend).

**Fix.**
- Skip a saved payload whose `saved_at` predates the current slate (before the previous week's last game), and say so in the pull
  status and the log.
- Then re-score weeks 11-12 without the pick'em books to see how much the market benchmark moves.

### 4. The stat line changes with the scoring mode (model calculation, MEDIUM)

**What happens.** The stat recal's eligibility gate (`STAT_RECAL_MIN_POINTS` 3.0, ramp from 2.0;
`data/weekly_projections.py` around line 3676) reads `Model Proj Pts` in the selected scoring mode. It was fit on Full PPR. In
Half-PPR and Standard, players near the gate get less of the recal, and the capacity and coherence steps pass the change on to
teammates.
- Week 13: 266 of 525 rows have a different stat line in Standard than in Full PPR. Jordan Watkins loses 10.6 receiving yards;
  Jack Endries, Sam Roush and David Njoku lose 7.7 to 10.5.
- Points differ by more than 0.1 beyond the reception weight on 28 rows (Half-PPR) and 47 rows (Standard).

Full PPR boards (every ledger file) are not affected.

**Fix.** Compute the gate on Full PPR points whatever the display mode. Prove that the Full PPR board is identical and that the
three modes' stat lines then match.

### 5. Market Proj Pts fills unpriced stats from the wrong stat line (display, MEDIUM)

**What happens.** `ui/tabs/rankings._market_proj_pts_with_backfill` fills unpriced stats with
`Raw Model Proj Pts - (model points on the priced stats)`. `Raw Model Proj Pts` is scored from the pre-recal stat line; the stat
columns are post-recal. The difference leaks into the market number, even for a player the books price in full.
- Week 13, startable rows: mean -0.33 points, mean absolute 0.72, QB 1.22, largest 4.0 (Carson Wentz).
- It moves the Market Proj Pts column and Market Rank.
- The Track Record is not affected: it scores the market-only `Mkt Market Pts` at 90%+ coverage.

**Fix.** Backfill from the displayed line (`Model Proj Pts`, which equals the scored stat line since `v2_points_from_stat_line`).

### 6. A QB1 fill-in saved for this week is dropped until the starter is listed out (logic + message, MEDIUM, your call)

**FIXED 2026-12-08** (user: "Yes, fix it"), choice (a): an override saved for the week being projected wins unless its QB is listed
out or doubtful. One saved for an earlier week still gives way to the returning starter, and the warning now names the week to
re-save it for. Details: the 2026-12-08 entry in `docs/weekly_projections_methodology.md`.

**What happens.** On the week-13 board, MIN projects Carson Wentz and NE projects Drake Maye ("Starter back from injury"). Yet
Kirk Cousins and Tommy DeVito started week 12, and their overrides were saved for week 13.

The rule at `data/weekly_projections.py` line 7385 drops a fill-in override when:
- its `from_week` falls in the starter's injured span **+ 1** (so this very week counts), and
- the starter is not listed out.

Before Friday's designations nobody is listed, so every such fill-in is dropped early in the week.

**The warning is wrong.** It says "Re-save the override to keep the fill-in", but re-saving writes the same `from_week`, so it
cannot help. The Friday and pre-kickoff boards come out right once the report lists the starter.

**Choice:**
- (a) An override saved for the target week always wins.
- (b) Keep the rule and change the warning to say it waits on the injury report.

### 7. Team passing and receiving totals disagree (coherence, MEDIUM; a lead, not a bug)

In real 2026 games, team receptions = completions and receiving yards = passing yards (ratio 1.000), and targets are 0.954 of
attempts.

The week-13 board's team ratios (median):

| ratio | board | real |
|---|---|---|
| targets / attempts | 1.042 | 0.954 |
| receptions / completions | 1.090 | 1.000 |
| receiving yards / passing yards | 1.084 | 1.000 |

CLE is the extreme: the QB is a "probable starter (unconfirmed)", Shedeur Sanders at 22.2 attempts, so receptions/completions is
1.45.

Against actual results on the saved 2026 weeks 3-10 harness boards:
- The QB side runs low: attempts 0.951, passing yards 0.946.
- Receivers run low too, but less: targets 0.982, yards 0.975.

So QB volume is about 5% low in 2026. That meets watch item W1's trigger. Follow-up: next-steps rank 5 (W1), and look at how
an unconfirmed QB1's volume is set.

### 8. The scheduled pulls missed Thanksgiving (operations, LOW-MEDIUM)

**What happened.** The PC was asleep from Thursday 11/26 until 11/29 07:58. At wake, every missed task ran at once:
- `pull thu`, `refresh thu`, `close thu`, `pull fri` and `pull sat`
- the 07:58 refresh skipped (0.9 GB free, needs 4)

So the Thanksgiving games got no pre-kickoff refresh or closing-line pull.

**Fix (your call; a system setting).** Turn on "Wake the computer to run this task" for the NFLScholar tasks, or keep the PC awake
on game days.

### 9. Two Python environments, unpinned versions (reproducibility, LOW)

The app, the harness launchers and the scheduled tasks run the global Python 3.13 (pandas 3.0.3, streamlit 1.59.1). `.venv` has
newer versions (pandas 3.0.5, streamlit 1.63.0). `requirements.txt` uses `>=` everywhere. The boards matched in this audit, but
nothing guarantees it.

**Fix (your call).** Pick one interpreter and pin exact versions.

### 10. Track Record would mis-score a non-PPR ledger (latent, LOW)

**What happens.** `data/ledger_scorecard._actual_points` reads `fantasy_points` for Standard and Half-PPR. The Track Record loads
its stats as Full PPR, so that column is the app's own PPR formula (with IDP terms).

Every ledger file is Full PPR today, so nothing is wrong yet. Also, actual points include fumbles lost and 2-point conversions while
projections don't (mean -0.03 a game, harmless).

**Fix.** Score Standard and Half-PPR actuals from `fantasy_points_ppr - receptions` (or `- 0.5 x receptions`).

### Presentation

- **11. GAMES view truncates cells.**
  - The health cell clips "Questionable (17%)" to "estionable (17" (Jalen Royals).
  - Column headers clip ("MATCHU", "RUSH YC").
- **12. Breakdown-dialog captions are stale since `v2_points_from_stat_line` (11-02).**
  - "The point total is not re-scored" and "then the usual points calibration applies" are no longer true.
  - The market list omits FanDuel.
  - The numbers themselves are right: Brock Purdy's waterfall sums to the board's 20.6.
- **13. The PROPS tab takes about 2.5 minutes on first open** ("Reading the prop record..."), then is cached for an hour.
  - The P column (shrunk to about a fifth of the model's confidence) sits next to MEDIAN with no note. Tutu Atwell shows a
    median of 18.7 against a 9.5 line at P 51%.
- **14. "Out (47%)" (A.J. Brown):** FantasyPros' status is Out, and the percentage is its play probability. The board zeroes him.
  It is only a wording question, since you ruled out idea 5.

## Checked and fine

- **Inputs:**
  - nflverse stats, snaps, team stats and play-by-play for weeks 1-12 match the schedule team by team (0 mismatches).
  - PFF runs through week 12.
  - Week-13 bye teams (BAL, IND, LV, NYJ) have no rows.
- **QB1 overrides vs week-12 starters:** every difference is explained.
  - ARI, NO: new choices for week 13.
  - CLE: set aside, with a warning.
  - MIA: Willis is Out.
  - SF: Purdy is back from injury.
  - MIN, NE: finding 6.
- **Board:**
  - No duplicate players.
  - No NaN or negative stats on rows that carry the stat.
  - Receptions never exceed targets, and completions never exceed attempts.
  - Yards per catch and per carry are in range.
  - Points equal the scored stat line exactly in all three modes.
  - Out/Doubtful rows have 0 points and 0 stats.
  - Every playing team has a QB with volume.
- **UI:**
  - 13 board rows checked by eye match the model exactly (points and QB stat lines).
  - The GAMES team pass attempts match the QB rows.
  - The Questionable re-injury note shows.
  - The Track Record matches the scorecard (7.34 vs market 7.03; 0 of 10 weeks).
  - No server errors.
- **Tests:** all 1,114 pass (1 min 46 s, `pytest.log`). None of them covers findings 1-5, so each fix should add one.
- **Low-Questionable rule:** the under-10% rule that zeroes a Questionable player is your own 2026-09-24 request, so it is not a
  conflict with "assume Questionable plays".

## Suggested order

| order | findings | why |
|---|---|---|
| 1 | 1 and 2 | Small data-join fixes with tests. They change only the affected teams' rows and matter for this week's boards. |
| 2 | 3 | Stale pick'em payloads: guard first, then re-score weeks 11-12. |
| 3 | 4 and 5 | Small consistency fixes. Full PPR boards don't move under 4; 5 is display only. |
| 4 | 6 | Your call between (a) and (b). |
| 5 | 8, 9, 10 and the presentation items | Smallest impact. |
| - | 7 | Feeds W1 and the next-steps ranking; no fix by itself. |

## Fixes applied (2026-12-03)

Findings 1 and 2, on your "Yes, fix 1-2". Both are data-join fixes made in place, not flags. Scripts and outputs:
`.sweeps/audit_2026-12-03/fix12_*`.

**Live week 13** (Full PPR, old and new code built back to back, `fix12_board_diff.log`):
- 46 rows move more than 0.05 or change status: LA 13, SF 12, PIT 7, and 3 or fewer on CHI, GB, MIA, NO, SEA, CIN, DAL, KC.
- Now Out: Ferguson 4.7 -> 0, Davis Allen 4.5 -> 0, Kirk 1.2 -> 0, Stribling, Tonges, Whittington, Whyle, Wiley.
- Kyren Williams now shows Questionable and takes the `v2_questionable_rb` carries step (13.2 -> 12.4).
- The Rams' remaining receivers take the vacated volume: Parkinson, Atwell, Xavier Smith and Daniels about +1 each, Higbee +0.7.
- Ignored availability tags: 47 -> 20. The 20 left are defenders or players on no roster.
- JAX: no projection moves this week. Its seven tags are six defenders and Travis Hunter, Out since week 6 and not on the board.

**A second effect of fix 2, on purpose.** Prior-season totals are keyed by player ID. A prior season made only of ID-less silent
rows never matched the player's ID, so it was invisible. It now counts, as it already did for every other player. That is why
PIT Brandon Smith (one silent 2025 game, no catch) drops 2.1 -> 1.0.

**Backtests move a little** (`fix12_identity_keyed.txt`, `fix12_moved_vs_actual.txt`). Four harness-style historical weeks
(2022 wk5, 2023 wk9, 2024 wk12, 2025 wk15):
- Rows moved: 7 to 33 per week, mostly depth players.
- Two players join the 2022 wk5 board.
- Two names now use the roster spelling (SaRodorick Thompson Jr., Ricky White III).
- Scored against what those players actually scored: mean abs error 3.47 -> 3.38 and RMSE 5.30 -> 5.25 over the 85 moved rows.
  The new numbers are closer on 45 and the old on 40.
- The biggest moves all go the right way: Ryan Miller 4.8 -> 1.3 (scored 2.4), Jared Wayne 2.6 -> 0.9 (scored 0).
- Harness deltas from before 2026-12-03 now compare only with their own base, as after the 11-01 roster fix.

**Finding 3, which past snapshots were stale** (`fix3_stale_payloads.txt`, the new rule applied to every archived pull):
- 21 snapshots, all between 11-17 and 12-02 and all from the 11-13 files.
- No other week of 2026 was affected.

**Finding 3, re-score** (`fix3_rescore.txt`; read-only, the ledger is untouched). Each weeks 11-13 ledger file was matched to
the snapshot it was built from, and the market rebuilt with and without the stale books:
- **Matching.** Rebuilding with every book reproduces the ledger's `Mkt Market Pts` on 100% of rows, for all 8 files, so the
  matching is right.
- **Affected files.** All five week-11 and week-12 files used stale PrizePicks and Underdog lines. The three week-13 files did
  not.
- **Weeks 11-12 market was mostly those stale lines.** Without them, players with a full market line (coverage >= 0.9) fall
  from 109 to 19 (week-11 board) and from 100 to 17 (week-12 board). DraftKings, Pinnacle and FanDuel alone price few
  players fully.
- **On the rows still priced,** the market number moves 0.4 to 0.8 points on average.
- **Track Record** (pre-kickoff, startable, paired):

| | paired rows | model RMSE | market RMSE | gap |
|---|---|---|---|---|
| ledger as saved | 1388 | 7.31 | 7.00 | 0.31 |
| without the stale books | 1201 | 7.47 | 7.12 | 0.35 |

  The gap barely moves; mainly, weeks 11-12 stop counting (114 and 115 paired rows -> 21 each).
- **Caveat.** This is a counterfactual. With the guard, Underdog would have gone live for that week's lines, and nobody
  archived those.

**Finding 3, the Track Record drops those boards' market side** (2026-12-04, user: "Yes, drop them"):
- **Which boards.** `fix3_stale_ledger_files.txt` checks every 2026 ledger file against the snapshot it was built from. Only
  the five weeks 11-12 files read stale books. They are listed in `ledger_scorecard.STALE_MARKET_FILES`, and their `Mkt `
  columns are blanked when the Track Record loads them. The files themselves are untouched. The list is closed: the pull has
  skipped such files since 12-04.
- **Page.** "How this is scored" says weeks 11 and 12 are left out of every market comparison.
- **New Track Record** (`fix3_track_record.txt`): model 7.42 vs market 7.17 (n 1159, weeks 3-10 and 13), 0 of 9 weeks closer,
  ranking 67.1% vs 68.8%. This matches the page, checked on a test port.
- **Found on the way.** Weeks 11-12 have no FantasyPros side either: those five boards carry no `FP ` columns.
  The scheduled refresh copies FantasyPros numbers from an earlier board of the same week, and no board in those weeks had a
  FantasyPros pull. Weeks 10 and 13 have about 430 rows each.
  **FIXED 2026-12-04** (user: "Yes, add the pull", then "Every refresh"):
  - `scripts/refresh_pre_kickoff.fp_weekly_for` pulls FantasyPros' weekly projections on every refresh, at 4 calls each
    (about 24 a week against the 500/day cap).
  - Their numbers move during the week. In week 10, 323 of 413 players moved between Tuesday's and Friday's pulls. In week
    13, 288 of 440 players moved between Wednesday's pull and Friday's live check.
  - With no key, under 4 calls left, or a failed pull, the log says why and the board keeps the previous board's numbers.
- **Found on the way.** The ledger joins FantasyPros on the exact name. FantasyPros writes "Patrick Mahomes II",
  "James Cook III" and "Michael Pittman Jr.", so 12 board players (7 of 139 startable in week 13) never get a FantasyPros
  number. They are missing from every FantasyPros comparison this season.
  **FIXED 2026-12-04** (user: "Yes, fix the join"):
  - `prediction_ledger.build_ledger_frame` adds the app's suffix-stripped second pass. It applies only when the stripped
    name is unique on both sides.
  - Week 13 (`fp_suffix_join.txt`): all 12 match the right player, with no position mismatch. Startable coverage goes from
    132 to 139 of 139.
  - The market join was already right (its names come mapped to the board).
  - Boards already saved stay as written: they never stored those numbers.
