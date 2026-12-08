# Improvement ledger (rebuilt 2026-12-03)

This file is the one place that says what has been done to the weekly model, what was tried and dropped, what is still untried,
and what to do next, in ranked order. Each line is short. The detail lives elsewhere:
- The per-item history up to 2026-12-02, with evidence, sizes and numbers: `docs/archive/improvement_backlog_2026-10-19_to_2026-12-02.md`.
  The item IDs below (D, N, M, P, C, L, W) are the IDs used in that file.
- Every test write-up, dated: `docs/weekly_projections_methodology.md`.
- The 2026-11-23 ideas 1-10: `docs/accuracy_ideas_2026-11-23.md`.
- The 2026-11-10 audit leads (A, B, C, D, with their own numbering): `docs/audit_leads_2026-11-10.md`. Below, these IDs are written as "audit A5" so they don't collide.
- Every flag taken out of the code, and how to restore it: `docs/retired_flags.md`. Check this before re-testing an idea.

**Status key**
- SHIPPED: on in `DEFAULT_FEATURES`, or live for data and UI work.
- REMOVED: shipped earlier, now off.
- FAILED: missed a bar that was set before the run.
- REJECTED / NULL: a first read found nothing worth building.
- SUPERSEDED: replaced by a later change.
- TODO: not tried yet.
- PARKED: waiting on data.
- WAITING: needs the user's call.
- WATCH: has a written trigger for when to re-check.

**Rules for every item**
- One named flag per model change.
- Harness v2 is the gate: 2022-2025 weeks 3-17, with START scopes counting only players who played.
- The bar is written before the run.
- A change to `DEFAULT_FEATURES` needs the user's sign-off.
- No model-plus-market blend.
- Week 18 is out of scope.
- Questionable players are assumed to play.
- Each ship or reject gets a dated methodology entry.

## Current state (2026-12-03)

- **Branch:** `open-items-2026-10-07`, pushed at 074bb1b on 2026-12-02.
- **Model:** `DEFAULT_FEATURES` = 88 of 98 registered flags. The 10 that are off are off on purpose:
  - three backtest-only replays: `v2_historical_injury_replay`, `_reserve_replay` and `_ourlads`
  - three ablation switches: `v2_no_pace`, `v2_no_td_matchup` and `v2_no_history_exclusions`
  - the Questionable WR cut pair, removed 2026-12-02
  - the two route rises, replaced 2026-11-23
- **Data:** PFF season and weekly exports run through week 12, the last week played (checked 2026-12-03). The injury report,
  QB1 overrides and ledger were refreshed for week 13. The 17 scheduled pulls in Task Scheduler (folder NFLScholar) are running.
- **Against the market:** idea 10, 2026 weeks 3-12, last pre-kickoff board, START pool, 1,369 rows.
  - RMSE: ours 7.34, the market's 7.03.
  - Where we disagreed, the result landed 0.93 of the way to the market's number.
  - The gap is mostly how a team's receiving work is split between teammates: the market wins the split 0.87 of the way, team
    totals only 0.43. Details: `.sweeps/market_gap/findings.md`.

## Next steps, ranked

Ranked by expected accuracy gain for the rest of 2026 (weeks 13-17), then by cost. Offseason items come after the in-season ones.

| rank | item | why this rank | size |
|---|---|---|---|
| 1 | **Fix what the 2026-12-03 whole-model audit found** (`docs/whole_model_audit_2026-12-03.md`, 14 findings, ranked). In order: (1) FIXED 12-03: LAR/JAC injury tags never matched LA/JAX, so every Rams/Jaguars Out tag was ignored all season; (2) FIXED 12-03: silent-game rows had no player ID, so 13 players' tags read "ambiguous" and were dropped; (3) FIXED 12-04: saved PrizePicks/Underdog files of any age fed the market numbers (weeks 11-12 market was mostly week-10 lines; the Track Record stopped scoring those five boards' market side 12-04); (4) the stat recal gate reads the selected scoring mode; (5) Market Proj Pts fills unpriced stats from the pre-recal line; (6) FIXED 12-08: a QB1 fill-in saved for this week was dropped early in the week; (found 12-04, FIXED 12-04) weeks 11-12 boards have no FantasyPros numbers, because the scheduled refresh only copied them from an earlier board of the week; it now pulls them on every refresh; (found 12-04, FIXED 12-04) the ledger's exact-name FantasyPros join dropped suffixed names (Mahomes II, Cook III, Pittman Jr.: 7 of 139 startable a week); boards from 12-04 on have them | Correctness comes before accuracy work. 1 and 2 matter for this week's boards. | small each |
| 2 | **Re-check `v2_recal_pass_snap_trend` on 2026 weeks 11-12** | It shipped on weeks 3-10, and the route-rise gain it replaced sat in weeks 11-17. It needs each team's latest PFF weekly export, which now reaches week 12. Offline, about an hour. | small |
| 3 | **TE level in 2026** | Weeks 3-10 START-TE bias is +1.06, against -0.35 in 2024-2025; the top 12 TEs run about 1.4 points a game over, mostly receiving yards. TE capacity relief (0.75) and receiving coherence both push TE yards up. Find the stage first (read-only), then decide whether a flag is worth it. | small read |
| 4 | **Backup QB line when the starter is out** | LV 2026 weeks 10 and 12. A team with no projected QB loses about 25% on its receivers through `v2_receiving_yards_coherence`, which helped on average across 36 harness team-weeks. The real gap is the missing QB2 line. | small-medium |
| 5 | **Second-half watch re-checks** on the Track Record page: W1 pass volume, W3 TE TDs, W5 injured-teammate redistribution, W9 TE1 targets, M16 QB passing yards in weeks 9-17 | Each has a written trigger, and weeks 9-12 are now in. Reads only. A trigger that fires becomes a test with a bar. | small |
| 6 | **Market-gap rerun** (idea 10), after week 16 | It runs every four weeks and nominates the next leads. | small, recurring |
| 7 | **Idea 3: a room share model, with share error in the scorecard** | The market's edge is the within-team split, so this is the biggest lever left. Too large to land mid-season. | large, offseason |
| 8 | **Idea 8: past opponents taken out of a player's own rates** | Right sign in 5 of 6 seasons; WR 2024-2026 -0.3 to -0.5% MSE. | medium |
| 9 | **Idea 7: depth-chart promotions as an early role signal** | Not read yet, and there are only two seasons of data (2025-2026). | medium |
| 10 | **Week-1 realism before 2027:** M20 (rookie volume in week 1) and M21 (week-1 backtests miss the depth chart's QB1) | These are the most visible misses of a season, and they have to land before 2027 week 1. | medium, offseason |
| 11 | **End of season:** the D3 routine (`scripts/end_of_season.py`), audit A10 (re-earn the flags on 2026, the only season none of them saw), and the W4 / W6 re-runs | Needs week 17 to be final. | medium |
| 12 | **The user's calls** (WAITING list below) | Each is small once there is a yes. | small each |

## Implemented (SHIPPED, on today)

Model flags, by ship date. Before 2026-10-19 they shipped as one set; from then on each ship had its own harness bar.

| date | flags | what they do (one line) |
|---|---|---|
| 10-06 / 10-07 | `v2_qb_td_blend`, `v2_rb_depleted_room_fill` | QB TD rate blend; a depleted RB room fills from the remaining backs |
| 10-08 | `v2_opening_week_stat_calibration` | week 1-2 stat lines calibrated |
| 10-13 / 10-14 | `v2_top_end_yardage`, `v2_suspension_return_full_role`, `v2_qb1_latest_game_starter` | top-end yardage shrink; suspended players return at full role; QB1 = latest starter |
| 10-20 | `v2_qb1_probable_starter_fallback` (M6), `v2_role_confidence_reversed_wrte` (C10) | ranked QB1 fallback; WR/TE receiving role confidence |
| 10-22 | `v2_qb_implied_td_boost` (L1), `v2_fallback_prior_fast_trust` (L3), `v2_vacancy_lead_share_050` (L2), `v2_backup_te_discount` (L2), `v2_low_end_points_line` (L7) | QB by implied total; rookies trusted faster; vacancy to the lead receiver; backup TE discount; low-end points line |
| 10-24 | `v2_no_qb_rush_script`, `v2_td_matchup_half` | QB rushing script multiplier dropped; TD matchup at half strength |
| 10-25 | `v2_silent_games`, `v2_silent_participation`, `v2_keep_fully_excluded_no_prior`, `v2_rb_lone_lead_vacancy`, `v2_ps_line_routing` | games without a stat line counted; lone lead back; prop line routing |
| 10-27 / 10-28 | `v2_recency_calibration_wrte` (M11), `v2_points_lines_start_rows` (M12) | WR/TE points lines weight recent seasons; lines fit on startable rows |
| 11-01 | `v2_stat_recal_own_history` + `_edges` (M13), `v2_stat_recal_game_script` (M15), `v2_rb_game_script_rush` (L5), `v2_point_in_time_roster` (D6) | stat recal toward a player's own level; game script on QB/RB stats; backtests read the week's roster |
| 11-02 | `v2_points_from_stat_line` + `_edges`, `v2_xtd_missing_prior_overall` (M18), `v2_wr1_capacity_relief` | points scored from the stat line; rookie xTD prior; lead WR spared 0.4 of the capacity cut |
| 11-03 | `v2_rb_capacity_relief` (0.6), `v2_te_capacity_relief` (0.75), `v2_stat_recal_gate_ramp` (M19) | backs and TEs spared part of the cut; recal gate ramps over 2-3 points |
| 11-11 | `v2_questionable_rb` (audit A1) | a Questionable RB's carries are cut (lost carries, not injury risk) |
| 11-16 | `v2_alignment_recency` | WR/TE alignment mix weights recent games |
| 11-23 | `v2_recal_pass_snap_trend` (ideas 1+2) | recal moves receiving lines with the latest pass-snap share, both directions |
| 11-24 | `v2_receiving_yards_coherence` (idea 4) | RB/WR/TE receiving yards 25% of the way toward the QB1's passing line |
| 12-01 | `v2_qb1_override_yields_to_newer_start` (idea 10) | a stale QB1 override yields to a newer starter |
| 12-06 | `v2_rain_adjustment` | wet forecast (>= 1 mm over the game): team passing yards x0.941, RB carries x1.064 (user's call; pass yards failed the CI rule) |

Data and process (not model flags):
- **Feeds and caches:** the injury cache refreshes (D1); a freshness note on the injury file (D2); retractable roofs with no
  posted status count as closed (D7); disk caches for snaps, play-by-play and team stats (D9, D10).
- **Prop side:** passing attempts use the wider count shape (M14). Audit D0 and D2 (ledger and archive fixes), B3 (prop record at
  the real price), B2 (prop tiers v0), B6 (closing-line value), B4 (FanDuel line shopping), B10 (pre-kickoff refresh plus 17
  scheduled pulls), C1 (PROPS tab), A6 (per-stat level check in the scorecard), and D3 (end-of-season script).
- **UI:** a re-injury note on Questionable WRs and RBs (5ffd789); in-table bars (d8dda4c).
- **Fixes and cleanup:** the receiver vacancy split no longer depends on row order. Flag retirement waves 1-2 removed 49 off flags.
  12-03 (whole-model audit 1-2): FantasyPros LAR/JAC tags now match LA/JAX; silent-game rows carry the player's IDs, so 13
  players' tags no longer read "ambiguous" and silent-only prior seasons are no longer invisible.
  12-04 (audit 3): a saved book file written before the current slate (`odds_weekly.slate_start`) is no longer read.

## Tried, not implemented

| status | item | result (one line) |
|---|---|---|
| REMOVED 12-02 | `v2_questionable_workload` + `v2_questionable_stat_cut` (Questionable WR cut) | Failed its cost cap: START-ALL +0.009 for 2022-2025. The user removed it anyway (assume health) and the board shows a re-injury note. Don't re-propose it. |
| SUPERSEDED 11-23 | `v2_wr_route_rise`, `v2_te_route_rise` | replaced by `v2_recal_pass_snap_trend` |
| SUPERSEDED 11-02 | `v2_season_anchor`, `v2_expected_points_luck` (N1), `v2_anchor_s_refit`, `v2_luck_te_refit`, `v2_luck_qb` (M12) | `v2_points_from_stat_line` overwrites their result; code in `data/retired_points_steps.py` |
| FAILED | `v2_venue_mult` (M7) | START-ALL 0.000; the bar was -0.003 |
| FAILED | `v2_share_recency` (L6) | START-ALL -0.001, START-TE +0.003 |
| FAILED | `v2_qb_style_blend_k80` (C13) | START-QB -0.001; the receivers' volume cancels it |
| FAILED | `v2_backup_te_activity`, `v2_te_fill_in_role` (L2, TE part) | fix the TE level, not the error; leans right in 2023-2025 (W6) |
| FAILED | `v2_rb_game_script` (L5, receiving part) | RB receiving yards worse in 5 of 5 seasons |
| FAILED | `v2_debut_starter_full_role` (idea 6) | moved rows +0.089, better in 1 of 4 seasons; retired |
| KEPT ON (test) | history exclusions (C15) | switching them off is worse (START-ALL +0.007) |
| REJECTED | N2 routes per target, N3 depth chart as the QB1 source, N6 pass rate over expected, N7 days of rest | no signal on the first read |
| REJECTED | M1 league pass volume, M2 per-stat season weights, M3 TD levels, L4 TE line re-fit | history does not support them, or held-out results were noise |
| REJECTED | C1, C1b PFF alignment / scheme matchups; idea 9 man/zone on seven free seasons | the split is not a trait (r +0.07); closed for good |
| REJECTED | C2-C9, C11, C13 constants (defense prior, recency, clips, role K, blowout, pace, QB blends) | already at their optimum on the current model |
| NULL | audit A2 / A3 (defensive and offensive line personnel), audit D5 (role change point), audit B5 (pick'em top-down), M17 (high calls) | nothing passes; M17 is information the market already has |
| RULED OUT | idea 5 (a second source before an Out tag zeroes a player) | the user's call, 12-01 |
| CLOSED | audit A1 timing splits (practice participation) | timing does not separate; WR 0.83 verified at the time (now removed above) |
| CLOSED earlier | model + market blend (permanent), first-game-back factor, 22 in-season recalibration schemes, yards-per-opportunity shrink, TD compression, the old Questionable play-probability haircut, `v2_own_tempo_regression`, `v2_pace_alpha_cap` | `docs/open_items_2026-10-07.md` section E |
| OUT OF SCOPE | week 18 (W10, week-18 part) | the user's call, 11-01 |
| EXCLUDED | audit A11, B1, B7, C4 | the user's call, 11-10 |

## Not tried yet

| status | item | note |
|---|---|---|
| TODO | idea 3: room share model | ranked 7 |
| TODO | idea 8: opponent-adjusted own rates | ranked 8 |
| TODO | idea 7: depth-chart promotions | ranked 9 |
| TODO | 2026 TE level; backup QB line (LV) | ranked 3 and 4 |
| TODO | M20 week-1 rookie volume; M21 week-1 QB1 in backtests | before 2027 week 1 (ranked 10) |
| TODO | audit A4: rookie / new-role prior with draft capital | offline read first |
| TODO | audit A5: QB rushing sub-model | the one stat where the residual search found something held out (7.4% / 5.1%) |
| TODO | audit A7: distribution shape by player type | prop spreads read only level and position |
| TODO | audit A8: one coherent receiving line | targets, catches and yards agree; needs B9 |
| TODO | audit A9: teams out of the race, weeks 15-17 | untested |
| TODO | audit A10: re-earn the flags on 2026 | after week 17 (ranked 11) |
| TODO, low | C12 two-seasons-back blend; C14b last season's TD rate; C16 survival / growth-cap knobs; M2 TE yards K x2 spin-off | never swept; at most about 0.002 each |
| PARKED | M5 IR / PUP debuts (needs rows); M8 RB2 rushing yards; M10 RB median at 70+ yards (the user's call); N5 FTN / Next Gen | |
| LOW | D4 wire the player ID crosswalk into the joins | insurance only; nothing fails today |
| WAITING | M9 recentre and shrink the per-player floor/ceiling width (display only) | needs the user's OK |
| WAITING | P1 calibrated stat lines in the PROPS view (tooling is built); P2 Sleeper "my team", "why" column | |
| WAITING | audit B8 no-bet rules; B9 grade the archived but unscored markets; C2 bet card; C3 betting scoreboard; C5 status strip; C6 "changed since last build"; C7 phone edges page; D1 rest of the bet fields in the ledger | |
| WAITING | D3 one-cell manifest fix (row 6 should say week 5) | harmless; needs the OK to edit pff_imports |

**Watch items** (check the trigger, never build ahead of it):

| ID | trigger |
|---|---|
| W1 | 2026 pass volume: if starters still beat their attempts by over 5% in weeks 9+, test volume recency (M2) |
| W3 | TE touchdowns over projection again in 2026 -> re-check the TE TD level |
| W4 | RB TDs leaning on expected TDs: re-run `scripts/eval_td_rb_followup.py` with 2026 added |
| W5 | injured-teammate redistribution: if volume gainers are still under in 2026, test strength 1.25-1.5 on 2023-2026 |
| W6 | backup-TE fixes: re-run the TE-room harness on 2023-2026 after the season |
| W7 | lone lead back: in the ledger, do lead backs out-score their carries when a backup sits? |
| W8 | line routing: does the back the routing picks play? |
| W9 | TE1 targets drift under late: if TE1s are under on targets and points in the second half, find the mechanism |
| W10 | week 1 receiving yards high: re-check after 2026 with the opening-week flags |
| M16 | QB passing yards in weeks 9-17: test only if 2026 repeats the pattern |
