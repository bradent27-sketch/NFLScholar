# v2_rain_adjustment: rain on the stat line (2026-12-05)

The user saw the week 13 WAS@TEN board with heavy rain forecast and the projections barely moved. Today's weather step
(`v2_weather_adjustment`) is wind only. Rain was shown in the board's Precip column but never entered a projection.
Study `.sweeps/weather_rain_2026-12-05/rain_effect.py` (recorded weather, 66 rain games 2020-2025): after the betting
total and wind, rain games had -11% passing yards and +8% rush attempts. The props market priced WAS@TEN that way, but
the model didn't.

## Design (fixed before any outcome was looked at)

- **Rain input:** the Open-Meteo forecast of precipitation over the 3 hours after kickoff
  (`data/weather.open_meteo_game_precip`). Backtests read Open-Meteo's archive of past forecasts
  (`scripts/build_precip_archive.py` writes `data/cache/game_precip_archive.parquet`), never the rain that fell.
- **Wet** means the forecast is at least 1.0 mm over the window, i.e. steady rain through the game. Snow counts by its
  water and is not fitted on its own because there are too few snow games.
- **Where the step sits:** on the finished stat line, after the stat recal and before receiving-yards coherence, and
  scored by `v2_points_from_stat_line`. The recal re-predicts each stat partly from the player's own history, so a
  multiplier placed upstream would be diluted. The factors are measured on the finished board, so they apply there.
- **Factors:** three team-level factors. Each is sum(actual) / sum(projected) on wet-forecast games, divided by the same
  ratio on dry outdoor games. They are measured on the shipped model's board for 2022-2025 weeks 3-17 (the 2026-12-01
  harness run, arm `variant:noqwr`).
  - **Pass yards:** from the QB passing_yards line. Applied to QB passing_yards and to WR/TE/RB receiving_yards.
  - **Pass volume:** from the QB passing_attempts line. Applied to QB passing_attempts and passing_completions, and to
    WR/TE/RB targets and receptions.
  - **Rush volume:** from the RB rushing_attempts line (the team's RBs). Applied to RB rushing_attempts.

  A factor is used only if its 95% game-bootstrap CI excludes 1.0. Otherwise it stays 1.0. TDs are left alone because
  they are too noisy per game.
- **Revised before any outcome was seen (same day):** the first draft fitted nine position-by-stat factors. The archive
  and the lead-time pull then showed how rare wet forecasts are: 11 of 338 outdoor games in 2024-2025, so about 22 in
  2022-2025. That is too few games for nine tests, so the draft became three team-level factors. Team-level factors also
  keep a QB and his receivers cut alike.
- **Lead time** (`.sweeps/weather_rain_2026-12-05/lead_time_check.py`, Open-Meteo previous runs, 338 games 2024-2025):
  a wet call made 1 day ahead held on game day in 5 of 16 games, 2 days ahead in 7 of 26, 5 days ahead in 0 of 7. The
  factors are fitted on game-day archived forecasts, so they describe the final pre-kickoff board. An early-week board's
  rain read is much weaker.

## Bar (written before the evaluation run)

Baseline: the model as shipped (DEFAULT_FEATURES).

1. **Out of sample.** Fit the factors leaving each 2022-2025 season out and apply them to the held-out season. Then
   fit on 2022-2025 and apply to 2026 weeks 3-10. On the played rows in wet-forecast games, the pooled leave-one-out
   check needs:
   - lower pooled fantasy-point RMSE than the baseline, and
   - lower RMSE for QB passing_yards and for WR/TE receiving_yards.

   The 2026 weeks 3-10 holdout is reported but not gated, since it has only a handful of wet games.
2. **Full harness** (`scripts/run_guarded_harness.py`, 2022-2025 weeks 3-17, the flag against DEFAULT): no START scope
   may come out as a significant regression under harness_v2's rule. "Inconclusive" overall is expected and is not a
   fail: the flag touches about 5% of games.
3. **Mechanism ran.** On wet-forecast rows of the harness board, the variant/base ratio of each fitted stat equals its
   factor within 0.5%, and dry or indoor rows are unchanged.

The flag counts as a win only if it passes 1, 2 and 3. Shipping it into DEFAULT_FEATURES is the user's decision. A
shipped flag also joins POST_CALIBRATION_FEATURES, because it acts after the points line, and the test that pins that set
has to be updated too.

## Results

**Archive** (`scripts/build_precip_archive.py`): 1,165 played outdoor games, 2020-2026 weeks 1-17.
- The game-day forecast catches about half of real rain. Of the 58 games forecast at 1 mm or more (2020-2025), 25 had
  rain in the recorded weather text. Of the 62 recorded rain games, 30 were forecast completely dry.
- Wet-forecast games are rare: 10, 14, 7 and 4 in 2022-2025. On the harness board (weeks 3-17) that leaves 30 wet games,
  580 dry outdoor games and 285 indoor games.

**Fit** (`.sweeps/weather_rain_2026-12-05/residual_by_rain.txt`, 2022-2025, 95% CI):

| factor | estimate | 95% CI | verdict |
|---|---|---|---|
| pass yards | 0.941 | [0.852, 1.041] | stays 1.0 |
| pass volume | 0.995 | [0.920, 1.079] | stays 1.0 |
| rush volume (RB carries) | 1.064 | [1.000, 1.120] | kept, only just |

- The pass-yards estimate points the way the recorded-weather study did (−11%), at about half the size. That fits a
  forecast that catches half the rain. Thirty games cannot separate −6% from zero.
- `RAIN_STAT_FACTORS = {'RB': {'rushing_attempts': 1.064}}`. Carries score nothing in Full PPR, so the kept factor moves
  no fantasy points.

**Bar 1, out of sample:**
- Leave-one-season-out (621 wet rows): points RMSE 5.876 → 5.867, QB passing yards 82.09 → 81.29, WR/TE receiving
  yards 24.97 → 24.93. All of this comes from the one fold (2023 held out) whose fit kept pass yards at 0.913. The other
  three folds kept only carries.
- 2026 weeks 3-10 holdout (6 wet games, 131 rows): no change, since only carries move.
- So the procedure nominally passes, but the factor set it ships moves no points. The pass gains came from a factor
  the full fit does not keep.

**Carries, out of sample** (informational, added after the fit and not part of the bar): RB rushing_attempts RMSE
4.883 → 4.863 leaving each season out, and 5.229 → 5.105 on 2026 weeks 3-10.

**Bars 2 and 3:**
- One-week build, 2022 week 12 (`mechanism_check_2022_wk12.txt`). With the flag on, only the RBs of the four
  wet-forecast teams moved (CHI, CLE, NYJ, TB): 12 rows, carries exactly ×1.064. Every other stat was unchanged, and so
  was every Model Proj Pts value. Bar 3 passes.
- The full harness was not run. It scores fantasy points, and the shipped factors cannot move a point, so bar 2 passes
  by construction. Two hours of compute would have shown nothing.

**SHIPPED 2026-12-06, the user's call** (DEFAULT_FEATURES = 89): "for the wet weather i want to add in passing yards and
rb carries in, while the passing yards includes zero, i think that is a relatively clear movement, especially in a small
sample".
- `RAIN_STAT_FACTORS`: team pass yards ×0.941 (QB passing_yards; RB/WR/TE receiving_yards) and RB carries ×1.064.
- The pass-yards factor did **not** pass the CI rule set beforehand. It ships on the user's judgment, with the recorded-
  weather study and the market pointing the same way.
- Out of sample for this form (`residual_by_rain.txt` section 5):
  - Each 2022-2025 season left out (pass-yards fits 0.913-0.978): points RMSE 5.876 → 5.862, QB passing yards
    82.09 → 80.88, WR/TE receiving yards 24.97 → 24.85, RB carries 4.883 → 4.849.
  - 2026 weeks 3-10: points 5.492 → 5.458, QB passing yards 86.85 → 79.43, receiving yards 27.23 → 26.69.
- One-week build, 2022 week 12: only the four wet teams moved. QB passing yards and every receiver's receiving yards
  were exactly ×0.941 (coherence did not pull them apart), RB carries ×1.064, and 35 point totals dropped.
- A finished week missing from the archive is now fetched on first use (`archived_game_precip`), so the app and the
  ledger never stop on the newest week.
- **Harness regression check, bar 2 passes** (`.sweeps/run_rain_adjustment.bat`; logs
  `.sweeps/harness_rain_adjustment_2022-2025_wk3-17.log` and `_2026_wk3-10.log`). It's an ablation: base = DEFAULT, and
  the variant removes the flag, so a positive Δ means removing the flag hurts.

  | window | START-ALL RMSE (with → without) | worst START scope for the flag | verdict |
  |---|---|---|---|
  | 2022-2025 wk 3-17 (n=8142) | 7.438 → 7.439, Δ+0.001 CI[−0.001, +0.003] | none: all four positions Δ ≥ 0 | INCONCLUSIVE, Holm p 0.38-0.41 |
  | 2026 wk 3-10 (n=1081) | 7.482 → 7.486, Δ+0.003 CI[−0.002, +0.011] | none: QB Δ+0.005 and TE Δ+0.009 (both CIs above 0) | INCONCLUSIVE, Holm p ≥ 0.25 |

  - No START scope gets better when the flag is removed, in either window.
  - In 2026, removing the flag makes START-QB and START-TE worse, and both CIs are above 0. They do not survive the Holm
    correction, because only 6 games were wet.
  - Removing the flag raises START-ALL bias by about 0.01 points (+0.040 → +0.049 in 2022-2025). So the rain cut trims
    a slight over-projection; it doesn't create an under-projection.
  - The overall effect is small, as expected: the flag touches about 5% of games.

**Earlier verdict (2026-12-05), superseded:** the flag was kept off, pending the user's decision. A forecast-based rain cut on passing or receiving is
not supported at the pre-set bar with 30 wet games. What survives is a small RB-carries bump that moves no points. At
about 8 wet-forecast games a season, the pass-yards CI needs several more seasons before −6% could be told apart from
zero. Re-fit with `python scripts/build_precip_archive.py <season>` and `residual_by_rain.py`.

**This week (2026 week 13, live forecast 2026-12-05 evening):** WAS@TEN reads 0.7 mm over the game window, which is not
wet. Nashville's heavy band peaks at 24.8 mm in the hour ending 15:00 UTC (9 AM CT) and ends around kickoff. The board's
Precip column reads only the hour ending at kickoff (3.2 mm), which is why it shows heavy_rain. Wet games this week: HOU@PIT 7.6 mm,
CIN-CLE 1.5, JAX@CHI 1.4.
