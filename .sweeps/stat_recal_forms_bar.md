# v2_stat_recal_own_history - is the shipped form the best? Bar set 2026-11-01, before the forms run

Rows: deep-audit panel, played, weeks 3-17, p_points >= 3, QB = projected starter, the 13 (position, stat) pairs in
STAT_RECAL_OWN_HISTORY, rows where the shipped baseline exists (identical rows for every form).

Forms (k / coefficients fit held out by season on 2021-2025; 2026 fit on 2021-2025):
  F1  shipped: b = s2d after 3 games else last season after 4; b + k (p - b); asym where the verdict chose it.
  F2K blended baseline: b = (g s2d + K ps) / (g + K) when last season has 4+ games, else s2d (3+ games); K = 3, 6, 12.
  F3  F1 plus an intercept: b + k (p - b) + c.
  F4  the prop engine's form: y = a0 + a1 p + a2 s2d + a3 l3 + a4 ps (+ missing flags), per position/stat.
  F5  F1 with its own k for weeks 3-8 and 9-17.
  F6  F1 with its own k by baseline source (season to date vs last season).

Score: per (position, stat, season) MSE gain vs the board; the form's score is the mean gain over the 13 stats.
A form replaces F1 only if its mean gain beats F1's pooled over 2021-2025 AND in >= 4 of 5 seasons AND its 2026
mean gain is not below F1's by more than 0.5 points. If several pass, the largest pooled mean gain wins.

Also checked: rows where pulled receptions end up above pulled targets (should be ~none).

## Addendum (after the forms run: F4 won, pooled 2.95 vs F1 1.86, 5 of 5 seasons, 2026 4.18 vs 1.58)
Two extensions of F4, set before running them: F4P (separate fits for weeks 3-8 and 9-17) and F4B (F4 plus the blended
baseline, K = 6, as one more input). One replaces F4 only on the same rule: mean gain beats F4 pooled AND in >= 4 of 5
seasons AND 2026 not below F4's by more than 0.5. Also: F4's coefficients by held-out fold must keep their signs.

## Addendum 2 (F4B beat F4: pooled 3.13 vs 2.95, 5 of 5, 2026 4.60 vs 4.18; F4's last-3 coefficient flips sign by fold
on 5 stats, |coef| <= 0.11)
Set before running: F4B_noL3 (F4B without the last-3 input and its flag). It is used instead of F4B if its pooled mean
gain is within 0.05 of F4B's and its 2026 mean gain within 0.2, since it drops the input whose sign is not stable. Then the
chosen form's coefficients by fold are listed; any other input that flips sign with |coef| > 0.05 is reported.

## Result: F4B chosen for weeks 3-17 (F4B_noL3 pooled 3.04 vs 3.13: last 3 stays). Reported: s2d / last-season / blend
coefficients trade sign across folds on several stats (they overlap); held-out gains are steady.

## Edges (weeks 1, 2, 18), set before running
Per window, forms F1 (one k) and F4B, each fit held out by season on that window's rows (2021-2025; 2026 on 2021-2025).
Form per window = F4B unless F1's mean gain over the 13 stats beats it pooled. A (position, stat) goes in a window only if
that form's gain is > 0 pooled and in >= 4 of 5 seasons. 2026 weeks 1-2 are reported, with a player bootstrap interval for
the 2026 gain and the 2021-2025 season-to-season spread, to judge whether 2026 was noise.

## Implementation check (after the emit): rows with no game yet this season in weeks 3-17 (~21 per stat, players back
from injury) lose badly under F4B held out (-14% to -116%; F1 about 0). Weeks 3-17 now require 1+ game this season; F4B is
re-fit on those rows (no missing-season flags left). Re-scored F1 vs F4B on exactly those rows; F4B stays if it still wins
by the same rule. Week 2's no-game-yet rows checked the same way.
