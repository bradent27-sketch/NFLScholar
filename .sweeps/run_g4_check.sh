#!/usr/bin/env bash
cd /e/NFLScholar || exit 2
export IDENTITY_IGNORE_KEYS=efficiency_denominator,efficiency_rate,efficiency_evidence,efficiency_matchup_multiplier,efficiency_defense_estimator
rm -rf .sweeps/identity/g4ref .sweeps/identity/g4cur
for i in 0 6 12; do
  WP_MODULE=data._wp_ref python .sweeps/board_identity.py build g4ref $i
  python .sweeps/board_identity.py build g4cur $i
done > .sweeps/identity_g4.log 2>&1
python .sweeps/board_identity.py compare g4ref g4cur > .sweeps/identity_g4_cmp.log 2>&1
echo done >> .sweeps/identity_g4_cmp.log
