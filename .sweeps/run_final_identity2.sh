#!/usr/bin/env bash
# Wave 2 end-to-end check: the wave-2 starting point (tag retire-flags-wave2-base, as data/_wp_ref.py) against the final code, each
# scenario built back to back so live inputs cannot drift between the pair. Efficiency keys were removed from the explanation payload
# on purpose; they are the only keys ignored.
cd /e/NFLScholar || exit 2
export IDENTITY_IGNORE_KEYS=efficiency_denominator,efficiency_rate,efficiency_evidence,efficiency_matchup_multiplier,efficiency_defense_estimator
rm -rf .sweeps/identity/finalref2 .sweeps/identity/finalcur2
for i in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14; do
  WP_MODULE=data._wp_ref python .sweeps/board_identity.py build finalref2 $i
  python .sweeps/board_identity.py build finalcur2 $i
done > .sweeps/identity_final2.log 2>&1
python .sweeps/board_identity.py compare finalref2 finalcur2 > .sweeps/identity_final2_cmp.log 2>&1
echo done >> .sweeps/identity_final2_cmp.log
