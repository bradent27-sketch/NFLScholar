#!/usr/bin/env bash
# End-to-end flag-retirement check (2026-11-03): the original code (retire-flags-base, via data/_wp_ref.py and friends) against the
# final code, each scenario built back to back so live inputs cannot drift between the pair.
cd /e/NFLScholar || exit 2
rm -rf .sweeps/identity/finalref .sweeps/identity/finalcur
for i in 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14; do
  WP_MODULE=data._wp_ref python .sweeps/board_identity.py build finalref $i
  python .sweeps/board_identity.py build finalcur $i
done > .sweeps/identity_final.log 2>&1
python .sweeps/board_identity.py compare finalref finalcur > .sweeps/identity_final_cmp.log 2>&1
echo done >> .sweeps/identity_final_cmp.log
