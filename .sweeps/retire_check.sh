#!/usr/bin/env bash
# Static check after a flag-retirement edit: compile, then pyflakes against the pre-retirement baseline (new lines = a problem).
cd /e/NFLScholar || exit 2
FILES="data/weekly_projections.py data/rb_role_allocator.py data/pass_capacity_allocator.py data/rb_carry_budget.py data/qb_volume_blend.py data/loaders.py data/coaching_changes.py"
python -m py_compile $FILES || { echo "COMPILE FAILED"; exit 1; }
python -m pyflakes $FILES 2>&1 | sed 's/:[0-9]*:[0-9]*:/:/' | sort > .sweeps/pyflakes_now.txt
NEW=$(comm -13 .sweeps/pyflakes_base.txt .sweeps/pyflakes_now.txt)
if [ -n "$NEW" ]; then echo "NEW PYFLAKES FINDINGS:"; echo "$NEW"; exit 1; fi
echo "static check clean ($(wc -l < .sweeps/pyflakes_now.txt) baseline warnings)"
