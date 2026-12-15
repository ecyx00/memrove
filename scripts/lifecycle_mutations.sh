#!/bin/sh
# Four deliberate breaks of the graph code, each in a temp copy; the Hypothesis machine (tests/v3_lifecycle_machine_test.py) must fail the invariant named, and pass on the repo itself.
# Usage: TMPDIR=/path/to/tmp UV_CACHE_DIR=... scripts/lifecycle_mutations.sh   (needs `uv run --offline --with hypothesis`; MAX_EXAMPLES defaults to 200)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
W=$(mktemp -d "${TMPDIR:-/tmp}/lcmut.XXXXXX")
export PYTHONDONTWRITEBYTECODE=1 MAX_EXAMPLES=${MAX_EXAMPLES:-200}
python3 -I - "$ROOT" "$W" <<'EOF'
import shutil, sys
root, w = sys.argv[1:]
G = 'memrove_v3_graph.py'
def mk(name, old, new):
    d = f'{w}/mut_{name}/template/.claude/scripts'
    shutil.copytree(f'{root}/template/.claude/scripts', d, ignore=shutil.ignore_patterns('__pycache__'))
    s = open(f'{d}/{G}').read(); assert old in s, name; open(f'{d}/{G}', 'w').write(s.replace(old, new, 1))
mk('M1', '    alive = {}\n', '    return 0\n    alive = {}\n')                                                       # reopen_edges does nothing -> I2
mk('M2', "    rec['revision'] = rec.get('revision', 1) + 1\n    if prepare:", "    if prepare:")                      # close_record keeps the revision -> I4
mk('M3', "    return n + close_dead_edges(db, today)", "    return n")                                                  # no close_dead_edges -> I1
mk('M4', "    return 'same'\n", "    _event(db, 'promote', new, old, 'supersedes', row, row)\n    return 'same'\n")                # a repair that writes every run -> I5
EOF
bad=0
for pair in M1:I2 M2:I4 M3:I1 M4:I5; do
  m=${pair%%:*}; inv=${pair##*:}
  MEMROVE_REPO="$W/mut_$m" INVARIANTS=$inv uv run --offline --with hypothesis python3 -W ignore "$ROOT/tests/v3_lifecycle_machine_test.py" >"$W/$m.log" 2>&1
  if grep -q "$inv:" "$W/$m.log"; then echo "$m caught by $inv"; else echo "$m NOT caught by $inv (log $W/$m.log)"; bad=1; fi
done
INVARIANTS="I1 I2 I3 I4 I5 I6" uv run --offline --with hypothesis python3 -W ignore "$ROOT/tests/v3_lifecycle_machine_test.py" >"$W/head.log" 2>&1 && echo "repo head: all invariants hold" || { echo "repo head FAILED (log $W/head.log)"; bad=1; }
echo "EXIT=$bad"
exit $bad
