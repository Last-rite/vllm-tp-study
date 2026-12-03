#!/usr/bin/env bash
# Rebuild every executor summary in results/kv/e3 from the raw runs CSVs (standard-library Python only)
# and compare with the committed JSON. Usage: bash scripts/kv_reproduce_e3.sh [--write]
set -euo pipefail
cd "$(dirname "$0")/.."
X=results/kv/executor; E=results/kv/e3
OUT=$(mktemp -d); trap 'rm -rf "$OUT"' EXIT
r() { echo "$X/runs_$1.csv"; }
build() {   # name, args...
  local name=$1; shift
  python3 "$@" > "$OUT/$name"
}
build summary_test_513554.json analysis/kv_e3_summary.py "$(r e3-test-o0_20261202-235342_513554)" --replicate "$(r e3-test-o0_20261202-193924_513187)"
build summary_test_513672.json analysis/kv_e3_summary.py "$(r e3-test-o0_20261203-012909_513672)" --replicate "$(r e3-test-o0_20261202-235342_513554)"
build summary_test_514570.json analysis/kv_e3_summary.py "$(r e3-test-o0_20261203-143316_514570)" --replicate "$(r e3-test-o0_20261202-235342_513554)" \
      --decisions $E/n42_lock_test_decisions.json --baseline-policy metadata
build summary_test_514937.json analysis/kv_e3_summary.py "$(r e3-test-o0_20261203-165941_514937)" --replicate "$(r e3-test-o0_20261203-143316_514570)" \
      --decisions $E/n42_lock_test_decisions.json --baseline-policy metadata
build summary_swap_514589.json analysis/kv_e3_summary.py "$(r e3swap-test-o0_20261203-144950_514589)" --replicate "$(r e3-test-o0_20261203-143316_514570)"
build summary_swap_514831.json analysis/kv_e3_summary.py "$(r e3swap-test-o0_20261203-155013_514831)" --replicate "$(r e3-test-o0_20261203-143316_514570)"
build summary_pad8_514826.json analysis/kv_e3_summary.py "$(r e3-test-o0_20261203-153216_514826)" --replicate "$(r e3-test-o0_20261203-143316_514570)"
build curve_514813.json analysis/kv_curve_summary.py "$(r curve_20261203-152806_514813)"
if [ "${1:-}" = "--write" ]; then cp "$OUT"/*.json "$E"/; echo "wrote $(ls "$OUT" | wc -l) summaries to $E"; exit 0; fi
fail=0
for f in "$OUT"/*.json; do
  if cmp -s "$f" "$E/$(basename "$f")"; then echo "ok    $(basename "$f")"; else echo "DIFF  $(basename "$f")"; fail=1; fi
done
exit $fail
