#!/usr/bin/env bash
# Run every check of the paper and write each output to results/<name>.out.txt.
#   bash run_all.sh            the SageMath scripts (needs `sage` on the PATH)
#   bash run_all.sh --lean     also compile the Lean modules and run the axiom audit
#                              (needs `lake build` done first)
#   JOBS=4 bash run_all.sh     run the Sage scripts in parallel
# A Sage script passes when it exits 0 and prints "All checks passed." A summary is printed at the end;
# the run fails (exit 1) if any check fails or if sage is not found.
set -u
cd "$(dirname "$0")"
JOBS="${JOBS:-1}"
pass=0; fail=0; failed=()

if command -v sage >/dev/null; then
  ls code/sage/*.sage | xargs -P "$JOBS" -I{} bash -c \
    'f={}; n=$(basename "$f"); sage "$f" > "results/$n.out.txt" 2>&1; echo "$n exit=$?" > "results/$n.status"'
  for f in code/sage/*.sage; do
    n=$(basename "$f")
    if grep -q "exit=0" "results/$n.status" && grep -q "All checks passed" "results/$n.out.txt"; then
      pass=$((pass+1)); echo "PASS $n"
    else fail=$((fail+1)); failed+=("$n"); echo "FAIL $n"; fi
    rm -f "results/$n.status"
  done
else
  echo "sage not found: Sage scripts NOT run (their last outputs are in results/); run INCOMPLETE"
  fail=$((fail+1)); failed+=("sage-not-found")
fi
nsage=$(ls code/sage/*.sage | wc -l)
if command -v sage >/dev/null && [ "$pass" -ne "$nsage" ]; then
  echo "expected $nsage Sage passes, got $pass: run INCOMPLETE"
fi

if [ "${1:-}" = "--lean" ]; then
  for f in code/lean/*.lean; do
    name="$(basename "$f")"; [ "$name" = AxiomCheck.lean ] && continue
    out="results/$name.out.txt"
    if lake env lean "$f" > "$out" 2>&1 && ! grep -q "sorry\|error\|warning" "$out"; then
      [ -s "$out" ] || echo "(no diagnostics: compiled clean)" > "$out"
      pass=$((pass+1)); echo "PASS $name"
    else fail=$((fail+1)); failed+=("$name"); echo "FAIL $name"; fi
  done
  out="results/AxiomCheck.lean.out.txt"
  if lake env lean code/lean/AxiomCheck.lean > "$out" 2>&1 && grep -q "RESULT: PASS" "$out"; then
    pass=$((pass+1)); echo "PASS AxiomCheck.lean"
  else fail=$((fail+1)); failed+=("AxiomCheck.lean"); echo "FAIL AxiomCheck.lean"; fi
fi

echo "----"
echo "passed: $pass   failed: $fail"
[ $fail = 0 ] || { echo "failed: ${failed[*]}"; exit 1; }
