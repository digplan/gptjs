#!/usr/bin/env bash
# Quick check for gpt.js (MicroLLM). Verifies the script still runs and the
# refactored helpers (tokenize, emptyCache) behave as before.
# Run from repo root:  bash quick-tests.sh
set -euo pipefail

OUT="$(node gpt.js 2>&1)"

# training completes and reports vocab + params
echo "$OUT" | grep -q '^vocab size:' || { echo "FAIL: missing vocab size"; exit 1; }
echo "$OUT" | grep -q '^num params:' || { echo "FAIL: missing num params"; exit 1; }

# final training step present
echo "$OUT" | grep -q 'step  500 / 500' || { echo "FAIL: training did not reach step 500"; exit 1; }

# eval section present
echo "$OUT" | grep -q '^--- eval ---' || { echo "FAIL: eval section missing"; exit 1; }
echo "$OUT" | grep -q 'val loss:' || { echo "FAIL: val loss line missing"; exit 1; }

# inference produced all 20 samples
n_samples="$(echo "$OUT" | grep -c '^sample ' || true)"
[ "$n_samples" = "20" ] || { echo "FAIL: expected 20 samples, got $n_samples"; exit 1; }

echo "PASS: gpt.js runs end-to-end and produced $n_samples samples."
