#!/usr/bin/env bash
# cuda-crust full check: re-run everything the receipts claim.
#
#   1. the Lean model elaborates under the pinned Lean (exit 0);
#   2. model/cuda.py's embedded MODEL_LEAN matches model/Cuda.lean;
#   3. the Python mirror agreement tests pass;
#   4. every specs/*.obligations.json matches a fresh local compile;
#   5. every receipts/*.receipt.json matches a fresh kernel prove
#      (which also re-derives summary.verified from the new runs).
#
# Exits nonzero if any step fails. Model-level checks only: nothing
# here touches a GPU, a driver, or any deployed program.
set -u
cd "$(dirname "$0")"
export CRUST_HOME="${CRUST_HOME:-$HOME/workspace/dionysus-lang}"
LEAN="${CRUST_LEAN:-$HOME/.elan/bin/lean}"
fail=0

echo "== 1. Lean model elaboration ($($LEAN --version | head -1))"
"$LEAN" model/Cuda.lean || fail=1

echo "== 2. MODEL_LEAN sync (model/cuda.py vs model/Cuda.lean)"
python3 - <<'PY' || fail=1
import importlib.util
from pathlib import Path
spec = importlib.util.spec_from_file_location("cuda_model", "model/cuda.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
lean = Path("model/Cuda.lean").read_text(encoding="utf-8")
assert m.MODEL_LEAN == lean, "MODEL_LEAN in model/cuda.py has drifted from model/Cuda.lean"
print("MODEL_LEAN matches model/Cuda.lean")
PY

echo "== 3. Python mirror agreement tests"
python3 model/test_mirror.py || fail=1

echo "== 4. Obligations manifests match a fresh compile"
python3 specs/compile_obligations.py --check || fail=1

echo "== 5. Receipts match a fresh kernel prove"
python3 tools/prove.py --check || fail=1

if [ "$fail" -ne 0 ]; then
  echo "CHECK FAILED"
  exit 1
fi
echo "ALL CHECKS PASSED"
