#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD_DIR="$(mktemp -d)"
trap 'rm -rf "$BUILD_DIR"' EXIT

clang -O2 -std=c99 -Wall -Wextra -Werror \
  "$ROOT/c_kernel/sim_kernels.c" \
  -o "$BUILD_DIR/sim_kernels"

python3 "$ROOT/oracle/cpu_oracle.py" \
  --root "$ROOT" \
  --sim-bin "$BUILD_DIR/sim_kernels" \
  --out-receipt "$ROOT/evidence/cuda_01_receipt.json"

python3 "$ROOT/oracle/cpu_oracle.py" \
  --root "$ROOT" \
  --sim-bin "$BUILD_DIR/sim_kernels" \
  --out-receipt "$BUILD_DIR/receipt_run2.json"

diff -u "$ROOT/evidence/cuda_01_receipt.json" "$BUILD_DIR/receipt_run2.json"

python3 -m unittest discover -s "$ROOT/tests" -v

shasum -a 256 \
  "$ROOT/kernel_src/integer_parity_kernels.rs" \
  "$ROOT/c_kernel/sim_kernels.c" \
  "$ROOT/oracle/cpu_oracle.py" \
  "$ROOT/tests/test_cuda_01_parity.py" \
  "$ROOT/check.sh" \
  "$ROOT/evidence/cuda_01_receipt.json"
