# CUDA-01: GPU Integer Kernel Parity Research Report

**Bounty:** `Solizardking/Crust#363` (`CUDA-01`, activated for `@flowval`)
**Target repository & pinned commit:** `Solizardking/cuda-Crust` @ `42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e`
**Date:** 2026-12-25
**AI disclosure:** Assisted by Gemini / Antigravity. All source code, compiler builds, parity runs, negative controls, determinism diffs, and SHA-256 hashes were executed and verified locally on the pinned host environment below.

---

## 1. Plain Disclosure: Physical GPU Execution Status

> **Physical NVIDIA GPU execution: NOT RUN.**  
> **`cargo oxide` / `nvcc` PTX compilation: NOT RUN.**  
>
> This submission was produced and verified on a **macOS ARM64 (`Darwin 25.3.0 arm64`)** host without an NVIDIA GPU, CUDA toolkit, or Rust/Lean toolchain.
> - `kernel_src/integer_parity_kernels.rs` is a **source-level CUDA-Rust (`cuda-oxide`) kernel specification**; it was not compiled to PTX or executed on a GPU.
> - `c_kernel/sim_kernels.c` is a **compiled host-CPU C99 SIMT grid/block simulator** (`blockDim.x = 256`, `gridDim.x = ceil(n / 256)`, tree-stride block reduction in `int64_t`) executed on CPU and cross-checked against an independent arbitrary-precision Python CPU oracle (`oracle/cpu_oracle.py`).
> - Parity results below therefore establish **cross-language host SIMT-model vs. independent CPU oracle parity** over the declared synthetic corpus — **not** physical GPU machine-code execution, PTX codegen correctness, or a security audit.

---

## 2. Pinned Environment & Toolchain

| Item | Pinned Value |
| --- | --- |
| Upstream repo & commit | `Solizardking/cuda-Crust` @ `42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e` |
| Host OS / arch | `Darwin Markiee.local 25.3.0 arm64` (Apple Silicon) |
| C compiler | `Apple clang version 14.0.3 (clang-1403.0.22.14.1)` (`-O2 -std=c99 -Wall -Wextra -Werror`) |
| Python runtime | `Python 3.9.6` (stdlib only, no third-party dependencies) |
| Corpus PRNG seed | `20261224` (`random.Random(20261224)`) |

---

## 3. Overflow-Avoiding Integer Domains

Both kernels operate over signed 64-bit integers (`i64` / `int64_t`, range `[-2^63, 2^63 - 1]`) with explicit, enforced overflow-avoiding input domains:

1. **Vector addition (`vecadd_i64_bounded`):**
   - Domain: `len(a) == len(b) == n >= 1`, `|a[i]| <= 2^62 - 1`, `|b[i]| <= 2^62 - 1`.
   - Guarantee: `|a[i] + b[i]| <= 2^63 - 2 < 2^63 - 1`, so signed 64-bit addition cannot overflow or wrap.
2. **Bounded block reduction (`block_reduce_sum_i64_bounded`):**
   - Domain: `BLOCK_DIM = 256`, `1 <= n <= 65536` (`<= 256` blocks), `|input[i]| <= 2^46 - 1`.
   - Guarantee: Every per-block partial sum satisfies `|block_sum| <= 256 * (2^46 - 1) < 2^54`, and the final cross-block total satisfies `|total| <= 65536 * (2^46 - 1) = 2^62 - 65536 < 2^63 - 1`, so neither intermediate shared-memory tree steps nor the final sum can overflow.

---

## 4. Deterministic Parity & Negative-Control Results

Executed via `./research/cuda-01-integer-parity/check.sh`:

| Check | Cases / Count | Result |
| --- | ---: | --- |
| `vecadd_i64_bounded` (C99 SIMT simulator vs Python arbitrary-precision oracle) | 8 cases (`n ∈ {1, 7, 255, 256, 257, 513, 1024, 4096}`, 6,409 elements) | **0 mismatches** |
| `block_reduce_sum_i64_bounded` (C99 SIMT tree-stride reduction vs Python oracle) | 8 cases (`n ∈ {1, 7, 255, 256, 257, 513, 1024, 4096}`, 6,409 elements) | **0 mismatches** |
| Two-run determinism diff (`diff -u receipt_run1 receipt_run2`) | 2 clean runs | **Byte-identical** |
| Unit tests (`tests/test_cuda_01_parity.py`) | 3 test methods | **3/3 passed** |
| Negative controls | 6 controls | **6/6 passed** |

### Negative Controls Verified
1. `reject_vecadd_domain_overflow_hazard`: `|x| = 2^62` rejected by both Python oracle (`ValueError`) and compiled C99 simulator (exit code 4).
2. `reject_reduce_domain_overflow_hazard`: `|x| = 2^46` rejected by both Python oracle and compiled C99 simulator.
3. `reject_vecadd_length_mismatch`: mismatched vector lengths (`3` vs `2`) rejected.
4. `catch_mutated_vecadd_element`: `+1` perturbation on a single output element caught as parity mismatch.
5. `catch_dropped_tail_block_at_n_257`: dropping the 257th element (tail block past `BLOCK_DIM = 256`) caught as parity mismatch.
6. `reject_empty_reduce_input`: `n = 0` rejected by both Python oracle and compiled C99 simulator.

---

## 5. Artifact SHA-256 Hashes

| File | SHA-256 |
| --- | --- |
| `research/cuda-01-integer-parity/kernel_src/integer_parity_kernels.rs` | `537e4883704bfa6bbd5fae855aeb24cb42584ede119f399cdbf7aa49263c005d` |
| `research/cuda-01-integer-parity/c_kernel/sim_kernels.c` | `c51625ee93a91c49157f63d70a8fdd874a53ab7253e922b605b3ee1c6f2806b4` |
| `research/cuda-01-integer-parity/oracle/cpu_oracle.py` | `d708e1d6992ba6c3f91cd50b34da6fed8d80f490404e47d45d9085bc77e6fd42` |
| `research/cuda-01-integer-parity/tests/test_cuda_01_parity.py` | `74eeca913ce8e328c77c63bd72ada476e001d51b2c66bf99e2f82574f475d0f0` |
| `research/cuda-01-integer-parity/check.sh` | `a6abc3c84a108a6bf79d6474871636dda1f116287921108eef2c14693f2a9c70` |
| `research/cuda-01-integer-parity/evidence/cuda_01_receipt.json` | `e2484837fa22863776127875a7ba57df070c0c51e5f6e7b24c277f217001c9e1` |

---

## 6. Reproducibility

From the repository root at commit `42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e` (with this PR applied):

```sh
./research/cuda-01-integer-parity/check.sh
```

---

## 7. Upstream Attribution & Scope Limitations

- **Upstream attribution:** This work is an original research contribution targeting `Solizardking/cuda-Crust` (a fork of NVIDIA's `cuda-rust`, Apache License 2.0). All upstream `LICENSE` files and notices in this repository are preserved unchanged; no upstream source code was copied into `research/cuda-01-integer-parity/`.
- **Limitations:** No physical NVIDIA GPU execution, no `nvcc`/`cargo-oxide` PTX/SASS compilation, no Lean 4 `#[verify]` discharge, and no claim of hardware timing, memory-fence behavior, or production readiness.
