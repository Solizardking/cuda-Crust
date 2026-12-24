<!-- SPDX-License-Identifier: Apache-2.0 -->

# CUDA-04: Crust-to-GPU Research Bridge

Research bridge artifacts for [`Solizardking/Crust#366`](https://github.com/Solizardking/Crust/issues/366), scoped strictly to `research/cuda-04-crust-gpu-bridge/`. No upstream files are modified.

> **Claim Ceiling (`model_and_cpu_oracle_only`):**
> - **No real GPU execution was performed** (`gpu_execution.status = "not_run"`).
> - **No claim of general native Crust GPU compilation** is made (`native_crust_gpu_compilation = "not_claimed"`).
> - All checks in this directory are offline: canonical-LF SHA-256 pinning, symbol correspondence checks, Z3 5.5.0 SMT obligations over bounded integer domains, and a pure-Python 1D thread-grid CPU reference oracle.

## Pinned Revisions

| Repository / File | Revision / Line | Canonical-LF SHA-256 |
| --- | --- | --- |
| `Solizardking/cuda-Crust` | `42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e` | (pinned base commit) |
| `cuda-oxide/examples/safe_vecadd/src/main.rs` | `L43–L56` `vecadd_mut_slice` (`fn` `L50`), `L97–L109` `scale_bias_prefix` (`fn` `L104`), `L114–L127` `gather_quad_last` (`fn` `L121`) | `a60504400fb58b87d30fbdda67d4d2ead0745c22e6c8f059c100aaffa9981091` |
| `cuda-repr/src/lib.rs` | `L32` `DeviceRepr<Inner>`, `L36` `Wrapping<T>` impl | `afcff0a89057e6fc230ede11003b07869d18412f4336776bb0dd65ac7f6427c4` |
| `Solizardking/Crust` (`compiler/` & `crust.py`) | `c8009ac2f029bca4f25b2b2aa874b8e5f329ecc9` | `751d61cc2157a129e26faf2d4cfed8367978df1e9f2962b4eb606daec99fc041` (`crust.py`) |

## Frozen Domain Constants

| Constant | Value | Note |
| --- | --- | --- |
| `BLOCK_DIM` | `256` | 1D thread block width |
| `MAX_GRID` | `65535` | Maximum 1D block count bound for `G1`, `G2`, `G8` |
| `MAX_LEN` | `16777216` (`2^24`) | Maximum logical length bound |
| `MAX_VAL` | `1000000` (`10^6`) | Maximum element value |
| `MAX_SCALE` | `1000` | Maximum affine scale factor |
| `MAX_BIAS` | `1000000` (`10^6`) | Maximum affine bias term |
| `U64_MAX` | `18446744073709551615` (`2^64 - 1`) | Unsigned 64-bit upper bound |
| `SEED` | `20261224` | Deterministic `SplitMix64` PRNG seed |

> Note on `MAX_GRID` vs `MAX_LEN`: `ceil(MAX_LEN / BLOCK_DIM) = 65536 = MAX_GRID + 1`. Obligations `G1`/`G2`/`G8` quantify over `0 <= grid_dim <= MAX_GRID` (covering up to `16,776,960` elements), while `G3` verifies the algebraic ceiling grid witness `(elem // 256, elem % 256)` for all `0 <= elem < len <= MAX_LEN`.

## Bridge Artifacts & Correspondence

| Artifact | Role | Expected Symbols |
| --- | --- | --- |
| `model/gpu_bridge_kernel.crust` | Bounded Crust arithmetic/index model | `launch_gid`, `in_bounds_1d`, `vecadd_elem`, `affine_prefix_elem`, `gather4_base`, `gather4_sum_elem`, `cover_block`, `cover_thread` |
| `kernel/bounded_bridge_kernel.rs` | Bounded `u64` Rust kernel mirror (not compiled/executed on GPU) | `vecadd_u64_mut_slice`, `affine_prefix_u64`, `gather4_sum_u64` |
| `spec/correspondence_map.json` | Machine-readable mapping from Crust symbols to kernel and upstream references | All Crust and kernel symbols above |
| `oracle/run_bridge_check.py` | Independent CPU reference oracle + Z3 5.5.0 verifier | Emits `cuda-crust/cuda-04-receipt/v1` (LF-only JSON) |
| `receipts/cuda-04-receipt.json` | Final generated verification receipt | Generated after running `oracle/run_bridge_check.py` |

### Artifact Canonical-LF SHA-256 Digests

| File | Bytes | `sha256_lf` |
| --- | ---: | --- |
| `research/cuda-04-crust-gpu-bridge/model/gpu_bridge_kernel.crust` | `8,110` | `701eb3fc3c3ea3dfb83c453760a007f10f6160f26d62a014863a27a15cf6b259` |
| `research/cuda-04-crust-gpu-bridge/kernel/bounded_bridge_kernel.rs` | `6,147` | `2024981d61be5a7f0609ac36a15bfebb34e70590eeee29bfe6eceacdb6669db4` |
| `research/cuda-04-crust-gpu-bridge/spec/correspondence_map.json` | `10,142` | `34d2e4cb3a60fe905269292267e911af60c4a3d7e59f18ebddf97f2965ca0345` |
| `research/cuda-04-crust-gpu-bridge/oracle/run_bridge_check.py` | `31,114` | `20c4f6a5f4e54e3b478240dafd2c90f78e26a0de19822d4b245085e580c6b358` |
| `research/cuda-04-crust-gpu-bridge/receipts/cuda-04-receipt.json` | `6,980` | `2e4ec8f0d10a7e0eb158eb37b3fdfae5e5735d241d5b86b888072558c2ddd84a` |
| `research/cuda-04-crust-gpu-bridge/NOTICE` | `1,709` | `8eaafdef7d3e4732a9240b08e9553f044b09e076ae8ea8695e2665b255d4071c` |

Pinned `Solizardking/Crust@c8009ac2f029bca4f25b2b2aa874b8e5f329ecc9` compiler check on `model/gpu_bridge_kernel.crust` (note: legacy root `crust.py` is P0 policy-only and rejects `fn` modules): `python3 -B -m compiler check` exited `0` (`ok`), `compile --target ir-json` emitted `21` functions (`crust/ir/v1`), `compile --target python` emitted `5,526` B, `compiler.codegen_lean.generate_checked_module` emitted `385` Lean lines (`14,245` B), and `27/27` `compiler.interp.call` sanity assertions passed.

Two consecutive runs of `oracle/run_bridge_check.py` produced byte-identical `receipts/cuda-04-receipt.json` (`6,980` B, `0` CR bytes across all files).

## Verification Design

### 1. Z3 5.5.0 Universal Safety Obligations (`unsat`)

Run with deterministic seeds (`sat.random_seed=0`, `smt.random_seed=0`):

- `G1_gid_range_and_u64_safe`: `0 <= block_idx < grid_dim <= MAX_GRID`, `0 <= thread_idx < 256` implies `0 <= gid < grid_dim * 256 <= U64_MAX`.
- `G2_disjoint_writes_injective`: distinct valid `(b1, t1) != (b2, t2)` imply `gid(b1, t1) != gid(b2, t2)`.
- `G3_writes_all_elems_surjective`: for `grid_dim = (len + 255) // 256` and `0 <= elem < len <= MAX_LEN`, witness `(elem // 256, elem % 256)` covers `elem`.
- `G4_vecadd_no_oob_and_bounded`: `a_len, b_len >= c_len`, `gid < c_len`, values `<= MAX_VAL` imply in-bounds reads and `0 <= a + b <= 2 * MAX_VAL <= U64_MAX`.
- `G5_affine_prefix_no_oob_and_bounded`: `a_len, c_len >= n`, `gid < n`, bounded inputs imply in-bounds access and `0 <= a * scale + bias <= MAX_VAL * MAX_SCALE + MAX_BIAS <= U64_MAX`.
- `G6_gather4_no_oob_and_u64_safe`: `x_len >= 4 * out_len`, `out_len <= MAX_LEN`, `gid < out_len`, `0 <= lane <= 3` imply `0 <= 4 * gid + lane < x_len` and `4 * gid + 3 <= U64_MAX`.
- `G7_gather4_sum_bounded`: four values `<= MAX_VAL` imply `0 <= x0 + x1 + x2 + x3 <= 4 * MAX_VAL <= U64_MAX`.
- `G8_inactive_thread_noop`: `gid >= active_len` implies the active guard is false (no write occurs).

### 2. Negative Fault Checks (`F1`–`F4`)

For cross-environment determinism, arbitrary solver-chosen `sat` models are **never** serialized into the JSON receipt. Every negative fault check executes three independent steps:

1. Unconstrained Z3 `sat` existence proof over the fault domain (model discarded).
2. Pinned minimal canonical tuple Z3 `sat` check.
3. Independent Python `int` replay verifying the exact fault predicate.

Faults checked:

- `F1_undersized_grid_misses_writes_all`: canonical `(grid_dim=1, len=257, elem=256)`.
- `F2_unbounded_thread_idx_breaks_disjointness`: canonical `(b1=0, t1=256, b2=1, t2=0, gid=256)`.
- `F3_gather4_off_by_one_oob`: canonical `(out_len=1, x_len=3, gid=0, lane=3, idx=3)`.
- `F4_affine_overflow_without_domain_cap`: canonical `(a_val=4294967296, scale=4294967296, bias=0)`.

### 3. Independent CPU Reference Oracle

Implemented in pure Python (no Z3 dependency) over full 1D thread grids (`block_dim = 256`):

- Boundary suite: lengths `[0, 1, 2, 255, 256, 257, 511, 512, 513]`, including exact-fit and oversized scratch buffers for `affine_prefix_u64` with per-slot sentinels verifying tail indices `>= n` remain untouched.
- Deterministic `SplitMix64(20261224)` corpus: `120` random cases (`len` in `[1, 600]`, > 30,000 total simulated threads).
- Checks: `0` OOB reads/writes, `0` write collisions, `0` inactive writes, `0` coverage misses, and `0` parity mismatches against sequential CPU reference arrays.

## Reproduction Commands

Requires Python 3.10+ and `z3-solver==5.5.0` (optional only when passing `--skip-z3`).

```sh
# Full verification (upstream pins + symbol checks + Z3 5.5.0 + CPU oracle)
python3 research/cuda-04-crust-gpu-bridge/oracle/run_bridge_check.py \
  > research/cuda-04-crust-gpu-bridge/receipts/cuda-04-receipt.json

# CPU oracle + pin/symbol checks only (records smt_verification.status = "not_run")
python3 research/cuda-04-crust-gpu-bridge/oracle/run_bridge_check.py --skip-z3
```

Receipt determinism rules: canonical-LF (`\n`) output only, sorted JSON keys, no timestamps, no host OS / Python / Z3 patch version strings (pinned externally as Python 3.10+ and `z3-solver==5.5.0`), no absolute local filesystem paths, and no arbitrary solver-chosen `sat` models.

## Limitations & Review Status

- **No GPU execution:** Neither `rustc`, `nvcc`, PTX lowering, nor CUDA device execution was run.
- **No general Crust-to-GPU compilation:** Only bounded scalar/index arithmetic models for three kernels are modeled and cross-checked.
- **Integer vs. floating-point semantics:** Upstream `safe_vecadd` kernels operate on `f32` (including IEEE-754 `.rn` intrinsics); this bridge models bounded `u64` integer counterparts to keep SMT and CPU parity exact.
- **Independent review:** Pending external human/maintainer review on `Solizardking/Crust#366`.

## Attribution & AI Disclosure

See [`NOTICE`](./NOTICE) for Apache-2.0 upstream attribution (`NVIDIA CORPORATION & AFFILIATES`, `cuda-oxide`, `cuda-repr`) and bridge contributor licensing.

**AI disclosure:** These bridge scripts, documentation, and verification artifacts were drafted with AI coding-assistant support and checked programmatically via Z3 5.5.0 and the deterministic Python CPU reference oracle.
