# PROVENANCE.md — `affine_i32` (CUDA-03 / issue #365)

Bounty submission for https://github.com/Solizardking/Crust/issues/365:
build a minimal benign CUDA Rust kernel from a clean checkout at a pinned
revision, twice, and prove the emitted artifacts are byte-identical.

This report separates **source evidence**, **artifact evidence**, and
**runtime evidence** as required by the issue.

---

## 1. What this example is

`affine_i32` is a standalone example crate under
`cuda-oxide/crates/rustc-codegen-cuda/examples/` that compiles one deliberately
trivial, benign device kernel:

```rust
// src/main.rs (kernel, inside #[cuda_module] mod kernels)
const SCALE: i32 = 3;
const OFFSET: i32 = 7;

#[kernel]
pub fn affine_i32(input: &[i32], mut output: DisjointSlice<i32>) {
    let idx = thread::index_1d();
    let idx_raw = idx.get();
    if let Some(slot) = output.get_mut(idx) {
        *slot = input[idx_raw].wrapping_mul(SCALE).wrapping_add(OFFSET);
    }
}
```

`out[i] = in[i] * 3 + 7` — no allocation, no atomics, no shared state, no I/O.
`main()` never launches the kernel (device compile-only), so the example works
on GPU-less hosts and carries the smoketest standard-category `SUCCESS` marker,
same pattern as `toolchain_pairing_smoke`.

Files in this directory:

| File | Purpose |
|---|---|
| `src/main.rs` | kernel + host `main()` (original source) |
| `Cargo.toml`, `Cargo.lock` | crate manifest; lock is a byte-copy of `vecadd`'s (same dep set) |
| `manifest.json` | machine-readable pins: revision, toolchain, hashes, flags |
| `verify-artifact.ps1` | self-contained verifier (git + PowerShell only) |
| `evidence/` | raw build/control/gate records (redacted host paths) |
| `PROVENANCE.md` | this report |

---

## 2. Pinned environment (source + toolchain evidence)

Captured by `capture-env.ps1` into `evidence/env/env-pins.txt` **before** the
official builds. SHA-256 of every tool binary is recorded there.

| Pin | Value |
|---|---|
| Repository revision | `42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e` (detached HEAD, clean checkout) |
| `windows.yml` (CI recipe matched) | `efad3398702f6e210183fdd2bfccf433c575ab99652f3430514a22fff589eb41` |
| rustc | `rustc 1.99.1 (58cf8f9c3 2026-10-13)` |
| cargo | `cargo 1.99.1 (5f94df478 2026-08-27)` |
| rustup toolchain | `stable-x86_64-pc-windows-msvc` (matches `rust-toolchain.toml` channel `1.99.1`) |
| MSVC | Visual Studio Build Tools 2022, `17.14.47`, `cl 19.44.35230` |
| Windows SDK | `10.0.26100.0` |
| LLVM (pinned) | `23.1.6` (`llc`, `opt`, `lld-link`, `clang` — hashes in env-pins.txt) |
| CUDA toolkit | 13.3.1 redist, `nvcc 13.3 V13.3.73`, `ptxas`, `libdevice.10.bc` (hashes in env-pins.txt) |
| libffi | `3.8.2` (`ffi.lib`, `libffi-8.dll` hashes in env-pins.txt) |
| cargo-oxide | `0.5.0`, exe `ba064417a002a9a6d94ad38377ed05de68f2753608b7e82f140218a89016d00a` |
| rustc-codegen-cuda backend DLL | `441872205949f7dba60f0bd871e57330363759612316641d3a50787b729abf1b` (built from the pinned revision) |
| Build flags | `CARGO_INCREMENTAL=0`, `RUSTFLAGS` unset, `CARGO_BUILD_TARGET` unset, `--arch sm_86` |
| Host OS | Windows 11 Pro Education, build 26300 (26H2) |
| Host CPU / RAM | Intel Core i3-8145U, 2 cores / 4 threads, 7.9 GB |
| GPUs | Intel UHD Graphics 620 only — **no NVIDIA device** |

---

## 3. Two clean builds (artifact evidence)

Method (identical for both builds, scripted by `run-clean-build.ps1`):

1. Start from a clean checkout at the pinned revision; record the SHA-256 of
   every source file in scope (example crate + local `cuda-core`,
   `cuda-device`, `cuda-host`, `rustc-codegen-cuda`: `*.rs`, `*.toml`,
   `Cargo.lock`) **before** the build → `sources.pre.tsv` / `sources.pre.tree.sha256`.
2. Create a **fresh, empty** `CARGO_TARGET_DIR` (no shared cache between the
   two builds; each build also rebuilds `cargo-oxide` itself from scratch).
3. Wipe pipeline outputs (`.ptx`, `.ll`, `.opt.ll`, `.oxide-artifacts/`).
4. Run `cargo oxide build affine_i32 --arch sm_86` with `CARGO_INCREMENTAL=0`.
5. Record exit code, wall time, and the source hashes **again after** the
   build → `sources.post.tsv` / `sources.post.tree.sha256`.

| | build1 | build2 |
|---|---|---|
| start → end | 19:35:39 → 19:49:45 | 19:51:16 → 19:59:32 |
| duration | 846 s | 496 s |
| `CARGO_TARGET_DIR` | `targets\clean1` (created empty) | `targets\clean2` (created empty) |
| exit code | 0 | 0 |
| source tree sha256 (pre) | `9fa91aed54d8492b325f11961658387f8b408209e72f46481ca3fbd27d8ef413` | same |
| source tree sha256 (post) | `9fa91aed54d8492b325f11961658387f8b408209e72f46481ca3fbd27d8ef413` | same |
| source tree stable across build | yes | yes |

### 3.1 Raw comparison first (no normalization)

Comparison was performed **byte-for-byte, before any interpretation**
(`evidence/compare/raw-comparison-build1-vs-build2.txt`):

```
ALL_ARTIFACTS_BYTE_IDENTICAL
```

| artifact | bytes | sha256 (build1 == build2 == earlier smoke build) |
|---|---|---|
| `affine_i32.ptx` | 2067 | `b140c0f148e11db05dba8ff4bdeccfb97caafdafeaa6b06a54c6e4e334817f55` |
| `affine_i32.ll` | 6135 | `66e76177425cb5c72f156895014ed6b5d2b9d09a3d90c188fd6d247a9c3f4987` |
| `affine_i32.opt.ll` | 4386 | `cf23ff9f004c2ba85913284e42509d53df7c46df5dcc781e02f85b1d411dca42` |

The raw hashes agreed on the first comparison, so no diff investigation was
needed and nothing was normalized. A third, earlier smoke build (warm default
target dir) produced the same three hashes.

### 3.2 Kernel constant visible in the PTX

The manifest records the emitted multiply-add line, present verbatim in
`affine_i32.ptx`:

```ptx
mad.lo.s32 	%r9, %r8, 3, 7;
```

i.e. `* 3 + 7` from `SCALE`/`OFFSET`, plus `.target sm_86` and `.version 7.1`.

---

## 4. Negative controls (verifier evidence)

`verify-artifact.ps1` checks: pinned git HEAD, source-tree SHA-256, the three
artifact SHA-256s, PTX `.target`, PTX `.version`, and the embedded `mad` line.
Exit 0 = PASS, 1 = REJECT.

Controls were run by `run-controls.ps1`; full verifier transcripts are in
`evidence/controls/*.verify.txt`, summary in `evidence/controls/summary.tsv`.
**All 8 verdicts as expected, unexpected = 0:**

| control | mutation | verdict | rejected because |
|---|---|---|---|
| 00 | none (baseline) | **PASS** | — |
| 01a | `SCALE` changed in source, no rebuild | **REJECT** | source tree hash only (artifacts untouched) → source binding |
| 01b | same, **after rebuild** | **REJECT** | source hash + PTX hash (`0dd1efdf…`) + `mad` line gone → changed constant changes the bits |
| 01c | restored | **PASS** | — |
| 02a | rebuild with `--arch sm_80` | **REJECT** | `.target sm_80` (vs `sm_86`), `.version 7.0` (vs `7.1`), PTX/opt.ll hashes; source still OK → architecture binding |
| 02b | restored | **PASS** | — |
| 03a | hand-edited `affine_i32.ptx` | **REJECT** | PTX sha256 (`482fc998…`) + `mad` line → artifact binding |
| 03b | restored (final) | **PASS** | final state matches manifest |

No mutation was ever silently accepted; every rejection names the exact check
that failed.

---

## 5. Runtime evidence — **NOT RUN**

**No kernel was executed.** This host has no NVIDIA GPU (only Intel UHD
Graphics 620), and the bounty terms prohibit live testing / vulnerability
reproduction on third-party infrastructure. Device compilation and PTX
generation are proven; kernel execution is explicitly out of scope for this
submission. `main()` is compile-only by design, matching the repo's
GPU-less smoketest pattern.

---

## 6. Repo gates re-run for this change

Captured in `evidence/gates/*.txt` (each records exit code, duration, and
result). At minimum:

- `check-spdx-headers.sh` — SPDX header policy on all tracked source files
- `sync-example-locks.sh --check` — example lockfiles in sync
- `check-example-smoketest-contract.sh` — smoketest classification contract
  (harness runs unmodified; `OSTYPE=linux-gnu` selects the upstream Linux
  ptxas mock path on this Windows host)
- `check-crate-inventory.sh`, `check-error-example-status.sh`
- `check-example-license-policy.sh` + `check-dependency-licenses.sh`
  (`cargo-deny` 0.22.3) — this crate's lock is a byte-copy of `vecadd`'s,
  so its third-party set and licenses are identical to an already-passing
  example

---

## 7. How to reproduce / verify

From a clean checkout at `42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e` with the
pinned toolchain (§2, mirrors `.github/workflows/windows.yml`):

```powershell
# 1. build (fresh empty target dir; CARGO_INCREMENTAL=0)
cargo oxide build affine_i32 --arch sm_86

# 2. verify against the committed manifest
cd cuda-oxide/crates/rustc-codegen-cuda/examples/affine_i32
powershell -File verify-artifact.ps1     # exit 0 = PASS, 1 = REJECT

# 3. check hashes match
Get-FileHash affine_i32.ptx, affine_i32.ll, affine_i32.opt.ll -Algorithm SHA256
```

Expected: `verify-artifact.ps1` prints `VERDICT: PASS` and the three hashes in
§3.1. Determinism claim: repeat step 1 with a second empty `CARGO_TARGET_DIR`
and compare raw bytes — the committed evidence shows byte-identical output.

---

## 8. Limitations (explicit)

- **Runtime execution: not run** — no NVIDIA GPU on this host (§5).
- Single OS/arch host: Windows 11 x86_64 only; no Linux or macOS cross-check.
- Determinism claim is scoped to the pinned revision + pinned toolchain +
  pinned flags in §2 — it is not a claim about arbitrary toolchain upgrades.
- `ptxas` was not invoked to produce cubin (pipeline stops at PTX/LL, as the
  example's compile-only contract defines); `.ptx` hand-edit control proves
  artifact integrity, not ptxas behavior.
- Controls mutate and restore files in the working tree; each restore is
  re-verified PASS so the final state matches the manifest.

## 9. AI disclosure

This bounty submission was prepared with AI assistance (an OpenCode agent
using the MiMo-V2.6-Flash model) under the contributor's direct supervision,
as required by issue #365. All commands, builds, and controls were executed
locally on the contributor's machine; the contributor reviewed the source,
the evidence, and this report before submission.
