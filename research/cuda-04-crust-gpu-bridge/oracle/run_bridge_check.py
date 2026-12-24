#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Independent CPU reference oracle and Z3 SMT verifier for CUDA-04.

Validates the bounded Crust-to-GPU research bridge artifacts against:
1. Pinned upstream `cuda-Crust` source digests (canonical-LF SHA-256).
2. Required symbol presence across Crust model, Rust kernel, and correspondence map.
3. Eight universal Z3 `unsat` safety obligations (G1-G8) and four negative fault
   checks (F1-F4) using unconstrained existence proof + pinned canonical tuple
   Z3 check + independent Python `int` replay (without serializing arbitrary
   solver-chosen models).
4. Pure-Python 1D thread-grid CPU reference oracle across boundary lengths and a
   deterministic SplitMix64 random corpus.

No real GPU compilation or device execution is performed by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

# Frozen bridge constants (must match Track A artifacts verbatim).
BLOCK_DIM = 256
MAX_GRID = 65535
MAX_LEN = 16777216  # 2^24
MAX_VAL = 1000000  # 10^6
MAX_SCALE = 1000
MAX_BIAS = 1000000  # 10^6
U64_MAX = 18446744073709551615  # 2^64 - 1
SEED = 20261224
MASK64 = (1 << 64) - 1

BOUNDARY_LENGTHS = [0, 1, 2, 255, 256, 257, 511, 512, 513]
RANDOM_CASES = 120
RANDOM_MIN_LEN = 1
RANDOM_MAX_LEN = 600
SENTINEL_BASE = 0xDEADBEEF00000000

# Pinned upstream revisions and canonical-LF SHA-256 digests.
CUDA_CRUST_COMMIT = "42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e"
CRUST_COMPILER_COMMIT = "c8009ac2f029bca4f25b2b2aa874b8e5f329ecc9"
CRUST_COMPILER_PY_SHA256_LF = (
    "751d61cc2157a129e26faf2d4cfed8367978df1e9f2962b4eb606daec99fc041"
)

UPSTREAM_PINS = {
    "cuda-oxide/examples/safe_vecadd/src/main.rs": (
        "a60504400fb58b87d30fbdda67d4d2ead0745c22e6c8f059c100aaffa9981091"
    ),
    "cuda-repr/src/lib.rs": (
        "afcff0a89057e6fc230ede11003b07869d18412f4336776bb0dd65ac7f6427c4"
    ),
}

BRIDGE_REL_DIR = "research/cuda-04-crust-gpu-bridge"
ORACLE_REL_PATH = f"{BRIDGE_REL_DIR}/oracle/run_bridge_check.py"
MODEL_REL_PATH = f"{BRIDGE_REL_DIR}/model/gpu_bridge_kernel.crust"
KERNEL_REL_PATH = f"{BRIDGE_REL_DIR}/kernel/bounded_bridge_kernel.rs"
MAP_REL_PATH = f"{BRIDGE_REL_DIR}/spec/correspondence_map.json"

EXPECTED_CRUST_SYMBOLS = [
    "affine_prefix_elem",
    "cover_block",
    "cover_thread",
    "gather4_base",
    "gather4_sum_elem",
    "in_bounds_1d",
    "launch_gid",
    "vecadd_elem",
]

EXPECTED_KERNEL_SYMBOLS = [
    "affine_prefix_u64",
    "gather4_sum_u64",
    "vecadd_u64_mut_slice",
]


def sha_lf(path: Path) -> str:
    """Return lowercase hex SHA-256 of a file after normalizing CRLF to LF."""
    normalized = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(normalized).hexdigest()


def read_text_lf(path: Path) -> str:
    """Read UTF-8 text normalized to LF line endings."""
    return path.read_bytes().replace(b"\r\n", b"\n").decode("utf-8")


def ceil_div(num: int, den: int) -> int:
    if num <= 0:
        return 0
    return (num + den - 1) // den


def has_identifier(text: str, symbol: str) -> bool:
    return re.search(rf"\b{re.escape(symbol)}\b", text) is not None


class SplitMix64:
    """Deterministic 64-bit SplitMix64 PRNG."""

    def __init__(self, seed: int) -> None:
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return (z ^ (z >> 31)) & MASK64

    def next_range(self, lo: int, hi: int) -> int:
        return lo + (self.next_u64() % (hi - lo + 1))


def new_stats() -> dict[str, int]:
    return {
        "active_threads": 0,
        "coverage_misses": 0,
        "inactive_threads": 0,
        "inactive_writes": 0,
        "launches": 0,
        "oob_reads": 0,
        "oob_writes": 0,
        "parity_mismatches": 0,
        "tail_elems_preserved": 0,
        "total_threads": 0,
        "write_collisions": 0,
    }


def merge_stats(dst: dict[str, int], src: dict[str, int]) -> None:
    for key, val in src.items():
        dst[key] += val


def sim_vecadd(a: list[int], b: list[int], c_len: int, stats: dict[str, int]) -> None:
    stats["launches"] += 1
    grid_dim = ceil_div(c_len, BLOCK_DIM)
    c_buf = [SENTINEL_BASE + i for i in range(c_len)]
    written = [0] * c_len

    for block_idx in range(grid_dim):
        for thread_idx in range(BLOCK_DIM):
            stats["total_threads"] += 1
            gid = block_idx * BLOCK_DIM + thread_idx
            if gid < c_len:
                stats["active_threads"] += 1
                if not (0 <= gid < len(a)) or not (0 <= gid < len(b)):
                    stats["oob_reads"] += 1
                    continue
                if not (0 <= gid < len(c_buf)):
                    stats["oob_writes"] += 1
                    continue
                if written[gid] != 0:
                    stats["write_collisions"] += 1
                val = a[gid] + b[gid]
                if not (0 <= val <= U64_MAX):
                    stats["parity_mismatches"] += 1
                c_buf[gid] = val
                written[gid] += 1
            else:
                stats["inactive_threads"] += 1

    ref = [a[i] + b[i] for i in range(c_len)]
    for i in range(c_len):
        if written[i] != 1:
            stats["coverage_misses"] += 1
        if c_buf[i] != ref[i]:
            stats["parity_mismatches"] += 1


def sim_affine_prefix(
    a: list[int], c_cap: int, n: int, scale: int, bias: int, stats: dict[str, int]
) -> None:
    stats["launches"] += 1
    grid_dim = ceil_div(n, BLOCK_DIM)
    c_buf = [SENTINEL_BASE + i for i in range(c_cap)]
    written = [0] * c_cap

    for block_idx in range(grid_dim):
        for thread_idx in range(BLOCK_DIM):
            stats["total_threads"] += 1
            gid = block_idx * BLOCK_DIM + thread_idx
            if gid < n:
                stats["active_threads"] += 1
                if not (0 <= gid < len(a)):
                    stats["oob_reads"] += 1
                    continue
                if not (0 <= gid < len(c_buf)):
                    stats["oob_writes"] += 1
                    continue
                if written[gid] != 0:
                    stats["write_collisions"] += 1
                val = a[gid] * scale + bias
                if not (0 <= val <= U64_MAX):
                    stats["parity_mismatches"] += 1
                c_buf[gid] = val
                written[gid] += 1
            else:
                stats["inactive_threads"] += 1

    ref = [a[i] * scale + bias for i in range(n)]
    for i in range(n):
        if written[i] != 1:
            stats["coverage_misses"] += 1
        if c_buf[i] != ref[i]:
            stats["parity_mismatches"] += 1
    for i in range(n, c_cap):
        if written[i] != 0 or c_buf[i] != SENTINEL_BASE + i:
            stats["inactive_writes"] += 1
        else:
            stats["tail_elems_preserved"] += 1


def sim_gather4_sum(x: list[int], out_len: int, stats: dict[str, int]) -> None:
    stats["launches"] += 1
    grid_dim = ceil_div(out_len, BLOCK_DIM)
    out_buf = [SENTINEL_BASE + i for i in range(out_len)]
    written = [0] * out_len

    for block_idx in range(grid_dim):
        for thread_idx in range(BLOCK_DIM):
            stats["total_threads"] += 1
            gid = block_idx * BLOCK_DIM + thread_idx
            if gid < out_len:
                stats["active_threads"] += 1
                base = 4 * gid
                oob = False
                acc = 0
                for lane in range(4):
                    idx = base + lane
                    if not (0 <= idx < len(x)):
                        stats["oob_reads"] += 1
                        oob = True
                        break
                    acc += x[idx]
                if oob:
                    continue
                if not (0 <= gid < len(out_buf)):
                    stats["oob_writes"] += 1
                    continue
                if written[gid] != 0:
                    stats["write_collisions"] += 1
                if not (0 <= acc <= U64_MAX):
                    stats["parity_mismatches"] += 1
                out_buf[gid] = acc
                written[gid] += 1
            else:
                stats["inactive_threads"] += 1

    ref = [
        x[4 * i] + x[4 * i + 1] + x[4 * i + 2] + x[4 * i + 3] for i in range(out_len)
    ]
    for i in range(out_len):
        if written[i] != 1:
            stats["coverage_misses"] += 1
        if out_buf[i] != ref[i]:
            stats["parity_mismatches"] += 1


def run_cpu_oracle() -> dict[str, Any]:
    boundary_stats = new_stats()
    for length in BOUNDARY_LENGTHS:
        # Exact-fit and domain-cap stress values.
        a_edge = [MAX_VAL if (i % 2 == 0) else 0 for i in range(length)]
        b_edge = [MAX_VAL if (i % 3 == 0) else (i % (MAX_VAL + 1)) for i in range(length)]
        sim_vecadd(a_edge, b_edge, length, boundary_stats)

        # Affine prefix: exact buffer and oversized scratch buffer with tail check.
        sim_affine_prefix(a_edge, length, length, MAX_SCALE, MAX_BIAS, boundary_stats)
        a_over = a_edge + [MAX_VAL] * 64
        sim_affine_prefix(
            a_over, length + 128, length, MAX_SCALE, MAX_BIAS, boundary_stats
        )

        # Gather4 sum: exact 4*out_len with max values.
        x_edge = [MAX_VAL if (i % 5 == 0) else (i % (MAX_VAL + 1)) for i in range(4 * length)]
        sim_gather4_sum(x_edge, length, boundary_stats)

    rng = SplitMix64(SEED)
    random_stats = new_stats()
    for _ in range(RANDOM_CASES):
        length = rng.next_range(RANDOM_MIN_LEN, RANDOM_MAX_LEN)
        extra_a = rng.next_range(0, 32)
        extra_b = rng.next_range(0, 32)
        extra_c = rng.next_range(0, 128)
        extra_x = rng.next_range(0, 16)

        a_vec = [rng.next_range(0, MAX_VAL) for _ in range(length + extra_a)]
        b_vec = [rng.next_range(0, MAX_VAL) for _ in range(length + extra_b)]
        sim_vecadd(a_vec, b_vec, length, random_stats)

        scale = rng.next_range(0, MAX_SCALE)
        bias = rng.next_range(0, MAX_BIAS)
        sim_affine_prefix(a_vec, length + extra_c, length, scale, bias, random_stats)

        x_vec = [rng.next_range(0, MAX_VAL) for _ in range(4 * length + extra_x)]
        sim_gather4_sum(x_vec, length, random_stats)

    totals = new_stats()
    merge_stats(totals, boundary_stats)
    merge_stats(totals, random_stats)

    zero_error_keys = (
        "oob_reads",
        "oob_writes",
        "write_collisions",
        "inactive_writes",
        "coverage_misses",
        "parity_mismatches",
    )
    ok = all(totals[k] == 0 for k in zero_error_keys)

    return {
        "boundary_lengths": BOUNDARY_LENGTHS,
        "boundary_summary": boundary_stats,
        "kernels": list(EXPECTED_KERNEL_SYMBOLS),
        "prng": "SplitMix64",
        "random_cases": RANDOM_CASES,
        "random_len_range": [RANDOM_MIN_LEN, RANDOM_MAX_LEN],
        "random_summary": random_stats,
        "seed": SEED,
        "status": "passed" if ok else "failed",
        "totals": totals,
    }


def run_z3_verification() -> dict[str, Any]:
    try:
        import z3  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "z3-solver is required unless --skip-z3 is specified"
        ) from exc

    z3.set_param("sat.random_seed", 0)
    z3.set_param("smt.random_seed", 0)

    def check_unsat(
        obligation_id: str,
        constraints: list[Any],
        violation: Any,
    ) -> dict[str, Any]:
        solver = z3.Solver()
        solver.add(*constraints)
        solver.add(violation)
        verdict = solver.check()
        return {
            "expected": "unsat",
            "id": obligation_id,
            "passed": verdict == z3.unsat,
            "result": str(verdict),
        }

    def check_fault(
        fault_id: str,
        build_constraints: Any,
        canonical_tuple: dict[str, int],
        python_replay_ok: bool,
    ) -> dict[str, Any]:
        # 1. Unconstrained Z3 existence proof (do NOT serialize solver model).
        s_exists = z3.Solver()
        vars_map, constraints = build_constraints()
        s_exists.add(*constraints)
        exists_verdict = s_exists.check()

        # 2. Pinned minimal canonical tuple Z3 satisfiability check.
        s_canon = z3.Solver()
        c_vars, c_constraints = build_constraints()
        s_canon.add(*c_constraints)
        for k, v in canonical_tuple.items():
            s_canon.add(c_vars[k] == v)
        canon_verdict = s_canon.check()

        # 3. Independent Python int replay confirms the exact fault predicate.
        passed = (
            exists_verdict == z3.sat
            and canon_verdict == z3.sat
            and python_replay_ok
        )
        return {
            "canonical_tuple": canonical_tuple,
            "canonical_z3_check": str(canon_verdict),
            "expected": "sat",
            "id": fault_id,
            "passed": passed,
            "python_replay_matched": python_replay_ok,
            "unconstrained_existence": str(exists_verdict),
        }

    obligations: list[dict[str, Any]] = []

    # G1: gid range and u64 safety.
    grid_dim, block_idx, thread_idx = z3.Ints("grid_dim block_idx thread_idx")
    gid = block_idx * BLOCK_DIM + thread_idx
    obligations.append(
        check_unsat(
            "G1_gid_range_and_u64_safe",
            [
                grid_dim >= 0,
                grid_dim <= MAX_GRID,
                block_idx >= 0,
                block_idx < grid_dim,
                thread_idx >= 0,
                thread_idx < BLOCK_DIM,
            ],
            z3.Or(gid < 0, gid >= grid_dim * BLOCK_DIM, gid >= MAX_LEN, gid > U64_MAX),
        )
    )

    # G2: disjoint writes (injectivity of 1D gid mapping).
    g_dim2, b1, t1, b2, t2 = z3.Ints("g_dim2 b1 t1 b2 t2")
    obligations.append(
        check_unsat(
            "G2_disjoint_writes_injective",
            [
                g_dim2 >= 0,
                g_dim2 <= MAX_GRID,
                b1 >= 0,
                b1 < g_dim2,
                t1 >= 0,
                t1 < BLOCK_DIM,
                b2 >= 0,
                b2 < g_dim2,
                t2 >= 0,
                t2 < BLOCK_DIM,
                z3.Or(b1 != b2, t1 != t2),
            ],
            b1 * BLOCK_DIM + t1 == b2 * BLOCK_DIM + t2,
        )
    )

    # G3: writes all elements (surjectivity via ceiling grid and div/mod witness).
    length, elem = z3.Ints("length elem")
    g_dim3 = (length + BLOCK_DIM - 1) / BLOCK_DIM
    wb = elem / BLOCK_DIM
    wt = elem % BLOCK_DIM
    obligations.append(
        check_unsat(
            "G3_writes_all_elems_surjective",
            [
                length >= 0,
                length <= MAX_LEN,
                elem >= 0,
                elem < length,
            ],
            z3.Or(
                wb < 0,
                wb >= g_dim3,
                wt < 0,
                wt >= BLOCK_DIM,
                wb * BLOCK_DIM + wt != elem,
            ),
        )
    )

    # G4: vecadd no-OOB and bounded sum.
    a_len, b_len, c_len, gid4, a_val, b_val = z3.Ints(
        "a_len b_len c_len gid4 a_val b_val"
    )
    obligations.append(
        check_unsat(
            "G4_vecadd_no_oob_and_bounded",
            [
                c_len >= 0,
                c_len <= MAX_LEN,
                a_len >= c_len,
                b_len >= c_len,
                gid4 >= 0,
                gid4 < c_len,
                a_val >= 0,
                a_val <= MAX_VAL,
                b_val >= 0,
                b_val <= MAX_VAL,
            ],
            z3.Or(
                gid4 < 0,
                gid4 >= a_len,
                gid4 >= b_len,
                a_val + b_val < 0,
                a_val + b_val > 2 * MAX_VAL,
                a_val + b_val > U64_MAX,
            ),
        )
    )

    # G5: affine prefix no-OOB and bounded result.
    pa_len, pc_len, n, gid5, pa_val, scale, bias = z3.Ints(
        "pa_len pc_len n gid5 pa_val scale bias"
    )
    affine_res = pa_val * scale + bias
    obligations.append(
        check_unsat(
            "G5_affine_prefix_no_oob_and_bounded",
            [
                n >= 0,
                n <= MAX_LEN,
                pa_len >= n,
                pc_len >= n,
                gid5 >= 0,
                gid5 < n,
                pa_val >= 0,
                pa_val <= MAX_VAL,
                scale >= 0,
                scale <= MAX_SCALE,
                bias >= 0,
                bias <= MAX_BIAS,
            ],
            z3.Or(
                gid5 < 0,
                gid5 >= pa_len,
                gid5 >= pc_len,
                affine_res < 0,
                affine_res > MAX_VAL * MAX_SCALE + MAX_BIAS,
                affine_res > U64_MAX,
            ),
        )
    )

    # G6: gather4 no-OOB and u64-safe index calculation.
    x_len, out_len, gid6, lane = z3.Ints("x_len out_len gid6 lane")
    gidx = 4 * gid6 + lane
    obligations.append(
        check_unsat(
            "G6_gather4_no_oob_and_u64_safe",
            [
                out_len >= 0,
                out_len <= MAX_LEN,
                x_len >= 4 * out_len,
                gid6 >= 0,
                gid6 < out_len,
                lane >= 0,
                lane <= 3,
            ],
            z3.Or(gidx < 0, gidx >= x_len, 4 * gid6 + 3 > U64_MAX),
        )
    )

    # G7: gather4 sum bounded and u64-safe.
    x0, x1, x2, x3 = z3.Ints("x0 x1 x2 x3")
    gsum = x0 + x1 + x2 + x3
    obligations.append(
        check_unsat(
            "G7_gather4_sum_bounded",
            [
                x0 >= 0,
                x0 <= MAX_VAL,
                x1 >= 0,
                x1 <= MAX_VAL,
                x2 >= 0,
                x2 <= MAX_VAL,
                x3 >= 0,
                x3 <= MAX_VAL,
            ],
            z3.Or(gsum < 0, gsum > 4 * MAX_VAL, gsum > U64_MAX),
        )
    )

    # G8: inactive thread is a strict no-op (active guard is false).
    g_dim8, b8, t8, active_len = z3.Ints("g_dim8 b8 t8 active_len")
    gid8 = b8 * BLOCK_DIM + t8
    obligations.append(
        check_unsat(
            "G8_inactive_thread_noop",
            [
                g_dim8 >= 0,
                g_dim8 <= MAX_GRID,
                b8 >= 0,
                b8 < g_dim8,
                t8 >= 0,
                t8 < BLOCK_DIM,
                active_len >= 0,
                active_len <= MAX_LEN,
                gid8 >= active_len,
            ],
            z3.And(gid8 >= 0, gid8 < active_len),
        )
    )

    fault_checks: list[dict[str, Any]] = []

    # F1: undersized grid misses writes_all_elems.
    def f1_constraints() -> tuple[dict[str, Any], list[Any]]:
        gd, ln, el = z3.Ints("f1_grid_dim f1_len f1_elem")
        return (
            {"elem": el, "grid_dim": gd, "len": ln},
            [
                ln >= 1,
                ln <= MAX_LEN,
                gd >= 1,
                gd <= MAX_GRID,
                gd < (ln + BLOCK_DIM - 1) / BLOCK_DIM,
                el >= 0,
                el < ln,
                el >= gd * BLOCK_DIM,
            ],
        )

    f1_canon = {"elem": 256, "grid_dim": 1, "len": 257}
    f1_replay = (
        1 <= f1_canon["len"] <= MAX_LEN
        and 1 <= f1_canon["grid_dim"] <= MAX_GRID
        and f1_canon["grid_dim"] < ceil_div(f1_canon["len"], BLOCK_DIM)
        and 0 <= f1_canon["elem"] < f1_canon["len"]
        and f1_canon["elem"] >= f1_canon["grid_dim"] * BLOCK_DIM
    )
    fault_checks.append(
        check_fault("F1_undersized_grid_misses_writes_all", f1_constraints, f1_canon, f1_replay)
    )

    # F2: unbounded thread_idx breaks write disjointness.
    def f2_constraints() -> tuple[dict[str, Any], list[Any]]:
        fb1, ft1, fb2, ft2, fgid = z3.Ints("f2_b1 f2_t1 f2_b2 f2_t2 f2_gid")
        return (
            {"b1": fb1, "b2": fb2, "gid": fgid, "t1": ft1, "t2": ft2},
            [
                fb1 >= 0,
                fb1 < MAX_GRID,
                fb2 >= 0,
                fb2 < MAX_GRID,
                ft1 >= BLOCK_DIM,
                ft2 >= 0,
                ft2 < BLOCK_DIM,
                z3.Or(fb1 != fb2, ft1 != ft2),
                fb1 * BLOCK_DIM + ft1 == fgid,
                fb2 * BLOCK_DIM + ft2 == fgid,
            ],
        )

    f2_canon = {"b1": 0, "b2": 1, "gid": 256, "t1": 256, "t2": 0}
    f2_replay = (
        0 <= f2_canon["b1"] < MAX_GRID
        and 0 <= f2_canon["b2"] < MAX_GRID
        and f2_canon["t1"] >= BLOCK_DIM
        and 0 <= f2_canon["t2"] < BLOCK_DIM
        and (f2_canon["b1"], f2_canon["t1"]) != (f2_canon["b2"], f2_canon["t2"])
        and f2_canon["b1"] * BLOCK_DIM + f2_canon["t1"] == f2_canon["gid"]
        and f2_canon["b2"] * BLOCK_DIM + f2_canon["t2"] == f2_canon["gid"]
    )
    fault_checks.append(
        check_fault(
            "F2_unbounded_thread_idx_breaks_disjointness",
            f2_constraints,
            f2_canon,
            f2_replay,
        )
    )

    # F3: gather4 off-by-one causes OOB read.
    def f3_constraints() -> tuple[dict[str, Any], list[Any]]:
        ol, xl, fg, fl, fi = z3.Ints("f3_out_len f3_x_len f3_gid f3_lane f3_idx")
        return (
            {"gid": fg, "idx": fi, "lane": fl, "out_len": ol, "x_len": xl},
            [
                ol >= 1,
                ol <= MAX_LEN,
                xl == 4 * ol - 1,
                fg >= 0,
                fg < ol,
                fl >= 0,
                fl <= 3,
                fi == 4 * fg + fl,
                fi >= xl,
            ],
        )

    f3_canon = {"gid": 0, "idx": 3, "lane": 3, "out_len": 1, "x_len": 3}
    f3_replay = (
        1 <= f3_canon["out_len"] <= MAX_LEN
        and f3_canon["x_len"] == 4 * f3_canon["out_len"] - 1
        and 0 <= f3_canon["gid"] < f3_canon["out_len"]
        and 0 <= f3_canon["lane"] <= 3
        and f3_canon["idx"] == 4 * f3_canon["gid"] + f3_canon["lane"]
        and f3_canon["idx"] >= f3_canon["x_len"]
    )
    fault_checks.append(
        check_fault("F3_gather4_off_by_one_oob", f3_constraints, f3_canon, f3_replay)
    )

    # F4: affine overflow without domain cap.
    def f4_constraints() -> tuple[dict[str, Any], list[Any]]:
        fa, fs, fb = z3.Ints("f4_a_val f4_scale f4_bias")
        return (
            {"a_val": fa, "bias": fb, "scale": fs},
            [
                fa >= 0,
                fa <= U64_MAX,
                fs >= 0,
                fs <= U64_MAX,
                fb >= 0,
                fb <= U64_MAX,
                fa * fs + fb > U64_MAX,
            ],
        )

    f4_canon = {"a_val": 4294967296, "bias": 0, "scale": 4294967296}
    f4_replay = (
        0 <= f4_canon["a_val"] <= U64_MAX
        and 0 <= f4_canon["scale"] <= U64_MAX
        and 0 <= f4_canon["bias"] <= U64_MAX
        and f4_canon["a_val"] * f4_canon["scale"] + f4_canon["bias"] > U64_MAX
    )
    fault_checks.append(
        check_fault(
            "F4_affine_overflow_without_domain_cap",
            f4_constraints,
            f4_canon,
            f4_replay,
        )
    )

    obligations_passed = sum(1 for item in obligations if item["passed"])
    faults_caught = sum(1 for item in fault_checks if item["passed"])
    all_ok = obligations_passed == len(obligations) and faults_caught == len(fault_checks)

    return {
        "fault_checks": sorted(fault_checks, key=lambda x: x["id"]),
        "faults_caught": faults_caught,
        "faults_total": len(fault_checks),
        "obligations": sorted(obligations, key=lambda x: x["id"]),
        "obligations_passed": obligations_passed,
        "obligations_total": len(obligations),
        "seed": 0,
        "solver": "z3",
        "status": "passed" if all_ok else "failed",
    }


def verify_upstream_and_artifacts(repo_root: Path) -> tuple[dict[str, Any], dict[str, str], dict[str, Any], bool]:
    upstream_results: dict[str, Any] = {}
    all_ok = True

    for rel_path, expected_sha in sorted(UPSTREAM_PINS.items()):
        full_path = repo_root / rel_path
        if not full_path.is_file():
            upstream_results[rel_path] = {
                "expected_sha256_lf": expected_sha,
                "matched": False,
                "present": False,
                "sha256_lf": None,
            }
            all_ok = False
            continue
        actual_sha = sha_lf(full_path)
        matched = actual_sha == expected_sha
        if not matched:
            all_ok = False
        upstream_results[rel_path] = {
            "expected_sha256_lf": expected_sha,
            "matched": matched,
            "present": True,
            "sha256_lf": actual_sha,
        }

    artifact_paths = {
        ORACLE_REL_PATH: repo_root / ORACLE_REL_PATH,
        MODEL_REL_PATH: repo_root / MODEL_REL_PATH,
        KERNEL_REL_PATH: repo_root / KERNEL_REL_PATH,
        MAP_REL_PATH: repo_root / MAP_REL_PATH,
    }
    artifact_digests: dict[str, str] = {}
    missing_artifacts: list[str] = []
    for rel_path, full_path in sorted(artifact_paths.items()):
        if not full_path.is_file():
            missing_artifacts.append(rel_path)
            artifact_digests[rel_path] = ""
            all_ok = False
        else:
            artifact_digests[rel_path] = sha_lf(full_path)

    symbol_checks: dict[str, Any] = {
        "correspondence_map_valid_json": False,
        "crust_symbols_expected": EXPECTED_CRUST_SYMBOLS,
        "crust_symbols_missing_in_map": list(EXPECTED_CRUST_SYMBOLS),
        "crust_symbols_missing_in_model": list(EXPECTED_CRUST_SYMBOLS),
        "kernel_symbols_expected": EXPECTED_KERNEL_SYMBOLS,
        "kernel_symbols_missing_in_kernel": list(EXPECTED_KERNEL_SYMBOLS),
        "kernel_symbols_missing_in_map": list(EXPECTED_KERNEL_SYMBOLS),
        "missing_artifacts": missing_artifacts,
        "status": "failed",
    }

    if not missing_artifacts:
        model_text = read_text_lf(artifact_paths[MODEL_REL_PATH])
        kernel_text = read_text_lf(artifact_paths[KERNEL_REL_PATH])
        map_text = read_text_lf(artifact_paths[MAP_REL_PATH])

        try:
            parsed_map = json.loads(map_text)
            map_valid = isinstance(parsed_map, dict) and len(parsed_map) > 0
        except json.JSONDecodeError:
            map_valid = False

        crust_missing_model = [
            s for s in EXPECTED_CRUST_SYMBOLS if not has_identifier(model_text, s)
        ]
        kernel_missing_kernel = [
            s for s in EXPECTED_KERNEL_SYMBOLS if not has_identifier(kernel_text, s)
        ]
        crust_missing_map = [
            s for s in EXPECTED_CRUST_SYMBOLS if not has_identifier(map_text, s)
        ]
        kernel_missing_map = [
            s for s in EXPECTED_KERNEL_SYMBOLS if not has_identifier(map_text, s)
        ]

        sym_ok = (
            map_valid
            and not crust_missing_model
            and not kernel_missing_kernel
            and not crust_missing_map
            and not kernel_missing_map
        )
        if not sym_ok:
            all_ok = False

        symbol_checks = {
            "correspondence_map_valid_json": map_valid,
            "crust_symbols_expected": EXPECTED_CRUST_SYMBOLS,
            "crust_symbols_missing_in_map": crust_missing_map,
            "crust_symbols_missing_in_model": crust_missing_model,
            "kernel_symbols_expected": EXPECTED_KERNEL_SYMBOLS,
            "kernel_symbols_missing_in_kernel": kernel_missing_kernel,
            "kernel_symbols_missing_in_map": kernel_missing_map,
            "missing_artifacts": [],
            "status": "passed" if sym_ok else "failed",
        }

    return upstream_results, artifact_digests, symbol_checks, all_ok


def emit_json_lf(payload: dict[str, Any]) -> None:
    encoded = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    sys.stdout.buffer.write(encoded)
    sys.stdout.buffer.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run CUDA-04 offline bridge verification (CPU oracle + Z3 SMT)."
    )
    parser.add_argument(
        "--skip-z3",
        action="store_true",
        help="Skip Z3 SMT checks and record smt_verification.status as not_run.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional override for cuda-Crust repository root.",
    )
    args = parser.parse_args(argv)

    bridge_dir = Path(__file__).resolve().parent.parent
    repo_root = args.repo_root.resolve() if args.repo_root is not None else bridge_dir.parent.parent

    upstream_results, artifact_digests, symbol_checks, artifacts_ok = (
        verify_upstream_and_artifacts(repo_root)
    )

    cpu_oracle = run_cpu_oracle()
    cpu_ok = cpu_oracle["status"] == "passed"

    if args.skip_z3:
        smt_verification: dict[str, Any] = {
            "reason": "Skipped by --skip-z3 flag.",
            "status": "not_run",
        }
        smt_ok = True
    else:
        try:
            smt_verification = run_z3_verification()
            smt_ok = smt_verification["status"] == "passed"
        except RuntimeError as exc:
            smt_verification = {
                "error": str(exc),
                "status": "failed",
            }
            smt_ok = False

    if artifacts_ok and cpu_ok and smt_ok:
        overall_status = "passed_without_z3" if args.skip_z3 else "passed"
        exit_code = 0
    else:
        overall_status = "failed"
        exit_code = 1

    receipt: dict[str, Any] = {
        "artifact_digests_sha256_lf": artifact_digests,
        "bridge_id": "CUDA-04",
        "claim_ceiling": "model_and_cpu_oracle_only",
        "constants": {
            "BLOCK_DIM": BLOCK_DIM,
            "MAX_BIAS": MAX_BIAS,
            "MAX_GRID": MAX_GRID,
            "MAX_LEN": MAX_LEN,
            "MAX_SCALE": MAX_SCALE,
            "MAX_VAL": MAX_VAL,
            "SEED": SEED,
            "U64_MAX": U64_MAX,
        },
        "cpu_oracle": cpu_oracle,
        "gpu_execution": {
            "reason": (
                "Offline CPU and SMT research bridge only; no real GPU kernel "
                "compilation or device execution was performed."
            ),
            "status": "not_run",
        },
        "issue": "Solizardking/Crust#366",
        "native_crust_gpu_compilation": "not_claimed",
        "overall_status": overall_status,
        "pinned_revisions": {
            "crust_compiler_commit": CRUST_COMPILER_COMMIT,
            "crust_compiler_py_sha256_lf": CRUST_COMPILER_PY_SHA256_LF,
            "cuda_crust_commit": CUDA_CRUST_COMMIT,
        },
        "schema": "cuda-crust/cuda-04-receipt/v1",
        "smt_verification": smt_verification,
        "symbol_checks": symbol_checks,
        "upstream_pins": upstream_results,
    }

    emit_json_lf(receipt)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
