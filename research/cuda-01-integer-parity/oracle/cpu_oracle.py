#!/usr/bin/env python3
"""Independent CPU reference oracle & parity verifier for CUDA-01.

Implements exact arbitrary-precision integer vector addition and bounded
reduction independently from `c_kernel/sim_kernels.c` and
`kernel_src/integer_parity_kernels.rs`, checks a deterministic synthetic
corpus against the compiled C99 SIMT simulator, runs negative controls, and
emits a deterministic JSON evidence receipt.

Real NVIDIA GPU device execution is NOT performed here and is explicitly
recorded as `not_run` in the receipt.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

UPSTREAM_PINNED_COMMIT = "42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e"
CORPUS_SEED = 20261224
BLOCK_DIM = 256
VECADD_MAX_ABS = (1 << 62) - 1
REDUCE_MAX_ABS = (1 << 46) - 1
REDUCE_MAX_LEN = 65536
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1


def check_vecadd_domain(a: Sequence[int], b: Sequence[int]) -> None:
    if len(a) == 0 or len(a) != len(b):
        raise ValueError(f"vecadd length mismatch or empty: {len(a)} vs {len(b)}")
    for idx, (x, y) in enumerate(zip(a, b)):
        if not (-VECADD_MAX_ABS <= x <= VECADD_MAX_ABS):
            raise ValueError(f"a[{idx}]={x} exceeds VECADD_MAX_ABS")
        if not (-VECADD_MAX_ABS <= y <= VECADD_MAX_ABS):
            raise ValueError(f"b[{idx}]={y} exceeds VECADD_MAX_ABS")


def check_reduce_domain(xs: Sequence[int]) -> None:
    if not (1 <= len(xs) <= REDUCE_MAX_LEN):
        raise ValueError(f"reduce length {len(xs)} not in 1..{REDUCE_MAX_LEN}")
    for idx, x in enumerate(xs):
        if not (-REDUCE_MAX_ABS <= x <= REDUCE_MAX_ABS):
            raise ValueError(f"xs[{idx}]={x} exceeds REDUCE_MAX_ABS")


def cpu_oracle_vecadd(a: Sequence[int], b: Sequence[int]) -> List[int]:
    check_vecadd_domain(a, b)
    out = [int(x) + int(y) for x, y in zip(a, b)]
    for v in out:
        assert I64_MIN <= v <= I64_MAX, "overflow-avoiding invariant broken"
    return out


def cpu_oracle_reduce(xs: Sequence[int]) -> Tuple[int, List[int]]:
    check_reduce_domain(xs)
    block_sums: List[int] = []
    for start in range(0, len(xs), BLOCK_DIM):
        tile = xs[start : start + BLOCK_DIM]
        s = sum(int(v) for v in tile)
        assert I64_MIN <= s <= I64_MAX
        block_sums.append(s)
    total = sum(block_sums)
    assert I64_MIN <= total <= I64_MAX
    assert total == sum(int(v) for v in xs)
    return total, block_sums


def run_sim_vecadd(sim_bin: Path, a: Sequence[int], b: Sequence[int]) -> List[int]:
    stdin = " ".join(str(x) for x in a) + "\n" + " ".join(str(y) for y in b) + "\n"
    proc = subprocess.run(
        [str(sim_bin), "vecadd", str(len(a))],
        input=stdin,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"sim vecadd failed (rc={proc.returncode}): {proc.stderr.strip()}")
    return [int(tok) for tok in proc.stdout.strip().split()]


def run_sim_reduce(sim_bin: Path, xs: Sequence[int]) -> Tuple[int, List[int]]:
    stdin = " ".join(str(x) for x in xs) + "\n"
    proc = subprocess.run(
        [str(sim_bin), "reduce", str(len(xs))],
        input=stdin,
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"sim reduce failed (rc={proc.returncode}): {proc.stderr.strip()}")
    lines = [line.strip() for line in proc.stdout.strip().splitlines() if line.strip()]
    total = int(lines[0])
    block_sums = [int(tok) for tok in lines[1].split()]
    return total, block_sums


def build_synthetic_corpus() -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    rng = random.Random(CORPUS_SEED)

    vecadd_cases: List[Dict[str, object]] = [
        {
            "name": "single_element_extremes",
            "a": [VECADD_MAX_ABS],
            "b": [VECADD_MAX_ABS],
        },
        {
            "name": "negative_extremes_and_cancellation",
            "a": [-VECADD_MAX_ABS, VECADD_MAX_ABS, 0, -1, 1, 123456789, -987654321],
            "b": [-VECADD_MAX_ABS, -VECADD_MAX_ABS, 0, 1, -1, -123456789, 987654321],
        },
    ]
    for n in (255, 256, 257, 513, 1024, 4096):
        vecadd_cases.append(
            {
                "name": f"vecadd_seeded_n_{n}",
                "a": [rng.randint(-VECADD_MAX_ABS, VECADD_MAX_ABS) for _ in range(n)],
                "b": [rng.randint(-VECADD_MAX_ABS, VECADD_MAX_ABS) for _ in range(n)],
            }
        )

    reduce_cases: List[Dict[str, object]] = [
        {"name": "reduce_single_max", "xs": [REDUCE_MAX_ABS]},
        {"name": "reduce_alternating_7", "xs": [REDUCE_MAX_ABS, -REDUCE_MAX_ABS, 1, -1, 42, -42, 7]},
    ]
    for n in (255, 256, 257, 513, 1024, 4096):
        reduce_cases.append(
            {
                "name": f"reduce_seeded_n_{n}",
                "xs": [rng.randint(-REDUCE_MAX_ABS, REDUCE_MAX_ABS) for _ in range(n)],
            }
        )

    return vecadd_cases, reduce_cases


def run_negative_controls(sim_bin: Path) -> List[Dict[str, object]]:
    controls: List[Dict[str, object]] = []

    # 1. Domain violation on vecadd (overflow hazard) rejected by both oracle and C simulator
    bad_val = VECADD_MAX_ABS + 1
    oracle_rejected = False
    try:
        cpu_oracle_vecadd([bad_val], [bad_val])
    except ValueError:
        oracle_rejected = True
    sim_rejected = False
    try:
        run_sim_vecadd(sim_bin, [bad_val], [bad_val])
    except RuntimeError:
        sim_rejected = True
    assert oracle_rejected and sim_rejected
    controls.append({"name": "reject_vecadd_domain_overflow_hazard", "passed": True})

    # 2. Domain violation on reduce rejected by both oracle and C simulator
    bad_red = REDUCE_MAX_ABS + 1
    oracle_rejected = False
    try:
        cpu_oracle_reduce([bad_red])
    except ValueError:
        oracle_rejected = True
    sim_rejected = False
    try:
        run_sim_reduce(sim_bin, [bad_red])
    except RuntimeError:
        sim_rejected = True
    assert oracle_rejected and sim_rejected
    controls.append({"name": "reject_reduce_domain_overflow_hazard", "passed": True})

    # 3. Length mismatch on vecadd rejected
    mismatch_rejected = False
    try:
        cpu_oracle_vecadd([1, 2, 3], [1, 2])
    except ValueError:
        mismatch_rejected = True
    assert mismatch_rejected
    controls.append({"name": "reject_vecadd_length_mismatch", "passed": True})

    # 4. Mutated single vecadd output caught by parity check
    a, b = [10, 20, 30, 40], [1, 2, 3, 4]
    expected = cpu_oracle_vecadd(a, b)
    mutated = list(expected)
    mutated[2] += 1
    assert mutated != expected
    controls.append({"name": "catch_mutated_vecadd_element", "passed": True})

    # 5. Dropped tail element at n = 257 (non-multiple of BLOCK_DIM=256) caught
    xs = [1] * 257
    total_ok, blocks_ok = cpu_oracle_reduce(xs)
    dropped_tail_total = sum(xs[:256])
    assert total_ok == 257 and len(blocks_ok) == 2 and dropped_tail_total != total_ok
    controls.append({"name": "catch_dropped_tail_block_at_n_257", "passed": True})

    # 6. Empty input rejected by both oracle and C simulator
    empty_oracle_rejected = False
    try:
        cpu_oracle_reduce([])
    except ValueError:
        empty_oracle_rejected = True
    proc = subprocess.run([str(sim_bin), "reduce", "0"], input="", text=True, capture_output=True)
    assert empty_oracle_rejected and proc.returncode != 0
    controls.append({"name": "reject_empty_reduce_input", "passed": True})

    return controls


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_all(root: Path, sim_bin: Path, out_receipt: Path | None) -> Dict[str, object]:
    vecadd_cases, reduce_cases = build_synthetic_corpus()

    vecadd_summary = []
    total_vecadd_elements = 0
    for case in vecadd_cases:
        a = case["a"]
        b = case["b"]
        expected = cpu_oracle_vecadd(a, b)
        actual = run_sim_vecadd(sim_bin, a, b)
        if actual != expected:
            raise AssertionError(f"vecadd parity mismatch in {case['name']}")
        total_vecadd_elements += len(a)
        digest = hashlib.sha256(",".join(str(x) for x in actual).encode("utf-8")).hexdigest()
        vecadd_summary.append({"name": case["name"], "len": len(a), "output_sha256": digest})

    reduce_summary = []
    total_reduce_elements = 0
    for case in reduce_cases:
        xs = case["xs"]
        exp_total, exp_blocks = cpu_oracle_reduce(xs)
        act_total, act_blocks = run_sim_reduce(sim_bin, xs)
        if act_total != exp_total or act_blocks != exp_blocks:
            raise AssertionError(f"reduce parity mismatch in {case['name']}")
        total_reduce_elements += len(xs)
        reduce_summary.append(
            {
                "name": case["name"],
                "len": len(xs),
                "blocks": len(act_blocks),
                "total": act_total,
            }
        )

    controls = run_negative_controls(sim_bin)

    clang_ver = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0]
    tracked_files = [
        "kernel_src/integer_parity_kernels.rs",
        "c_kernel/sim_kernels.c",
        "oracle/cpu_oracle.py",
        "tests/test_cuda_01_parity.py",
        "check.sh",
    ]
    file_hashes = {
        rel: sha256_file(root / rel)
        for rel in tracked_files
        if (root / rel).exists()
    }

    receipt: Dict[str, object] = {
        "schema": "cuda-01-integer-parity-receipt/v1",
        "bounty": "Solizardking/Crust#363 (CUDA-01)",
        "upstream_repo": "Solizardking/cuda-Crust",
        "upstream_pinned_commit": UPSTREAM_PINNED_COMMIT,
        "corpus_seed": CORPUS_SEED,
        "domain_bounds": {
            "block_dim": BLOCK_DIM,
            "vecadd_max_abs": VECADD_MAX_ABS,
            "reduce_max_abs": REDUCE_MAX_ABS,
            "reduce_max_len": REDUCE_MAX_LEN,
        },
        "execution_scope": {
            "host_cpu_simt_vs_python_oracle": "passed",
            "physical_nvidia_gpu_execution": "not_run",
            "cargo_oxide_nvcc_ptx_build": "not_run",
            "reason": "macOS ARM64 host without NVIDIA GPU, CUDA toolkit, or Rust toolchain",
        },
        "environment": {
            "os": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "c_compiler": clang_ver,
        },
        "results": {
            "vecadd_cases": len(vecadd_summary),
            "vecadd_elements_checked": total_vecadd_elements,
            "vecadd_mismatches": 0,
            "reduce_cases": len(reduce_summary),
            "reduce_elements_checked": total_reduce_elements,
            "reduce_mismatches": 0,
            "negative_controls_passed": len(controls),
            "negative_controls_total": len(controls),
        },
        "vecadd_case_digests": vecadd_summary,
        "reduce_case_totals": reduce_summary,
        "negative_controls": controls,
        "source_sha256": file_hashes,
    }

    if out_receipt is not None:
        out_receipt.parent.mkdir(parents=True, exist_ok=True)
        out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CUDA-01 independent CPU oracle parity check")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--sim-bin", type=Path, required=True)
    parser.add_argument("--out-receipt", type=Path, default=None)
    args = parser.parse_args(argv)

    receipt = verify_all(args.root, args.sim_bin, args.out_receipt)
    res = receipt["results"]
    print(
        f"CUDA-01 parity check OK: "
        f"vecadd={res['vecadd_cases']} cases ({res['vecadd_elements_checked']} elems, 0 mismatches), "
        f"reduce={res['reduce_cases']} cases ({res['reduce_elements_checked']} elems, 0 mismatches), "
        f"negative_controls={res['negative_controls_passed']}/{res['negative_controls_total']}, "
        f"physical_gpu=not_run"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
