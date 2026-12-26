# SPDX-FileCopyrightText: 2026 5200zlwz-droid
# SPDX-License-Identifier: Apache-2.0
"""Build and check local CPU evidence. No downloads or GPU launch."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import correction
import oracle


HERE = Path(__file__).resolve().parent
SOURCE = ("division.cu", "division.rs", "oracle.py", "compile_ptx.py", "correction.py", "replay.py")
RECEIPT = HERE / "evidence.json"
CXX_FLAGS = ("-std=c++20", "-O2", "-fno-fast-math", "-ffp-contract=off",
             "-Wall", "-Wextra", "-Werror", "-x", "c++")
RUST_FLAGS = ("--edition=2024", "-Dwarnings", "-C", "opt-level=2")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rejected(lines, expected):
    try:
        oracle.check_stream(b"\n".join(lines) + b"\n")
    except ValueError as err:
        if str(err).startswith(expected):
            return
        raise
    raise ValueError(f"negative control unexpectedly succeeded: {expected}")


def controls(raw):
    # The input tenths do not exercise all tie cases. Check both directions.
    for sign in (0, 1):
        for low, expected in [(0, 0), (1, 2)]:
            midpoint = 1 + Fraction(2 * low + 1, 1 << 24)
            wanted = (0x3f800000 + expected) | (sign << 31)
            require(oracle.nearest(-midpoint if sign else midpoint) == wanted, "ties to even")
    require(oracle.decode(0x80000001) == Fraction(-1, 1 << 149), "subnormal")
    require(oracle.decode(0x4419799a) == Fraction(5029069, 8192), "witness decode")
    lines = raw.splitlines()
    rejected(lines[:-1], "expected 4097 words")
    rejected(lines + [lines[-1]], "expected 4097 words")
    rejected([b"ff800000"] + lines[1:], "non-finite")
    rejected([b"7fc00001"] + lines[1:], "non-finite")
    rejected([b"abcdefg"] + lines[1:], "x=-2048: malformed")
    # This neighbouring word still passes the absolute error threshold.
    wrong = 0x3dcccccc
    require(abs(oracle.decode(wrong) - Fraction(1, 10)) < oracle.BOUND, "mutant")
    lines[-oracle.LOW] = f"{wrong:08x}".encode()
    rejected(lines, "x=0: got")


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rust", action="store_true", help="also compile the Rust CPU model")
    parser.add_argument("--nvrtc", type=Path, help="also inspect a freshly compiled CUDA C++ PTX")
    parser.add_argument("--assemble", action="store_true",
                        help="require identical reference PTX, cubin and disassembly fragment")
    args = parser.parse_args()
    if args.assemble and not args.nvrtc:
        parser.error("--assemble needs --nvrtc")
    with TemporaryDirectory() as scratch:
        exe = Path(scratch) / "host.exe"
        subprocess.run(["g++", *CXX_FLAGS, "division.cu", "-o", exe], cwd=HERE, check=True)
        raw = subprocess.check_output([exe])
        result = oracle.check_stream(raw)
        controls(raw)
        if args.rust:
            rust = Path(scratch) / "model.exe"
            subprocess.run(["rustc", *RUST_FLAGS, "division.rs", "-o", rust], cwd=HERE, check=True)
            other = subprocess.check_output([rust])
            require(raw.splitlines() == other.splitlines(), "Rust / C++ disagreement")
            print("PASS Rust CPU matches every C++ output word")
    current = {
        "inputs_sha256": {
            f: sha256((HERE / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for f in SOURCE
        },
        "cpu": result,
        "conditional_model": correction.compare(raw),
    }
    expected = json.loads(RECEIPT.read_text(encoding="utf-8"))
    require(current["cpu"] == expected["cpu"], "CPU evidence differs")
    require(current["inputs_sha256"] == expected["inputs_sha256"], "source hashes differ")
    model = current["conditional_model"]
    require(model == expected["conditional_model"], "arithmetic fragment evidence differs")
    print(f"PASS {result['count']} binary32 words, maximum error {result['maximum_absolute_error']}")
    print(f"PASS tighter bound rejected on {result['rejected_bound_violations']} inputs")
    print("PASS signed midpoint tests, malformed streams and one-bit negative control")
    print(f"PASS corrected model, shortcut changed {model['shortcut_disagreements']} results"
          f" and violated the bound {model['shortcut_bound_violations']} times")
    if args.nvrtc:
        from compile_ptx import compile_ptx, inspect_ptx
        binary, version = compile_ptx(args.nvrtc)
        text = binary.decode("ascii")
        inspect_ptx(text)
        try:
            inspect_ptx(text.replace("div.rn.f32", "div.approx.f32"))
        except ValueError:
            pass
        else:
            raise ValueError("PTX mutation accepted")
        same = sha256(binary).hexdigest() == expected["cuda_cpp"]["ptx_sha256"]
        print(f"PASS NVRTC {version} instruction check, reference PTX hash match = {same}")
        if args.assemble:
            from compile_ptx import assemble
            require(same, "PTX hash differs from reference")
            require(assemble(binary) == expected["assembly"], "cubin or disassembly differs")
            print("PASS reference sm_75 cubin and instruction fragment")
    print("No GPU execution. No cuda-oxide device build.")


if __name__ == "__main__":
    try:
        run()
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        sys.exit(f"FAIL {error}")
