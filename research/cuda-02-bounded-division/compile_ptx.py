# SPDX-FileCopyrightText: 2026 5200zlwz-droid
# SPDX-License-Identifier: Apache-2.0
"""Optional compiler-only evidence. No driver calls, context, GPU or JIT."""
import argparse
import ctypes as c
import hashlib
import json
from pathlib import Path
import re


SOURCE = Path(__file__).with_name("division.cu")
OPTIONS = ("--std=c++17", "--gpu-architecture=compute_75", "--prec-div=true",
           "--ftz=false", "--fmad=false")


def compile_ptx(library):
    nv = c.CDLL(str(library.resolve(strict=True)))
    program = c.c_void_p()
    major, minor = c.c_int(), c.c_int()

    def check(result):
        if result:
            raise RuntimeError(f"NVRTC status {result}")

    def output(name):
        size = c.c_size_t()
        check(getattr(nv, f"nvrtcGet{name}Size")(program, c.byref(size)))
        buf = c.create_string_buffer(size.value)
        check(getattr(nv, f"nvrtcGet{name}")(program, buf))
        return buf.value

    check(nv.nvrtcVersion(c.byref(major), c.byref(minor)))
    source = SOURCE.read_bytes().replace(b"\r\n", b"\n")
    check(nv.nvrtcCreateProgram(c.byref(program), source, b"division.cu",
                                0, None, None))
    try:
        flags = (c.c_char_p * len(OPTIONS))(*(v.encode() for v in OPTIONS))
        result = nv.nvrtcCompileProgram(program, len(flags), flags)
        if result:
            raise RuntimeError(output("ProgramLog").decode(errors="replace"))
        ptx = output("PTX").replace(b"\r\n", b"\n")
    finally:
        check(nv.nvrtcDestroyProgram(c.byref(program)))
    return ptx, f"{major.value}.{minor.value}"


def inspect_ptx(text):
    asm = re.sub(r"//[^\n]*", "", text)
    entries = re.findall(r"\.entry\s+(\w+)\s*\(", asm)
    if entries != ["bounded_division"]:
        raise ValueError(f"unexpected PTX entries {entries}")
    if not re.search(r"(?m)^\s*div\.rn\.f32\s+", asm):
        raise ValueError("expected explicit div.rn.f32 missing")
    if re.search(r"\b(div|rcp)\.(approx|full)\b", asm):
        raise ValueError("approximate operation in PTX")
    if not re.search(r"(?m)^\s*st\.global\.\w*32\s+", asm):
        raise ValueError("missing 32-bit global store")


def assemble(ptx):
    """Optional reference-image comparison. Never load the image."""
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        source = root / "division.ptx"
        image = root / "division.cubin"
        source.write_bytes(ptx)
        subprocess.run(["ptxas", "-arch=sm_75", "-O3", source, "-o", image], check=True)
        listing = subprocess.check_output(["cuobjdump", "--dump-sass", image]).decode("ascii")
        words = re.findall(r"/\*([0-9a-fA-F]{4})\*/\s+([^;]+);", listing)
        fragment = {pc.lower(): " ".join(op.split()) for pc, op in words
                    if 0x80 <= int(pc, 16) <= 0x1a0}
        return {"target": "sm_75", "optimization": "-O3",
                "cubin_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
                "observed_fragment": fragment}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nvrtc", type=Path, help="path to the CUDA toolkit NVRTC library")
    parser.add_argument("--save-ptx", type=Path)
    args = parser.parse_args()
    binary, version = compile_ptx(args.nvrtc)
    if args.save_ptx:
        args.save_ptx.write_bytes(binary)
    inspect_ptx(binary.decode("ascii"))
    print(json.dumps({
        "compiler": "NVRTC " + version, "options": OPTIONS,
        "ptx_sha256": hashlib.sha256(binary).hexdigest(),
        "entry": "bounded_division", "instruction": "div.rn.f32",
        "device_execution": False,
    }, indent=2))
