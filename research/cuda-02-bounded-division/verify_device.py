# SPDX-FileCopyrightText: 2026 5200zlwz-droid
# SPDX-License-Identifier: Apache-2.0
"""Local supplemental CUDA C++ check. No account, network or Rust device build."""
import ctypes as c
from contextlib import ExitStack
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
import subprocess
import tempfile

SOURCE = Path(__file__).resolve().parent
COMMIT = "42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e"
LANES = 4097
BINS = Path(os.environ.get("CUDA_PATH_V12_8", r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8")) / "bin"
DRIVER_BIN = Path(os.environ["SystemRoot"]) / "System32"
I, U, V, P, Z = c.c_int, c.c_uint, c.c_void_p, c.c_uint64, c.c_size_t
ref = c.byref


def expect(condition, msg):
    if not condition:
        raise RuntimeError(msg)


def source_module(name):
    spec = spec_from_file_location(name, SOURCE / (name + ".py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_device(image):
    drv = c.WinDLL(str(DRIVER_BIN / "nvcuda.dll"))

    def call(which, *args):
        rc = getattr(drv, which)(*args)
        if rc:
            raise RuntimeError(f"{which} returned {rc}")

    call("cuInit", U(0))
    device, version, major, minor = I(), I(), I(), I()
    name = c.create_string_buffer(160)
    call("cuDriverGetVersion", ref(version))
    call("cuDeviceGet", ref(device), I(0))
    call("cuDeviceGetName", name, I(len(name)), device)
    call("cuDeviceGetAttribute", ref(major), I(75), device)
    call("cuDeviceGetAttribute", ref(minor), I(76), device)
    expect((major.value, minor.value) == (12, 0), "This cubin check requires SM 12.0")
    captures = []
    with ExitStack() as scope:
        ctx, module, fn = V(), V(), V()
        call("cuCtxCreate_v2", ref(ctx), U(4), device)
        scope.callback(call, "cuCtxDestroy_v2", ctx)
        call("cuModuleLoadData", ref(module), c.c_char_p(image))
        scope.callback(call, "cuModuleUnload", module)
        call("cuModuleGetFunction", ref(fn), module, c.c_char_p(b"bounded_division"))
        mem = P()
        prefix = 32
        words = prefix + 4352 + 32
        call("cuMemAlloc_v2", ref(mem), Z(4 * words))
        scope.callback(call, "cuMemFree_v2", mem)
        dst = P(mem.value + 4 * prefix)
        params = (V * 1)(c.addressof(dst))
        host = (U * words)()
        for grid, block, sentinel in ((17, 256, 0x7fc01234), (33, 128, 0xffc05678)):
            expect(LANES <= grid * block <= words - prefix, "grid size")
            call("cuMemsetD32_v2", mem, U(sentinel), Z(words))
            call("cuLaunchKernel", fn, U(grid), U(1), U(1), U(block), U(1), U(1),
                 U(0), V(), params, V())
            call("cuCtxSynchronize")
            call("cuMemcpyDtoH_v2", host, mem, Z(c.sizeof(host)))
            expect(all(v == sentinel for v in host[:prefix]), "write before lane zero")
            expect(all(v == sentinel for v in host[prefix + LANES:]), "write after lane 4096")
            body = host[prefix:prefix+LANES]
            expect(sentinel not in body, "unwritten active lane")
            captures.append(({"blocks": grid, "threads": block, "excess_lanes": grid * block - LANES,
                              "prefix_untouched_words": prefix,
                              "suffix_untouched_words": words - prefix - LANES,
                              "canary": f"{sentinel:08x}"}, body))
    return name.value.decode("ascii"), version.value, captures


def run():
    state = json.loads((SOURCE/"evidence.json").read_text(encoding="utf-8"))
    expect(state["reference_commit"] == COMMIT, "source commit")
    for f, digest in state["inputs_sha256"].items():
        data = (SOURCE/f).read_bytes().replace(b"\r\n", b"\n")
        expect(sha256(data).hexdigest() == digest, f"changed input {f}")
    nvrtc = BINS / "nvrtc64_120_0.dll"
    expect(sha256(nvrtc.read_bytes()).hexdigest() == state["cuda_cpp"]["library_sha256"],
           "compiler build mismatch")
    compiler, oracle = source_module("compile_ptx"), source_module("oracle")
    with os.add_dll_directory(str(BINS)):
        ptx, version = compiler.compile_ptx(nvrtc)
    expect(sha256(ptx).hexdigest() == state["cuda_cpp"]["ptx_sha256"], "unexpected PTX")
    compiler.inspect_ptx(ptx.decode("ascii"))
    assembler = BINS/"ptxas.exe"
    flags = ["-arch=sm_120", "-O3"]
    with tempfile.TemporaryDirectory() as root:
        temp = Path(root)
        (temp/"test.ptx").write_bytes(ptx)
        subprocess.run([str(assembler), *flags, "test.ptx", "-o", "test.cubin"], cwd=temp, check=True)
        image = (temp/"test.cubin").read_bytes()
    load, watts, driver = subprocess.check_output([
        str(DRIVER_BIN/"nvidia-smi.exe"), "--id=0",
        "--query-gpu=utilization.gpu,power.draw,driver_version", "--format=csv,noheader,nounits"
    ], text=True).strip().split(", ")
    expect(int(load) < 32 and float(watts) < 95, "GPU busy")
    gpu, api, captures = check_device(image)
    expect(captures[0][1] == captures[1][1], "launch shape changed results")
    raw = b"".join(b"%08x\n" % x for x in captures[0][1])
    report = oracle.check_stream(raw)
    expect(report == state["cpu"], "mismatch with reference CPU results")
    return dict(
        scope="Supplemental local observation on one device of a freshly assembled SM 12.0 CUDA C++ cubin",
        source=COMMIT, ptx_sha256=sha256(ptx).hexdigest(),
        nvrtc=version, ptxas=subprocess.check_output([str(assembler),"--version"],text=True).splitlines()[-1],
        assembler_args=flags, cubin_sha256=sha256(image).hexdigest(),
        device=gpu, driver=driver, api_version=api, launches=[c[0] for c in captures],
        device_words_unchanged_across_shapes=True, matches_cpu=True, oracle=report,
        limits=("This does not test the reference SM 7.5 binary or the Rust device adapter. "
                "It does not establish branch selection, general hardware semantics, or behavior outside this domain."),
        disclosure="AI-assisted with OpenAI Codex (GPT-6)."
    )


if __name__ == "__main__":
    observed = run()
    print(json.dumps(observed, indent=2))
    reference = json.loads((SOURCE / "device-evidence.json").read_text(encoding="utf-8"))
    for key in ("source", "ptx_sha256", "assembler_args", "cubin_sha256", "launches", "oracle"):
        expect(observed[key] == reference[key], f"device evidence mismatch: {key}")
    print("PASS SM 12.0 image, launch guards and all 4097 output words")
