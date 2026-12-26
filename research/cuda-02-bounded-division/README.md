# CUDA-02 · Where a rounded reciprocal changes the result

The CPU replay checked all 4,097 inputs. The largest absolute error was
`1/40960`. A reciprocal multiply on its own breaks the proposed
`1/32768` limit on 136 inputs. A separate CUDA C++ run on one SM 12.0
device matched all 4,097 CPU words with both launch configurations.

## Reproduce locally

Work from [the pinned fork](https://github.com/Solizardking/cuda-Crust/tree/42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e)
with this directory added. From this directory, use Python 3.12 and a C++20
`g++` on PATH. Python uses only its standard library. The optional Rust CPU
check uses the root host toolchain. The scripts make no downloads.

```sh
python -B replay.py
python -B replay.py --rust
```

Optional CUDA C++ compiler evidence, using the absolute path to the installed
NVRTC library. On the reference Windows host with the CUDA bin directory on PATH:

```powershell
$nv = Join-Path (Split-Path (Get-Command nvcc).Source) 'nvrtc64_120_0.dll'
python -B replay.py --rust --nvrtc $nv --assemble
```

`--nvrtc` checks instructions and prints whether the PTX matches byte for byte.
Adding `--assemble` also requires `ptxas` and `cuobjdump` on PATH, identical PTX
and cubin hashes, and the listed instruction fragment. A different compiler
build can produce different bytes. No driver, device context, kernel launch
or network connection is needed. See [evidence.json](evidence.json) for the
revision, host, tool versions, flags, input hashes and results. The replay
never regenerates this reference file.

## Optional device check

The CPU and compiler replay above never launches a kernel. Its
`gpu_executed` flag refers only to that replay. The separate
[device record](device-evidence.json) uses the same input files and PTX,
reassembled for `sm_120` using `ptxas -O3`. The two images have different
hashes. The `sm_75` image was inspected only.

To **launch the kernel**, run `python -I -B verify_device.py` on a Windows
host with an idle SM 12.0 device at index 0, a compatible driver,
`nvidia-smi.exe` in System32 and the recorded CUDA 12.8 tools installed
under `CUDA_PATH_V12_8` or the default installation directory. This optional
check requires the recorded NVRTC and PTX hashes. It compares the assembled
image, launch sizes, guard counts and output with the device record.

On one RTX 5090, both 17 × 256 and 33 × 128 threads produced the same
4,097 words. Respectively 255 and 127 excess lanes had no observable
effect on the checked buffers. The 32 words before and 287 words after
the active region retained distinct fill patterns across the two launches.
Two process runs agreed. These checks observe the final contents only.
They cannot identify an instruction path or rule out transient writes.

## Domain and error argument

An active lane has `i = 0..4096`, `x = i - 2048`, and produces the binary32
bits of `(3*x + 1) / 10` in output word `i`. For a 1-D launch use
17 blocks of 256 threads and 4,097 output words. The excess lanes return.
No input buffers, reductions, atomics or cross-lane communication are used.

1. The signed numerator is in `[-6143, 6145]`. Every such integer and the
   denominator 10 are represented exactly. The numerator never vanishes.
2. The quotient magnitude lies in `[1/10, 1229/2]`, strictly inside the
   normal range and below 1024. The largest adjacent binary32 gap needed
   on this interval is `2^(9-23) = 1/16384`.
3. One correctly rounded division to nearest with ties to even gives absolute
   error at most half that gap, `1/32768`. This argument assumes those rounding
   semantics and makes no claim about approximate division.
4. At `x = 2046`, the target is `6139/10`. Word `4419799a` represents
   `5029069/8192`, off by `1/40960`. This is the largest error found and
   disproves a bound of `1/65536`. A total of 272 lanes disprove it.

## Independent checks

The C++ CPU path checks the host rounding mode and emits one lowercase
eight-digit hex word per lane. The Rust CPU path uses ordinary `f32` division.
Both streams must agree with the independently checked reference. To check a
separately captured stream in the same format, run
`python -B oracle.py words.txt`.

`oracle.py` evaluates `3*x/10 + 1/10` as exact fractions, binary-searches ordered
positive encodings, compares both distances exactly, chooses the even endpoint
on ties and restores the sign. The check uses every input. It compares the
word first, then the error bound. 820 results are exact. SHA-256 covers
lowercase words with a final LF after each. Text inputs and PTX use LF
normalization. The cubin hash covers raw bytes.

The replay probes both midpoint parities for both signs, rejects missing,
extra, malformed, infinite and NaN outputs, and changes one bit at `x = 0`.
That neighbouring result still passes the absolute bound. The encoding check
rejects it. The compiler check separately rejects a PTX mutation from
`div.rn.f32` to `div.approx.f32`.

## What the compiler evidence covers

The CUDA C++ branch uses `__fdiv_rn`. NVRTC emitted `div.rn.f32` and a 32-bit
global store. In the recorded sm_75 image, the arithmetic at offsets
`00d0–00e0` and `0100–0120` suggests the following **conditional** model.
Here `RN` rounds an entire parenthesized expression once to binary32, and
`n = 3*x + 1`.

```text
r0 = decode(0x3dcccccd)
t  = RN(1 - 10*r0)
r  = RN(t*r0 + r0)
q0 = RN(n*r)
d  = RN(n - 10*q0)
q1 = RN(r*d + q0)
```

`correction.py` rounds exact fractions to the local power-of-two spacing.
For this fragment `r = r0`. All corrected `q1` values match the exact oracle.
Keeping only `q0` changes 813 results. The first bound violation is
`x = -2044`, where the shortcut gives `-10045031/16384` instead of the nearest
`-5022515/8192`. The shortcut error is `3/81920`. This is a counterexample to
that shortcut, independent of whether any compiler selects it.

The image includes `FCHK`, a branch and a helper call. The equations assume
the path that skips the call. Neither branch selection nor the helper is
verified. This calculation covers the stated arithmetic model only.

## CUDA Rust connection and limits

The `cfg(oxide)` source in `division.rs` points to
[`cuda_device::float::div_rn_f32`](../../cuda-oxide/crates/cuda-device/src/generated/float.rs)
and the fork's [intrinsic probe](../../cuda-oxide/intrinsics/probes/div_rn_f32.ll).
The host build excludes that device-only path. The CUDA Rust backend and its
device adapter were not built. Both images came from CUDA C++. The SM 12.0
observation is confined to the recorded binary, device, driver and domain.
Driver JIT, other targets, other toolchains and fast math are untested.

OpenAI Codex (GPT-6) assisted with the source, tests, compiler checks and
this report. This experiment uses synthetic data only.
