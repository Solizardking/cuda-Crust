// SPDX-License-Identifier: Apache-2.0
//
// CUDA-04: Crust-to-GPU research bridge (Solizardking/Crust#366)
// Track A benign `cuda-oxide`-style source-level GPU kernel representation.
//
// IMPORTANT RESEARCH-SCOPE DISCLAIMER:
// - This file is a source-level research representation ONLY.
// - It is NOT compiled with `rustc`, `nvcc`, or `cargo oxide`.
// - It is NOT lowered to LLVM/NVVM IR, PTX, or SASS.
// - It is NOT executed on any GPU device.
// - It does NOT claim general native Crust-to-GPU compilation.
//
// Upstream references (Solizardking/cuda-Crust@42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e):
// - `cuda-oxide/examples/safe_vecadd/src/main.rs`
//   (sha256_lf = a60504400fb58b87d30fbdda67d4d2ead0745c22e6c8f059c100aaffa9981091)
//   - `vecadd_mut_slice`: `#[launch_contract]` L43-L47, `#[verify]` L48, `#[kernel]` L49, `fn` L50-L56
//   - `scale_bias_prefix`: `#[launch_contract]` L97-L101, `#[verify]` L102, `#[kernel]` L103, `fn` L104-L109
//   - `gather_quad_last`: `#[launch_contract]` L114-L118, `#[verify]` L119, `#[kernel]` L120, `fn` L121-L127
// - `cuda-repr/src/lib.rs`
//   (sha256_lf = afcff0a89057e6fc230ede11003b07869d18412f4336776bb0dd65ac7f6427c4)
//   - `pub unsafe trait DeviceRepr<Inner>: Sized {}` (L32)
//   - `unsafe impl<T: Copy> DeviceRepr<T> for core::num::Wrapping<T> {}` (L36)
//
// Representation note (`cuda-repr`):
//   Device buffers carry `u64` elements whose layout corresponds transparently
//   to `core::num::Wrapping<u64>` under `DeviceRepr<u64>` (`cuda-repr/src/lib.rs:L32-L36`).
//   Here the Crust model proves that all bounded arithmetic stays strictly within
//   `[0, U64_MAX]`, so wrapping never occurs on contract-satisfying inputs.
//   This is strictly distinct from IEEE-754 `f32` rounding semantics used by the
//   upstream `safe_vecadd` example.
//
// Frozen constants (shared with model/gpu_bridge_kernel.crust and oracle):
//   BLOCK_DIM = 256
//   MAX_GRID  = 65535
//   MAX_LEN   = 16777216
//   MAX_VAL   = 1000000
//   MAX_SCALE = 1000
//   MAX_BIAS  = 1000000
//   U64_MAX   = 18446744073709551615

use cuda_device::{DisjointSlice, cuda_module, kernel, launch_contract, thread, verify};

/// Frozen 1D block dimension shared with the Crust model.
pub const BLOCK_DIM: usize = 256;
/// Frozen maximum 1D grid dimension (`grid_dim <= MAX_GRID`).
pub const MAX_GRID: usize = 65535;
/// Frozen maximum logical vector length (`2^24`).
pub const MAX_LEN: usize = 16_777_216;
/// Frozen maximum element magnitude for bounded `u64` arithmetic checks (`10^6`).
pub const MAX_VAL: u64 = 1_000_000;
/// Frozen maximum affine scale factor.
pub const MAX_SCALE: u64 = 1_000;
/// Frozen maximum affine bias term (`10^6`).
pub const MAX_BIAS: u64 = 1_000_000;

/// Research-only `cuda-oxide`-style module mirroring `safe_vecadd/src/main.rs`.
#[cuda_module]
mod bounded_bridge_kernels {
    use super::*;

    /// Compute the linear 1D global thread identifier.
    /// Corresponds to Crust `launch_gid(block_idx, thread_idx)`.
    #[inline]
    pub fn linear_gid_1d() -> usize {
        (thread::blockIdx_x() as usize) * (thread::blockDim_x() as usize)
            + (thread::threadIdx_x() as usize)
    }

    /// Bounded `u64` 1D vector addition mirroring `vecadd_mut_slice`
    /// (`cuda-oxide/examples/safe_vecadd/src/main.rs:L43-L56`).
    ///
    /// - Crust correspondences: `launch_gid`, `in_bounds_1d`, `vecadd_elem`,
    ///   `cover_block`, `cover_thread`
    /// - Obligations: G1, G2, G3, G4, G8 (faults: F1, F2)
    /// - Value domain assumption: `a[idx] <= MAX_VAL`, `b[idx] <= MAX_VAL`
    ///   (transparent `u64` / `Wrapping<u64>` layout per `cuda-repr/src/lib.rs:L32-L36`)
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (a.len() >= c.len(), b.len() >= c.len(), c.len() <= MAX_LEN),
    )]
    #[verify(no_oob_idx(a, b, c), disjoint_writes(c), writes_all_elems(c))]
    #[kernel]
    pub fn vecadd_u64_mut_slice(a: &[u64], b: &[u64], c: &mut [u64]) {
        let idx = linear_gid_1d();
        if idx < c.len() {
            c[idx] = a[idx] + b[idx];
        }
    }

    /// Bounded `u64` scalar-extent affine prefix kernel mirroring `scale_bias_prefix`
    /// (`cuda-oxide/examples/safe_vecadd/src/main.rs:L97-L109`).
    ///
    /// - Crust correspondences: `launch_gid`, `in_bounds_1d`, `affine_prefix_elem`
    /// - Obligations: G1, G2, G5, G8 (faults: F2, F4)
    /// - Value domain assumption: `a[idx] <= MAX_VAL`, `scale <= MAX_SCALE`,
    ///   `bias <= MAX_BIAS` (replaces IEEE-754 `add_rn_f32`/`mul_rn_f32` with
    ///   exact bounded `u64` arithmetic)
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (a.len() >= n, c.len() >= n, n <= MAX_LEN),
    )]
    #[verify(no_oob_idx(a, c), disjoint_writes(c))]
    #[kernel]
    pub fn affine_prefix_u64(a: &[u64], c: &mut [u64], n: u32, scale: u64, bias: u64) {
        let idx = linear_gid_1d();
        if idx < n as usize {
            c[idx] = a[idx] * scale + bias;
        }
    }

    /// Bounded `u64` scaled-extent 4-element gather-sum kernel mirroring `gather_quad_last`
    /// (`cuda-oxide/examples/safe_vecadd/src/main.rs:L114-L127`).
    ///
    /// - Crust correspondences: `launch_gid`, `in_bounds_1d`, `gather4_base`,
    ///   `gather4_sum_elem`, `cover_block`, `cover_thread`
    /// - Obligations: G1, G2, G3, G6, G7, G8 (faults: F1, F2, F3)
    /// - Value domain assumption: each `x[4 * i + k] <= MAX_VAL` for `k in 0..4`
    /// - Difference from upstream: reduces all 4 elements `(x0 + x1) + (x2 + x3)`
    ///   instead of selecting only `x[4 * i + 3]`
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (x.len() >= 4 * out.len(), out.len() <= MAX_LEN),
    )]
    #[verify(no_oob_idx(x, out), disjoint_writes(out), writes_all_elems(out))]
    #[kernel]
    pub fn gather4_sum_u64(x: &[u64], mut out: DisjointSlice<u64>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(slot) = out.get_mut(idx) {
            let base = 4 * i;
            *slot = (x[base] + x[base + 1]) + (x[base + 2] + x[base + 3]);
        }
    }
}
