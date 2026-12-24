// SPDX-License-Identifier: Apache-2.0
//
// Original research contribution for Solizardking/Crust#363 (slot CUDA-01).
// Studies the `cuda-oxide` kernel surface of NVIDIA/cuda-rust (Apache-2.0,
// upstream fork pinned at 42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e).
// No upstream source code is copied here.
//
// STATUS: Source-level CUDA-Rust kernel specification only.
// NOT compiled with cargo-oxide / nvcc and NOT executed on a physical NVIDIA GPU
// in this macOS ARM64 host submission.

#![allow(dead_code)]

use cuda_device::{cuda_module, kernel, launch_contract, thread, verify};

/// Maximum absolute input value for overflow-free signed 64-bit vector addition:
/// |a[i]| <= 2^62 - 1 and |b[i]| <= 2^62 - 1 => |a[i] + b[i]| <= 2^63 - 2 < i64::MAX.
pub const VECADD_MAX_ABS: i64 = (1_i64 << 62) - 1;

/// Fixed 1D thread-block dimension used by both kernels.
pub const BLOCK_DIM: usize = 256;

/// Maximum vector length for bounded reduction (256 blocks * 256 threads).
pub const REDUCE_MAX_LEN: usize = 65_536;

/// Maximum absolute input value for overflow-free 64-bit bounded reduction:
/// n <= 2^16 and |x[i]| <= 2^46 - 1 => |sum(x)| <= 2^62 - 2^16 < i64::MAX.
pub const REDUCE_MAX_ABS: i64 = (1_i64 << 46) - 1;

#[cuda_module]
mod integer_parity_kernels {
    use super::*;

    /// 1D overflow-avoiding signed 64-bit vector addition:
    ///   c[idx] = a[idx] + b[idx]   for 0 <= idx < c.len()
    ///
    /// Preconditions (enforced by host caller / domain contract):
    /// - `a.len() == b.len() == c.len()`
    /// - For every `i`, `|a[i]| <= VECADD_MAX_ABS` and `|b[i]| <= VECADD_MAX_ABS`
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (a.len() >= c.len(), b.len() >= c.len()),
    )]
    #[verify(no_oob_idx(a, b, c), disjoint_writes(c), writes_all_elems(c))]
    #[kernel]
    pub fn vecadd_i64_bounded(a: &[i64], b: &[i64], c: &mut [i64]) {
        let idx = (thread::blockIdx_x() as usize) * (thread::blockDim_x() as usize)
            + (thread::threadIdx_x() as usize);
        if idx < c.len() {
            c[idx] = a[idx] + b[idx];
        }
    }

    /// 1D bounded block reduction (one output sum per 256-thread block):
    ///   block_sums[b] = sum_{t=0..255, b*256+t < input.len()} input[b*256 + t]
    ///
    /// Preconditions (enforced by host caller / domain contract):
    /// - `1 <= input.len() <= REDUCE_MAX_LEN`
    /// - `block_sums.len() == (input.len() + BLOCK_DIM - 1) / BLOCK_DIM`
    /// - For every `i`, `|input[i]| <= REDUCE_MAX_ABS`
    #[launch_contract(
        domain = 1,
        block = (256, 1, 1),
        requires = (block_sums.len() >= 1),
    )]
    #[verify(no_oob_idx(input, block_sums), disjoint_writes(block_sums))]
    #[kernel]
    pub fn block_reduce_sum_i64_bounded(input: &[i64], block_sums: &mut [i64]) {
        let b = thread::blockIdx_x() as usize;
        let t = thread::threadIdx_x() as usize;
        // Host-verified deterministic reduction model: thread 0 of each block
        // accumulates its disjoint 256-element tile without wraparound.
        if t == 0 && b < block_sums.len() {
            let start = b * BLOCK_DIM;
            let end = if start + BLOCK_DIM < input.len() {
                start + BLOCK_DIM
            } else {
                input.len()
            };
            let mut acc: i64 = 0;
            let mut i = start;
            while i < end {
                acc += input[i];
                i += 1;
            }
            block_sums[b] = acc;
        }
    }
}
