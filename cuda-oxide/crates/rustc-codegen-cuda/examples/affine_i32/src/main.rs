/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Minimal benign affine integer kernel: `out[i] = in[i] * SCALE + OFFSET`.
//!
//! The kernel is deliberately small and arithmetic-only: it reads one `i32`
//! slice, writes one `i32` [`DisjointSlice`], and performs a wrapping
//! multiply-add. No memory allocation, no atomics, no shared state, no I/O and
//! no external inputs -- which makes it a stable subject for artifact
//! provenance work: the only thing that can change the emitted PTX is a change
//! to the source or to the pinned build environment.
//!
//! Build (device side only, no GPU required):
//!
//! ```text
//! cargo oxide build affine_i32 --arch sm_86
//! ```
//!
//! which leaves `affine_i32.ptx` next to this manifest.
//!
//! Like `toolchain_pairing_smoke`, `main` never launches a kernel: it exists
//! to prove the device code compiles and to carry the smoketest
//! standard-category success marker. Runtime execution is out of scope here.

use cuda_device::{DisjointSlice, kernel, thread};
use cuda_host::cuda_module;

// =============================================================================
// KERNEL - This gets compiled to PTX by rustc-codegen-cuda
// =============================================================================

/// Affine integer transform kernel: `output[i] = input[i] * SCALE + OFFSET`.
///
/// This function exists in both host MIR and device PTX:
/// - Host: the body is never called, but its types are checked
/// - Device: compiled to PTX by the mir-importer pipeline
#[cuda_module]
mod kernels {
    use super::*;

    /// Multiplier applied to every input element.
    ///
    /// A provenance negative control changes this single line and requires the
    /// rebuilt PTX hash to differ from the recorded one.
    const SCALE: i32 = 3;

    /// Value added to each scaled element.
    const OFFSET: i32 = 7;

    #[kernel]
    pub fn affine_i32(input: &[i32], mut output: DisjointSlice<i32>) {
        let idx = thread::index_1d();
        let idx_raw = idx.get();
        if let Some(slot) = output.get_mut(idx) {
            *slot = input[idx_raw].wrapping_mul(SCALE).wrapping_add(OFFSET);
        }
    }
}

// =============================================================================
// HOST CODE - This gets compiled to native x86_64 by LLVM
// =============================================================================

fn main() {
    // Compile-only on purpose: this example reports device compilation and PTX
    // generation, not kernel execution. The SUCCESS marker satisfies the
    // smoketest standard-category pass rule on both GPU and GPU-less hosts.
    println!("affine_i32: device compile-only (SCALE=3, OFFSET=7) - SUCCESS");
}
