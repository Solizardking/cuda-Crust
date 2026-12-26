// SPDX-FileCopyrightText: 2026 5200zlwz-droid
// SPDX-License-Identifier: Apache-2.0
//! CUDA-02. A Rust host replay and a source adapter for cuda-oxide.
//! The Rust device intrinsic is a trap on a host. Never invoke it there.

const LANES: usize = 4097;

#[cfg(oxide)]
use cuda_device::float::div_rn_f32;

#[cfg(not(oxide))]
#[inline(always)]
fn div_rn_f32(a: f32, b: f32) -> f32 {
    a / b
}

#[inline(always)]
fn lane_bits(i: usize) -> u32 {
    let x = i as i32 - 2048;
    div_rn_f32((3 * x + 1) as f32, 10.0_f32).to_bits()
}

// Integration point for a cuda-oxide crate, with a 1-D launch and an output
// of LANES words. The offline runner builds the host path only.
#[cfg(oxide)]
#[cuda_device::cuda_module]
pub mod kernels {
    use super::{LANES, lane_bits};
    use cuda_device::{DisjointSlice, kernel, thread};

    #[kernel]
    pub fn bounded_division(mut out: DisjointSlice<u32>) {
        let index = thread::index_1d();
        let i = index.get();
        if i < LANES {
            if let Some(slot) = out.get_mut(index) {
                *slot = lane_bits(i);
            }
        }
    }
}

#[cfg(not(oxide))]
fn main() -> std::io::Result<()> {
    use std::io::{BufWriter, Write};
    let mut out = BufWriter::new(std::io::stdout().lock());
    for i in 0..LANES {
        writeln!(out, "{:08x}", lane_bits(i))?;
    }
    out.flush()
}
