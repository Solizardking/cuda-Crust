// SPDX-FileCopyrightText: 2026 5200zlwz-droid
// SPDX-License-Identifier: Apache-2.0
// CUDA-02. The CPU branch is a separate observation, never a GPU fallback.
#if defined(__CUDACC__)
#define LANE_FN __device__ __forceinline__
#else
#include <bit>
#include <cfenv>
#include <cstdint>
#include <cstdio>
#include <limits>

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
              std::numeric_limits<float>::digits == 24);
#define LANE_FN inline
#endif

// Contract: index 0..4096, one output word per active one-dimensional lane.
LANE_FN float lane_value(unsigned index) {
    const int x = static_cast<int>(index) - 2048;
    const float numerator = static_cast<float>(3 * x + 1);
#if defined(__CUDACC__)
    return __fdiv_rn(numerator, 10.0f);
#else
    return numerator / 10.0f;
#endif
}

#if defined(__CUDACC__)
extern "C" __global__ void bounded_division(unsigned *out) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 4097u) {
        out[i] = __float_as_uint(lane_value(i));
    }
}
#else
int main() {
    if (std::fegetround() != FE_TONEAREST) {
        return 2;
    }
    for (unsigned i = 0; i < 4097u; ++i) {
        const auto word = std::bit_cast<std::uint32_t>(lane_value(i));
        if (std::printf("%08x\n", static_cast<unsigned>(word)) < 0) {
            return 3;
        }
    }
    return std::fflush(stdout) == 0 ? 0 : 4;
}
#endif
