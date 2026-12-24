/*
 * SPDX-License-Identifier: Apache-2.0
 *
 * Original C99 SIMT grid/block host simulator for CUDA-01 integer kernel parity
 * (Solizardking/Crust#363). Mirrors the exact 1D block/thread indexing and
 * tree-stride block reduction of `kernel_src/integer_parity_kernels.rs` in
 * exact `int64_t` arithmetic on the host CPU.
 *
 * NOTE: This is a host CPU SIMT simulator, NOT physical NVIDIA GPU execution.
 */

#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define BLOCK_DIM 256U
#define REDUCE_MAX_LEN 65536U
#define VECADD_MAX_ABS ((int64_t)((1ULL << 62) - 1ULL))
#define REDUCE_MAX_ABS ((int64_t)((1ULL << 46) - 1ULL))

static int within_abs_bound(int64_t v, int64_t max_abs) {
    return (v >= -max_abs) && (v <= max_abs);
}

static int run_vecadd(size_t n) {
    if (n == 0) {
        fprintf(stderr, "error: n must be >= 1\n");
        return 2;
    }
    int64_t *a = (int64_t *)calloc(n, sizeof(int64_t));
    int64_t *b = (int64_t *)calloc(n, sizeof(int64_t));
    int64_t *c = (int64_t *)calloc(n, sizeof(int64_t));
    if (!a || !b || !c) {
        fprintf(stderr, "error: allocation failed\n");
        free(a);
        free(b);
        free(c);
        return 3;
    }

    for (size_t i = 0; i < n; ++i) {
        if (scanf("%" SCNd64, &a[i]) != 1) {
            fprintf(stderr, "error: failed reading a[%zu]\n", i);
            free(a); free(b); free(c);
            return 2;
        }
        if (!within_abs_bound(a[i], VECADD_MAX_ABS)) {
            fprintf(stderr, "error: a[%zu] out of overflow-avoiding domain\n", i);
            free(a); free(b); free(c);
            return 4;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        if (scanf("%" SCNd64, &b[i]) != 1) {
            fprintf(stderr, "error: failed reading b[%zu]\n", i);
            free(a); free(b); free(c);
            return 2;
        }
        if (!within_abs_bound(b[i], VECADD_MAX_ABS)) {
            fprintf(stderr, "error: b[%zu] out of overflow-avoiding domain\n", i);
            free(a); free(b); free(c);
            return 4;
        }
    }

    /* Simulate 1D CUDA grid launch: gridDim.x = ceil(n / 256), blockDim.x = 256 */
    size_t grid_dim = (n + BLOCK_DIM - 1U) / BLOCK_DIM;
    for (size_t block_idx = 0; block_idx < grid_dim; ++block_idx) {
        for (size_t thread_idx = 0; thread_idx < BLOCK_DIM; ++thread_idx) {
            size_t idx = block_idx * BLOCK_DIM + thread_idx;
            if (idx < n) {
                c[idx] = a[idx] + b[idx];
            }
        }
    }

    for (size_t i = 0; i < n; ++i) {
        printf("%" PRId64 "%s", c[i], (i + 1U < n) ? " " : "\n");
    }

    free(a);
    free(b);
    free(c);
    return 0;
}

static int run_reduce(size_t n) {
    if (n == 0 || n > REDUCE_MAX_LEN) {
        fprintf(stderr, "error: reduce n must be in 1..%u\n", REDUCE_MAX_LEN);
        return 4;
    }
    int64_t *input = (int64_t *)calloc(n, sizeof(int64_t));
    size_t grid_dim = (n + BLOCK_DIM - 1U) / BLOCK_DIM;
    int64_t *block_sums = (int64_t *)calloc(grid_dim, sizeof(int64_t));
    if (!input || !block_sums) {
        fprintf(stderr, "error: allocation failed\n");
        free(input);
        free(block_sums);
        return 3;
    }

    for (size_t i = 0; i < n; ++i) {
        if (scanf("%" SCNd64, &input[i]) != 1) {
            fprintf(stderr, "error: failed reading input[%zu]\n", i);
            free(input); free(block_sums);
            return 2;
        }
        if (!within_abs_bound(input[i], REDUCE_MAX_ABS)) {
            fprintf(stderr, "error: input[%zu] out of overflow-avoiding domain\n", i);
            free(input); free(block_sums);
            return 4;
        }
    }

    /* Simulate 1D CUDA block tree-stride reduction in shared memory */
    for (size_t block_idx = 0; block_idx < grid_dim; ++block_idx) {
        int64_t smem[BLOCK_DIM];
        for (size_t t = 0; t < BLOCK_DIM; ++t) {
            size_t idx = block_idx * BLOCK_DIM + t;
            smem[t] = (idx < n) ? input[idx] : 0;
        }
        for (size_t stride = BLOCK_DIM / 2U; stride > 0U; stride >>= 1U) {
            for (size_t t = 0; t < stride; ++t) {
                smem[t] += smem[t + stride];
            }
        }
        block_sums[block_idx] = smem[0];
    }

    /* Final bounded reduction across block_sums */
    int64_t total = 0;
    for (size_t b = 0; b < grid_dim; ++b) {
        total += block_sums[b];
    }

    printf("%" PRId64 "\n", total);
    for (size_t b = 0; b < grid_dim; ++b) {
        printf("%" PRId64 "%s", block_sums[b], (b + 1U < grid_dim) ? " " : "\n");
    }

    free(input);
    free(block_sums);
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <vecadd|reduce> <n>\n", argv[0]);
        return 2;
    }
    char *end = NULL;
    errno = 0;
    unsigned long long parsed = strtoull(argv[2], &end, 10);
    if (errno != 0 || !end || *end != '\0') {
        fprintf(stderr, "error: invalid n: %s\n", argv[2]);
        return 2;
    }
    size_t n = (size_t)parsed;
    if (strcmp(argv[1], "vecadd") == 0) {
        return run_vecadd(n);
    }
    if (strcmp(argv[1], "reduce") == 0) {
        return run_reduce(n);
    }
    fprintf(stderr, "error: unknown mode: %s\n", argv[1]);
    return 2;
}
