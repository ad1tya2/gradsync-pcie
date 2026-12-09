// Minimal STREAM-like host memory bandwidth test (copy, add, triad), OpenMP.
// Build: gcc -O3 -march=native -fopenmp stream.c -o stream
// Run:   OMP_NUM_THREADS=N OMP_PROC_BIND=spread OMP_PLACES=cores ./stream [MiB per array, default 2048]
// Reports best-of-10 GB/s per kernel (STREAM convention: bytes counted = arrays touched x size).
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static double now(void) { return omp_get_wtime(); }

int main(int argc, char **argv) {
    size_t mib = argc > 1 ? (size_t)atol(argv[1]) : 2048;
    size_t n = mib * 1024 * 1024 / sizeof(double);
    double *a = aligned_alloc(64, n * sizeof(double));
    double *b = aligned_alloc(64, n * sizeof(double));
    double *c = aligned_alloc(64, n * sizeof(double));
    if (!a || !b || !c) { fprintf(stderr, "alloc failed\n"); return 1; }
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.0; }  // first touch: pages land on the toucher's NUMA node

    double best[3] = {1e30, 1e30, 1e30};
    const double s = 3.0;
    for (int it = 0; it < 10; it++) {
        double t = now();
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) c[i] = a[i];
        t = now() - t; if (t < best[0]) best[0] = t;
        t = now();
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) c[i] = a[i] + b[i];
        t = now() - t; if (t < best[1]) best[1] = t;
        t = now();
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; i++) a[i] = b[i] + s * c[i];
        t = now() - t; if (t < best[2]) best[2] = t;
    }
    double bytes = (double)n * sizeof(double);
    printf("threads=%d mib=%zu copy_GBps=%.1f add_GBps=%.1f triad_GBps=%.1f check=%.1f\n", omp_get_max_threads(), mib,
           2 * bytes / best[0] / 1e9, 3 * bytes / best[1] / 1e9, 3 * bytes / best[2] / 1e9, a[n / 2]);
    return 0;
}
