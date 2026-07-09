/* kingship/membw_read — MEASURE READ-only aggregate bandwidth (the one physics-floor wants).
 *
 * Why a third bench: memcpy moves read+write traffic. LLM weight-streaming during decode is
 * READ-dominated (weights in, activations out are tiny). Feeding the memcpy "copy" or "R+W"
 * number into physics-floor.py mis-sizes the ceiling and can fake a SUSPECT/IMPOSSIBLE flag.
 * This kernel only reads, multi-threaded, anti-elision via volatile sink.
 *
 * LESSON (caught live, THREE bench traps in one session):
 *   1. -O3 deletes a dead memcpy    -> "inf GB/s"   (membw.c: anti-elision dependency)
 *   2. one dependent accumulator    -> 57 GB/s      (ALU-bound: measures add latency, not memory)
 *   3. scalar loads, 8 chains       -> 78 GB/s      (still under-saturates Apple Silicon's load units)
 * memcpy's hand-tuned SIMD hits ~160 GB/s copy on the same box. TRUE peak bandwidth needs a
 * VECTORIZED (NEON/SIMD) read kernel; precise peak is its own rabbit hole. PRACTICAL RULE:
 * use the memcpy COPY rate (membw_mt "copy") as the read-bandwidth LOWER BOUND for --bw, know the
 * real peak is higher, and never treat any single bench figure as the exact hardware ceiling.
 *
 * Build:  clang -O3 -pthread -o membw_read membw_read.c
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <pthread.h>

#define NT 16                       /* set to cores - 2 for your box */
#define GB (size_t)1024 * 1024 * 1024

typedef struct { volatile unsigned long *a; size_t n; int iters; volatile unsigned long sink; } arg;

static void *work(void *p) {
    arg *x = p;
    size_t words = (x->n / sizeof(unsigned long)) & ~(size_t)7;   /* multiple of 8 */
    unsigned long a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;        /* 8 independent chains */
    for (int i = 0; i < x->iters; i++)
        for (size_t j = 0; j < words; j += 8) {
            a0 += x->a[j];   a1 += x->a[j+1]; a2 += x->a[j+2]; a3 += x->a[j+3];
            a4 += x->a[j+4]; a5 += x->a[j+5]; a6 += x->a[j+6]; a7 += x->a[j+7];
        }
    x->sink = a0+a1+a2+a3+a4+a5+a6+a7;
    return NULL;
}

int main(void) {
    size_t n = 1 * GB;
    int iters = 6;
    pthread_t th[NT];
    arg ar[NT];
    for (int t = 0; t < NT; t++) {
        ar[t].a = malloc(n);
        memset((void *)ar[t].a, 1, n);       /* fault in */
        ar[t].n = n; ar[t].iters = iters; ar[t].sink = 0;
    }
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int t = 0; t < NT; t++) pthread_create(&th[t], NULL, work, &ar[t]);
    for (int t = 0; t < NT; t++) pthread_join(th[t], NULL);
    clock_gettime(CLOCK_MONOTONIC, &t1);

    double s = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    double gb = (double)NT * iters * n / 1e9;
    unsigned long guard = 0; for (int t = 0; t < NT; t++) guard ^= ar[t].sink;
    printf("%d threads READ-only: %.0f GB in %.3fs -> %.0f GB/s read bandwidth (feed THIS to --bw) [g=%lu]\n",
           NT, gb, s, gb / s, guard & 1);
    return 0;
}
