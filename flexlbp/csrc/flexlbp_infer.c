/* flexlbp_infer.c: the deployed FLEX-LBP descriptor in C (inference only, single precision, one thread).

   It reimplements FLEXLBP.forward of flexlbp/layer.py for a trained model, whose parameters are frozen, and the
   postprocessing of flexlbp/postprocess.py. Once the model is trained, every sampling offset is a constant, so each
   neighbor is read with a fixed 2x2 bilinear stencil, the comparisons are plain float tests and the histograms are
   integer counts.

   flexlbp/compiled.py builds it on first use:
     gcc -O3 -march=native -ffp-contract=off -shared -fPIC -o libflexlbp.so flexlbp_infer.c -lm
   -ffp-contract=off keeps PyTorch's order of multiplications and additions (no fused multiply-add).
*/
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define K 8
#define NBIN 256
#define NPAIR 9
#define NBRANCH 3
#define NU2 59
#define DIM (NBRANCH * NPAIR * 2 * NBIN)      /* 13,824 */
#define DIM_U2 (NBRANCH * NPAIR * 2 * NU2)    /* 3,186 */

typedef struct {
    float M[9];         /* color transform, row-major: output channel i = sum_j M[3i+j] * input channel j */
    float steps;        /* quantization: number of gray levels minus one (0 = no quantization) */
    float ox[K], oy[K]; /* neighbor offsets in pixels (x to the right, y downward) */
    float thr[K];       /* per-direction comparison thresholds */
    int pad;            /* reflect padding of the image, larger than every offset plus one */
} branch_t;

static const int PAIR_I[NPAIR] = {0, 0, 0, 1, 1, 1, 2, 2, 2};   /* center channel */
static const int PAIR_J[NPAIR] = {0, 1, 2, 0, 1, 2, 0, 1, 2};   /* neighbor channel */

typedef struct {
    int H, W, maxpad;
    float *q;        /* 3 x H x W: color-transformed, quantized image (the centers) */
    float *qp;       /* 3 x (H+2p) x (W+2p): the same image, reflect-padded */
    float *nb;       /* 3 x K x H x W: bilinear neighbor samples */
    uint32_t *sc;    /* H x W sign codes of one channel pair */
    uint32_t *mc;    /* H x W magnitude codes of one channel pair */
    int32_t cnt[DIM];
    int u2[NBIN];
} work_t;

static int reflect_index(int i, int n) {          /* PyTorch 'reflect' padding: the edge pixel is not repeated */
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * (n - 1) - i;
    }
    return i;
}

static int transitions(int c) {                   /* circular 0/1 transitions of an 8-bit code */
    int t = 0;
    for (int i = 0; i < K; i++) t += ((c >> i) & 1) != ((c >> ((i + 1) % K)) & 1);
    return t;
}

void *flex_alloc(int H, int W, int maxpad) {
    work_t *w = calloc(1, sizeof(work_t));
    if (!w) return NULL;
    w->H = H; w->W = W; w->maxpad = maxpad;
    size_t n = (size_t)H * W, np = (size_t)(H + 2 * maxpad) * (W + 2 * maxpad);
    w->q = aligned_alloc(64, 3 * n * sizeof(float) + 64);
    w->qp = aligned_alloc(64, 3 * np * sizeof(float) + 64);
    w->nb = aligned_alloc(64, 3 * K * n * sizeof(float) + 64);
    w->sc = aligned_alloc(64, n * sizeof(uint32_t) + 64);
    w->mc = aligned_alloc(64, n * sizeof(uint32_t) + 64);
    if (!w->q || !w->qp || !w->nb || !w->sc || !w->mc) return NULL;
    int idx = 0;                                  /* uniform codes in increasing order, then one shared bin */
    for (int c = 0; c < NBIN; c++) w->u2[c] = transitions(c) <= 2 ? idx++ : -1;
    for (int c = 0; c < NBIN; c++) if (w->u2[c] < 0) w->u2[c] = idx;
    return w;
}

void flex_free(void *p) {
    work_t *w = p;
    if (!w) return;
    free(w->q); free(w->qp); free(w->nb); free(w->sc); free(w->mc); free(w);
}

/* Counts of one branch: cnt[(pair * 2 + c) * 256 + code], c = 0 sign, 1 magnitude. */
static void branch_counts(work_t *w, const float *img, const branch_t *b, int32_t *cnt) {
    const int H = w->H, W = w->W, N = H * W, p = b->pad;
    const int Hp = H + 2 * p, Wp = W + 2 * p;
    const float *r = img, *g = img + N, *bl = img + 2 * N;

    /* 1. color transform, clipping and rounding to the learned number of gray levels */
    for (int c = 0; c < 3; c++) {
        const float m0 = b->M[3 * c], m1 = b->M[3 * c + 1], m2 = b->M[3 * c + 2];
        float *qc = w->q + (size_t)c * N;
        for (int i = 0; i < N; i++) qc[i] = m0 * r[i] + m1 * g[i] + m2 * bl[i];
        if (b->steps > 0.0f) {
            const float s = b->steps;
            for (int i = 0; i < N; i++) {
                float v = qc[i];
                v = v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v);
                qc[i] = nearbyintf(v * s) / s;     /* round half to even, as torch.round */
            }
        }
    }

    /* 2. reflect padding */
    for (int c = 0; c < 3; c++) {
        const float *qc = w->q + (size_t)c * N;
        float *dst = w->qp + (size_t)c * Hp * Wp;
        for (int y = 0; y < Hp; y++) {
            const float *src = qc + (size_t)reflect_index(y - p, H) * W;
            float *row = dst + (size_t)y * Wp;
            for (int x = 0; x < p; x++) row[x] = src[reflect_index(x - p, W)];
            memcpy(row + p, src, (size_t)W * sizeof(float));
            for (int x = p + W; x < Wp; x++) row[x] = src[reflect_index(x - p, W)];
        }
    }

    /* 3. neighbor samples: one fixed 2x2 bilinear stencil per direction (weights as in torch grid_sample) */
    for (int k = 0; k < K; k++) {
        const float fx = b->ox[k], fy = b->oy[k];
        const int x0 = (int)floorf(fx), y0 = (int)floorf(fy);
        const float wx = fx - (float)x0, wy = fy - (float)y0;
        const float e = 1.0f - wx, s = 1.0f - wy;
        const float nw = s * e, ne = s * wx, sw = wy * e, se = wy * wx;
        for (int c = 0; c < 3; c++) {
            const float *base = w->qp + (size_t)c * Hp * Wp;
            float *out = w->nb + ((size_t)c * K + k) * N;
            for (int y = 0; y < H; y++) {
                const float *r0 = base + (size_t)(y + y0 + p) * Wp + (x0 + p);
                const float *r1 = r0 + Wp;
                float *o = out + (size_t)y * W;
                for (int x = 0; x < W; x++)
                    o[x] = nw * r0[x] + ne * r0[x + 1] + sw * r1[x] + se * r1[x + 1];
            }
        }
    }

    /* 4. per channel pair: image mean of the magnitudes, then sign and magnitude codes and their histograms */
    for (int pi = 0; pi < NPAIR; pi++) {
        const float *ci = w->q + (size_t)PAIR_I[pi] * N;
        const float *nj = w->nb + (size_t)PAIR_J[pi] * K * N;
        double acc = 0.0;
        for (int k = 0; k < K; k++) {
            const float *nk = nj + (size_t)k * N;
            float part[8] = {0, 0, 0, 0, 0, 0, 0, 0};   /* eight explicit partial sums: vectorizable */
            const int n8 = N - N % 8;
            for (int i = 0; i < n8; i += 8)
                for (int u = 0; u < 8; u++) part[u] += fabsf(nk[i + u] - ci[i + u]);
            for (int i = n8; i < N; i++) part[0] += fabsf(nk[i] - ci[i]);
            for (int u = 0; u < 8; u++) acc += part[u];
        }
        const float mu = (float)(acc / ((double)K * N));
        uint32_t *sc = w->sc, *mc = w->mc;
        memset(sc, 0, (size_t)N * sizeof(uint32_t));
        memset(mc, 0, (size_t)N * sizeof(uint32_t));
        for (int k = 0; k < K; k++) {
            const float *nk = nj + (size_t)k * N;
            const float t = b->thr[k];
            for (int i = 0; i < N; i++) {
                const float d = nk[i] - ci[i];
                sc[i] |= (uint32_t)(d > t) << k;
                mc[i] |= (uint32_t)(fabsf(d) > mu) << k;
            }
        }
        int32_t *hs = cnt + (size_t)(pi * 2) * NBIN, *hm = hs + NBIN;
        memset(hs, 0, 2 * NBIN * sizeof(int32_t));
        for (int i = 0; i < N; i++) { hs[sc[i]]++; hm[mc[i]]++; }
    }
}

/* Integer code counts of the three branches (3 x 9 x 2 x 256). */
void flex_counts(void *ws, const float *img, const branch_t *br, int32_t *cnt) {
    work_t *w = ws;
    for (int b = 0; b < NBRANCH; b++) branch_counts(w, img, br + b, cnt + (size_t)b * NPAIR * 2 * NBIN);
}

/* The layer output (13,824 values: histograms, l1 per branch, l2 once) and, if zpp is not NULL, the postprocessed
   descriptor (3,186 values: uniform-u2 projection, power normalization with alpha = 0.7, l2). */
void flex_describe(void *ws, const float *img, const branch_t *br, float *z, float *zpp) {
    work_t *w = ws;
    const float N = (float)(w->H * w->W);
    flex_counts(w, img, br, w->cnt);
    double sq = 0.0;
    for (int b = 0; b < NBRANCH; b++) {
        const int32_t *c = w->cnt + (size_t)b * NPAIR * 2 * NBIN;
        float *zb = z + (size_t)b * NPAIR * 2 * NBIN;
        float sum = 0.0f;
        for (int i = 0; i < NPAIR * 2 * NBIN; i++) { zb[i] = (float)c[i] / (N + 1e-7f); sum += zb[i]; }
        const float den = sum + 1e-7f;
        for (int i = 0; i < NPAIR * 2 * NBIN; i++) { zb[i] /= den; sq += (double)zb[i] * zb[i]; }
    }
    float nrm = (float)sqrt(sq);
    if (nrm < 1e-12f) nrm = 1e-12f;
    for (int i = 0; i < DIM; i++) z[i] /= nrm;
    if (!zpp) return;
    memset(zpp, 0, DIM_U2 * sizeof(float));
    for (int blk = 0; blk < NBRANCH * NPAIR * 2; blk++)
        for (int c = 0; c < NBIN; c++) zpp[blk * NU2 + w->u2[c]] += z[blk * NBIN + c];
    double s2 = 0.0;
    for (int i = 0; i < DIM_U2; i++) { zpp[i] = powf(zpp[i], 0.7f); s2 += (double)zpp[i] * zpp[i]; }
    float n2 = (float)sqrt(s2);
    if (n2 < 1e-8f) n2 = 1e-8f;
    for (int i = 0; i < DIM_U2; i++) zpp[i] /= n2;
}

/* Wall-clock time of flex_describe on each of n images (CHW float images, one after another), in nanoseconds. */
void flex_time(void *ws, const float *imgs, int n, const branch_t *br, int postprocess, double *ns) {
    work_t *w = ws;
    const size_t stride = (size_t)3 * w->H * w->W;
    float *z = aligned_alloc(64, DIM * sizeof(float)), *zpp = aligned_alloc(64, DIM_U2 * sizeof(float));
    flex_describe(w, imgs, br, z, postprocess ? zpp : NULL);              /* warm-up */
    for (int i = 0; i < n; i++) {
        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC_RAW, &t0);
        flex_describe(w, imgs + i * stride, br, z, postprocess ? zpp : NULL);
        clock_gettime(CLOCK_MONOTONIC_RAW, &t1);
        ns[i] = (t1.tv_sec - t0.tv_sec) * 1e9 + (t1.tv_nsec - t0.tv_nsec);
    }
    free(z); free(zpp);
}
