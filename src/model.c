#include "model.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

/* ============================================================
   Weights
   ============================================================ */
static float e1_w[HIDDEN1][MODEL_INPUT], e1_b[HIDDEN1];
static float e2_w[HIDDEN2][HIDDEN1],     e2_b[HIDDEN2];
static float e3_w[LATENT][HIDDEN2],      e3_b[LATENT];
static float d1_w[HIDDEN2][LATENT],      d1_b[HIDDEN2];
static float d2_w[HIDDEN1][HIDDEN2],     d2_b[HIDDEN1];
static float d3_w[MODEL_INPUT][HIDDEN1], d3_b[MODEL_INPUT];

/* ============================================================
   Momentum buffers (SGD + momentum, mu=0.9)
   Same layout as weights, stores velocity v = mu*v - lr*grad
   ============================================================ */
static float me1_w[HIDDEN1][MODEL_INPUT], me1_b[HIDDEN1];
static float me2_w[HIDDEN2][HIDDEN1],     me2_b[HIDDEN2];
static float me3_w[LATENT][HIDDEN2],      me3_b[LATENT];
static float md1_w[HIDDEN2][LATENT],      md1_b[HIDDEN2];
static float md2_w[HIDDEN1][HIDDEN2],     md2_b[HIDDEN1];
static float md3_w[MODEL_INPUT][HIDDEN1], md3_b[MODEL_INPUT];

#define MU 0.9f   /* momentum coefficient */

/* Momentum SGD update — inlined for speed */
#define UPD(w, m, g) { (m) = MU*(m) - (lr)*(g); (w) += (m); }

/* ============================================================
   Xavier init
   ============================================================ */
static float randf(void) { return (float)rand() / (float)RAND_MAX; }
static void xavier(float* w, int fi, int fo, int n) {
    float lim = sqrtf(6.0f / (float)(fi + fo));
    for (int i = 0; i < n; i++) w[i] = (randf()*2.0f-1.0f)*lim;
}

void model_init(void) {
    xavier(&e1_w[0][0], MODEL_INPUT, HIDDEN1, HIDDEN1*MODEL_INPUT);
    xavier(&e2_w[0][0], HIDDEN1,     HIDDEN2, HIDDEN2*HIDDEN1);
    xavier(&e3_w[0][0], HIDDEN2,     LATENT,  LATENT*HIDDEN2);
    xavier(&d1_w[0][0], LATENT,      HIDDEN2, HIDDEN2*LATENT);
    xavier(&d2_w[0][0], HIDDEN2,     HIDDEN1, HIDDEN1*HIDDEN2);
    xavier(&d3_w[0][0], HIDDEN1,  MODEL_INPUT,MODEL_INPUT*HIDDEN1);
    memset(e1_b,0,sizeof e1_b); memset(e2_b,0,sizeof e2_b);
    memset(e3_b,0,sizeof e3_b); memset(d1_b,0,sizeof d1_b);
    memset(d2_b,0,sizeof d2_b); memset(d3_b,0,sizeof d3_b);
    /* zero momentum */
    memset(me1_w,0,sizeof me1_w); memset(me1_b,0,sizeof me1_b);
    memset(me2_w,0,sizeof me2_w); memset(me2_b,0,sizeof me2_b);
    memset(me3_w,0,sizeof me3_w); memset(me3_b,0,sizeof me3_b);
    memset(md1_w,0,sizeof md1_w); memset(md1_b,0,sizeof md1_b);
    memset(md2_w,0,sizeof md2_w); memset(md2_b,0,sizeof md2_b);
    memset(md3_w,0,sizeof md3_w); memset(md3_b,0,sizeof md3_b);
}

/* ============================================================
   Save / load  (weights only)
   ============================================================ */
void model_save(const char* path) {
    FILE* f = fopen(path, "wb");
    if (!f) { printf("[model] cannot save: %s\n", path); return; }
#define S(a) fwrite(a,sizeof(a),1,f)
    S(e1_w);S(e1_b);S(e2_w);S(e2_b);S(e3_w);S(e3_b);
    S(d1_w);S(d1_b);S(d2_w);S(d2_b);S(d3_w);S(d3_b);
#undef S
    fclose(f);
}

void model_load(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { printf("[model] cannot load: %s\n", path); return; }
#define L(a) fread(a,sizeof(a),1,f)
    L(e1_w);L(e1_b);L(e2_w);L(e2_b);L(e3_w);L(e3_b);
    L(d1_w);L(d1_b);L(d2_w);L(d2_b);L(d3_w);L(d3_b);
#undef L
    fclose(f);
}

/* ============================================================
   Activations
   ============================================================ */
static inline float relu(float x)    { return x > 0.0f ? x : 0.0f; }
static inline float drelu(float p)   { return p > 0.0f ? 1.0f : 0.0f; }
static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float clip(float x, float c){ return x>c?c:(x<-c?-c:x); }

static void fwd(const float* in, float* out,
                const float* w, const float* b, int ni, int no) {
    for (int i = 0; i < no; i++) {
        float s = b[i];
        const float* row = w + (size_t)i * ni;
        for (int j = 0; j < ni; j++) s += row[j] * in[j];
        out[i] = s;
    }
}

/* ============================================================
   encode / decode
   ============================================================ */
void encode(const float* x, float* z) {
    float h1[HIDDEN1], h2[HIDDEN2], pre[LATENT];
    fwd(x, h1,  &e1_w[0][0], e1_b, MODEL_INPUT, HIDDEN1);
    for (int i = 0; i < HIDDEN1; i++) h1[i] = relu(h1[i]);
    fwd(h1, h2, &e2_w[0][0], e2_b, HIDDEN1, HIDDEN2);
    for (int i = 0; i < HIDDEN2; i++) h2[i] = relu(h2[i]);
    fwd(h2, pre,&e3_w[0][0], e3_b, HIDDEN2, LATENT);
    for (int i = 0; i < LATENT;  i++) z[i] = tanhf(pre[i]);
}

void decode(const float* z, float* out) {
    float h1[HIDDEN2], h2[HIDDEN1], pre[MODEL_INPUT];
    fwd(z,  h1, &d1_w[0][0], d1_b, LATENT,  HIDDEN2);
    for (int i = 0; i < HIDDEN2; i++) h1[i] = relu(h1[i]);
    fwd(h1, h2, &d2_w[0][0], d2_b, HIDDEN2, HIDDEN1);
    for (int i = 0; i < HIDDEN1; i++) h2[i] = relu(h2[i]);
    fwd(h2, pre,&d3_w[0][0], d3_b, HIDDEN1, MODEL_INPUT);
    for (int i = 0; i < MODEL_INPUT; i++) out[i] = sigmoid(pre[i]);
}

/* ============================================================
   train_step - forward + backprop + SGD with momentum

   Momentum makes convergence ~3-5x faster than plain SGD
   with negligible overhead (just one extra multiply per weight).
   No sqrtf, no per-weight arrays of floats beyond momentum.
   ============================================================ */
float train_step(const float* x, float lambda, float lr) {

    /* ---- FORWARD ---- */
    float eh1p[HIDDEN1], eh1[HIDDEN1];
    float eh2p[HIDDEN2], eh2[HIDDEN2];
    float ezp [LATENT],  ez [LATENT];

    fwd(x,   eh1p, &e1_w[0][0], e1_b, MODEL_INPUT, HIDDEN1);
    for (int i = 0; i < HIDDEN1; i++) eh1[i] = relu(eh1p[i]);
    fwd(eh1, eh2p, &e2_w[0][0], e2_b, HIDDEN1, HIDDEN2);
    for (int i = 0; i < HIDDEN2; i++) eh2[i] = relu(eh2p[i]);
    fwd(eh2, ezp,  &e3_w[0][0], e3_b, HIDDEN2, LATENT);
    for (int i = 0; i < LATENT;  i++) ez[i]  = tanhf(ezp[i]);

    /* fake-quant STE */
    float zq[LATENT];
    for (int i = 0; i < LATENT; i++) {
        int c = (int)floorf(ez[i] * lambda + 0.5f);
        zq[i] = (float)c / lambda;
    }

    float dh1p[HIDDEN2], dh1[HIDDEN2];
    float dh2p[HIDDEN1], dh2[HIDDEN1];
    float dop[MODEL_INPUT], dout[MODEL_INPUT];

    fwd(zq,  dh1p, &d1_w[0][0], d1_b, LATENT,  HIDDEN2);
    for (int i = 0; i < HIDDEN2; i++) dh1[i] = relu(dh1p[i]);
    fwd(dh1, dh2p, &d2_w[0][0], d2_b, HIDDEN2, HIDDEN1);
    for (int i = 0; i < HIDDEN1; i++) dh2[i] = relu(dh2p[i]);
    fwd(dh2, dop,  &d3_w[0][0], d3_b, HIDDEN1, MODEL_INPUT);
    for (int i = 0; i < MODEL_INPUT; i++) dout[i] = sigmoid(dop[i]);

    /* MSE loss */
    float loss = 0.0f;
    for (int i = 0; i < MODEL_INPUT; i++) {
        float d = dout[i] - x[i]; loss += d * d;
    }
    loss /= (float)MODEL_INPUT;

    /* ---- BACKWARD ---- */

    /* BCE+sigmoid: dL/d(pre_out) = (out - x) / N  -- no vanishing gradient */
    float g_op[MODEL_INPUT];
    for (int i = 0; i < MODEL_INPUT; i++)
        g_op[i] = (dout[i] - x[i]) / (float)MODEL_INPUT;

    /* d3: MODEL_INPUT -> HIDDEN1 */
    float g_dh2[HIDDEN1]; memset(g_dh2, 0, sizeof g_dh2);
    for (int i = 0; i < MODEL_INPUT; i++) {
        float gi = g_op[i];
        float* rw = &d3_w[i][0];
        float* rm = &md3_w[i][0];
        for (int j = 0; j < HIDDEN1; j++) {
            g_dh2[j] += gi * rw[j];
            UPD(rw[j], rm[j], gi * dh2[j]);
        }
        UPD(d3_b[i], md3_b[i], gi);
    }
    float g_dh2p[HIDDEN1];
    for (int i = 0; i < HIDDEN1; i++)
        g_dh2p[i] = clip(g_dh2[i], 0.1f) * drelu(dh2p[i]);

    /* d2: HIDDEN1 -> HIDDEN2 */
    float g_dh1[HIDDEN2]; memset(g_dh1, 0, sizeof g_dh1);
    for (int i = 0; i < HIDDEN1; i++) {
        float gi = g_dh2p[i];
        float* rw = &d2_w[i][0];
        float* rm = &md2_w[i][0];
        for (int j = 0; j < HIDDEN2; j++) {
            g_dh1[j] += gi * rw[j];
            UPD(rw[j], rm[j], gi * dh1[j]);
        }
        UPD(d2_b[i], md2_b[i], gi);
    }
    float g_dh1p[HIDDEN2];
    for (int i = 0; i < HIDDEN2; i++)
        g_dh1p[i] = clip(g_dh1[i], 0.1f) * drelu(dh1p[i]);

    /* d1: HIDDEN2 -> LATENT */
    float g_zq[LATENT]; memset(g_zq, 0, sizeof g_zq);
    for (int i = 0; i < HIDDEN2; i++) {
        float gi = g_dh1p[i];
        float* rw = &d1_w[i][0];
        float* rm = &md1_w[i][0];
        for (int j = 0; j < LATENT; j++) {
            g_zq[j] += gi * rw[j];
            UPD(rw[j], rm[j], gi * zq[j]);
        }
        UPD(d1_b[i], md1_b[i], gi);
    }

    /* STE + tanh backprop */
    float g_ezp[LATENT];
    for (int i = 0; i < LATENT; i++) {
        float t = ez[i];
        g_ezp[i] = clip(g_zq[i], 0.1f) * (1.0f - t * t);
    }

    /* e3: LATENT -> HIDDEN2 */
    float g_eh2[HIDDEN2]; memset(g_eh2, 0, sizeof g_eh2);
    for (int i = 0; i < LATENT; i++) {
        float gi = g_ezp[i];
        float* rw = &e3_w[i][0];
        float* rm = &me3_w[i][0];
        for (int j = 0; j < HIDDEN2; j++) {
            g_eh2[j] += gi * rw[j];
            UPD(rw[j], rm[j], gi * eh2[j]);
        }
        UPD(e3_b[i], me3_b[i], gi);
    }
    float g_eh2p[HIDDEN2];
    for (int i = 0; i < HIDDEN2; i++)
        g_eh2p[i] = clip(g_eh2[i], 0.1f) * drelu(eh2p[i]);

    /* e2: HIDDEN2 -> HIDDEN1 */
    float g_eh1[HIDDEN1]; memset(g_eh1, 0, sizeof g_eh1);
    for (int i = 0; i < HIDDEN2; i++) {
        float gi = g_eh2p[i];
        float* rw = &e2_w[i][0];
        float* rm = &me2_w[i][0];
        for (int j = 0; j < HIDDEN1; j++) {
            g_eh1[j] += gi * rw[j];
            UPD(rw[j], rm[j], gi * eh1[j]);
        }
        UPD(e2_b[i], me2_b[i], gi);
    }
    float g_eh1p[HIDDEN1];
    for (int i = 0; i < HIDDEN1; i++)
        g_eh1p[i] = clip(g_eh1[i], 0.1f) * drelu(eh1p[i]);

    /* e1: HIDDEN1 -> MODEL_INPUT */
    for (int i = 0; i < HIDDEN1; i++) {
        float gi = g_eh1p[i];
        float* rw = &e1_w[i][0];
        float* rm = &me1_w[i][0];
        for (int j = 0; j < MODEL_INPUT; j++)
            UPD(rw[j], rm[j], gi * x[j]);
        UPD(e1_b[i], me1_b[i], gi);
    }

    return loss;
}

/* ============================================================
   compress / decompress
   ============================================================ */
void compress(const float* x, int* zq, float lambda) {
    float z[LATENT]; encode(x, z);
    for (int i = 0; i < LATENT; i++)
        zq[i] = (int)floorf(z[i] * lambda + 0.5f);
}

void decompress(const int* zq, float* out, float lambda) {
    float z[LATENT];
    for (int i = 0; i < LATENT; i++) z[i] = (float)zq[i] / lambda;
    decode(z, out);
}
