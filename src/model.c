#include "model.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

/* ============================================================
   Weight arrays
   e1/e2/e3 = encoder layers, d1/d2/d3 = decoder layers
   ============================================================ */

static float e1_w[HIDDEN1][MODEL_INPUT],  e1_b[HIDDEN1];
static float e2_w[HIDDEN2][HIDDEN1],e2_b[HIDDEN2];
static float e3_w[LATENT][HIDDEN2], e3_b[LATENT];

static float d1_w[HIDDEN2][LATENT], d1_b[HIDDEN2];
static float d2_w[HIDDEN1][HIDDEN2],d2_b[HIDDEN1];
static float d3_w[MODEL_INPUT][HIDDEN1],  d3_b[MODEL_INPUT];

/* ============================================================
   Xavier uniform initialisation
   ============================================================ */

static float randf(void) { return (float)rand() / (float)RAND_MAX; }

static void xavier_fill(float* w, int fan_in, int fan_out, int n) {
    float limit = sqrtf(6.0f / (float)(fan_in + fan_out));
    for (int i = 0; i < n; i++)
        w[i] = (randf() * 2.0f - 1.0f) * limit;
}

void model_init(void) {
    xavier_fill(&e1_w[0][0], MODEL_INPUT,   HIDDEN1, HIDDEN1 * MODEL_INPUT);
    xavier_fill(&e2_w[0][0], HIDDEN1, HIDDEN2, HIDDEN2 * HIDDEN1);
    xavier_fill(&e3_w[0][0], HIDDEN2, LATENT,  LATENT  * HIDDEN2);
    xavier_fill(&d1_w[0][0], LATENT,  HIDDEN2, HIDDEN2 * LATENT);
    xavier_fill(&d2_w[0][0], HIDDEN2, HIDDEN1, HIDDEN1 * HIDDEN2);
    xavier_fill(&d3_w[0][0], HIDDEN1, MODEL_INPUT,   MODEL_INPUT   * HIDDEN1);

    memset(e1_b, 0, sizeof e1_b); memset(e2_b, 0, sizeof e2_b);
    memset(e3_b, 0, sizeof e3_b); memset(d1_b, 0, sizeof d1_b);
    memset(d2_b, 0, sizeof d2_b); memset(d3_b, 0, sizeof d3_b);
}

/* ============================================================
   Save / load
   ============================================================ */

void model_save(const char* path) {
    FILE* f = fopen(path, "wb");
    if (!f) { printf("[model] cannot save: %s\n", path); return; }
#define SAVE(arr) fwrite(arr, sizeof(arr), 1, f)
    SAVE(e1_w); SAVE(e1_b); SAVE(e2_w); SAVE(e2_b); SAVE(e3_w); SAVE(e3_b);
    SAVE(d1_w); SAVE(d1_b); SAVE(d2_w); SAVE(d2_b); SAVE(d3_w); SAVE(d3_b);
#undef SAVE
    fclose(f);
}

void model_load(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { printf("[model] cannot load: %s\n", path); return; }
#define LOAD(arr) fread(arr, sizeof(arr), 1, f)
    LOAD(e1_w); LOAD(e1_b); LOAD(e2_w); LOAD(e2_b); LOAD(e3_w); LOAD(e3_b);
    LOAD(d1_w); LOAD(d1_b); LOAD(d2_w); LOAD(d2_b); LOAD(d3_w); LOAD(d3_b);
#undef LOAD
    fclose(f);
}

/* ============================================================
   Activation helpers
   ============================================================ */

static inline float relu(float x)    { return x > 0.0f ? x : 0.0f; }
static inline float drelu(float pre) { return pre > 0.0f ? 1.0f : 0.0f; }
static inline float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float dsig(float s)    { return s * (1.0f - s); }
static inline float clipf(float x, float c) { return x>c?c:(x<-c?-c:x); }

/* ============================================================
   Linear layer forward: out[n_out] = W[n_out][n_in]*in + b
   ============================================================ */

static void linear_fwd(const float* in, float* out,
                        const float* w, const float* b,
                        int n_in, int n_out)
{
    for (int i = 0; i < n_out; i++) {
        float s = b[i];
        const float* row = w + (size_t)i * n_in;
        for (int j = 0; j < n_in; j++) s += row[j] * in[j];
        out[i] = s;
    }
}

/* ============================================================
   encode: x[MODEL_INPUT] -> z[LATENT]
   MODEL_INPUT -[ReLU]-> HIDDEN1 -[ReLU]-> HIDDEN2 -[tanh]-> LATENT
   ============================================================ */

void encode(const float* x, float* z) {
    float h1[HIDDEN1], h2[HIDDEN2], pre[LATENT];

    linear_fwd(x,  h1,  &e1_w[0][0], e1_b, MODEL_INPUT,   HIDDEN1);
    for (int i = 0; i < HIDDEN1; i++) h1[i] = relu(h1[i]);

    linear_fwd(h1, h2,  &e2_w[0][0], e2_b, HIDDEN1, HIDDEN2);
    for (int i = 0; i < HIDDEN2; i++) h2[i] = relu(h2[i]);

    linear_fwd(h2, pre, &e3_w[0][0], e3_b, HIDDEN2, LATENT);
    for (int i = 0; i < LATENT;  i++) z[i]  = tanhf(pre[i]);
}

/* ============================================================
   decode: z[LATENT] -> out[MODEL_INPUT]
   LATENT -[ReLU]-> HIDDEN2 -[ReLU]-> HIDDEN1 -[sigmoid]-> MODEL_INPUT
   ============================================================ */

void decode(const float* z, float* out) {
    float h1[HIDDEN2], h2[HIDDEN1], pre[MODEL_INPUT];

    linear_fwd(z,  h1,  &d1_w[0][0], d1_b, LATENT,  HIDDEN2);
    for (int i = 0; i < HIDDEN2; i++) h1[i] = relu(h1[i]);

    linear_fwd(h1, h2,  &d2_w[0][0], d2_b, HIDDEN2, HIDDEN1);
    for (int i = 0; i < HIDDEN1; i++) h2[i] = relu(h2[i]);

    linear_fwd(h2, pre, &d3_w[0][0], d3_b, HIDDEN1, MODEL_INPUT);
    for (int i = 0; i < MODEL_INPUT;   i++) out[i] = sigmoid(pre[i]);
}

/* ============================================================
   train_step — forward + full backprop + SGD update

   KEY DESIGN DECISIONS:
   1. All intermediate pre-activations (pre) and activations saved
   2. Fake-quant STE: gradient passes straight through quantiser
   3. Per-neuron gradient clipping (NOT per weight-update product):
         gi = clip(accumulated_gradient[i], 0.1)
         W[i][j] -= lr * gi * activation[j]
      This keeps gradient norm stable regardless of fan-in size
   4. tanh backprop at bottleneck: dL/d(pre) = g * (1 - tanh^2)
   5. Combined MSE+sigmoid output gradient: 2*(out-x)/N * sig*(1-sig)

   Returns MSE loss for this sample.
   ============================================================ */

float train_step(const float* x, float lambda, float lr) {

    /* ---- ENCODER FORWARD ---- */
    float eh1p[HIDDEN1], eh1[HIDDEN1];
    float eh2p[HIDDEN2], eh2[HIDDEN2];
    float ezp [LATENT],  ez [LATENT];

    linear_fwd(x,   eh1p, &e1_w[0][0], e1_b, MODEL_INPUT,   HIDDEN1);
    for (int i = 0; i < HIDDEN1; i++) eh1[i] = relu(eh1p[i]);

    linear_fwd(eh1, eh2p, &e2_w[0][0], e2_b, HIDDEN1, HIDDEN2);
    for (int i = 0; i < HIDDEN2; i++) eh2[i] = relu(eh2p[i]);

    linear_fwd(eh2, ezp,  &e3_w[0][0], e3_b, HIDDEN2, LATENT);
    for (int i = 0; i < LATENT;  i++) ez[i]  = tanhf(ezp[i]);

    /* ---- FAKE-QUANT (STE) ---- */
    float zq[LATENT];
    for (int i = 0; i < LATENT; i++) {
        int code = (int)floorf(ez[i] * lambda + 0.5f);
        zq[i] = (float)code / lambda;
    }

    /* ---- DECODER FORWARD ---- */
    float dh1p[HIDDEN2], dh1[HIDDEN2];
    float dh2p[HIDDEN1], dh2[HIDDEN1];
    float dop [MODEL_INPUT],   dout[MODEL_INPUT];

    linear_fwd(zq,  dh1p, &d1_w[0][0], d1_b, LATENT,  HIDDEN2);
    for (int i = 0; i < HIDDEN2; i++) dh1[i] = relu(dh1p[i]);

    linear_fwd(dh1, dh2p, &d2_w[0][0], d2_b, HIDDEN2, HIDDEN1);
    for (int i = 0; i < HIDDEN1; i++) dh2[i] = relu(dh2p[i]);

    linear_fwd(dh2, dop,  &d3_w[0][0], d3_b, HIDDEN1, MODEL_INPUT);
    for (int i = 0; i < MODEL_INPUT;   i++) dout[i] = sigmoid(dop[i]);

    /* ---- MSE LOSS ---- */
    float loss = 0.0f;
    for (int i = 0; i < MODEL_INPUT; i++) {
        float d = dout[i] - x[i];
        loss += d * d;
    }
    loss /= (float)MODEL_INPUT;

    /* ============================================================
       BACKWARD PASS
       ============================================================ */

    /* dL/d(pre_out) = 2*(out-x)/N * sigmoid*(1-sigmoid) */
    float g_op[MODEL_INPUT];
    for (int i = 0; i < MODEL_INPUT; i++)
        g_op[i] = (dout[i] - x[i]) / (float)MODEL_INPUT;  /* BCE+sigmoid: no dsig needed */

    /* decoder layer 3 (d3: HIDDEN1 -> MODEL_INPUT) */
    float g_dh2[HIDDEN1];
    memset(g_dh2, 0, sizeof g_dh2);
    for (int i = 0; i < MODEL_INPUT; i++) {
        float gi = g_op[i];
        for (int j = 0; j < HIDDEN1; j++) {
            g_dh2[j]   += gi * d3_w[i][j];
            d3_w[i][j] -= lr * gi * dh2[j];
        }
        d3_b[i] -= lr * gi;
    }
    float g_dh2p[HIDDEN1];
    for (int i = 0; i < HIDDEN1; i++)
        g_dh2p[i] = clipf(g_dh2[i], 0.1f) * drelu(dh2p[i]);

    /* decoder layer 2 (d2: HIDDEN2 -> HIDDEN1) */
    float g_dh1[HIDDEN2];
    memset(g_dh1, 0, sizeof g_dh1);
    for (int i = 0; i < HIDDEN1; i++) {
        float gi = g_dh2p[i];
        for (int j = 0; j < HIDDEN2; j++) {
            g_dh1[j]   += gi * d2_w[i][j];
            d2_w[i][j] -= lr * gi * dh1[j];
        }
        d2_b[i] -= lr * gi;
    }
    float g_dh1p[HIDDEN2];
    for (int i = 0; i < HIDDEN2; i++)
        g_dh1p[i] = clipf(g_dh1[i], 0.1f) * drelu(dh1p[i]);

    /* decoder layer 1 (d1: LATENT -> HIDDEN2) */
    float g_zq[LATENT];
    memset(g_zq, 0, sizeof g_zq);
    for (int i = 0; i < HIDDEN2; i++) {
        float gi = g_dh1p[i];
        for (int j = 0; j < LATENT; j++) {
            g_zq[j]    += gi * d1_w[i][j];
            d1_w[i][j] -= lr * gi * zq[j];
        }
        d1_b[i] -= lr * gi;
    }

    /* STE + tanh backprop */
    float g_ezp[LATENT];
    for (int i = 0; i < LATENT; i++) {
        float t = ez[i];  /* = tanh(ezp[i]) */
        g_ezp[i] = clipf(g_zq[i], 0.1f) * (1.0f - t * t);
    }

    /* encoder layer 3 (e3: HIDDEN2 -> LATENT) */
    float g_eh2[HIDDEN2];
    memset(g_eh2, 0, sizeof g_eh2);
    for (int i = 0; i < LATENT; i++) {
        float gi = g_ezp[i];
        for (int j = 0; j < HIDDEN2; j++) {
            g_eh2[j]   += gi * e3_w[i][j];
            e3_w[i][j] -= lr * gi * eh2[j];
        }
        e3_b[i] -= lr * gi;
    }
    float g_eh2p[HIDDEN2];
    for (int i = 0; i < HIDDEN2; i++)
        g_eh2p[i] = clipf(g_eh2[i], 0.1f) * drelu(eh2p[i]);

    /* encoder layer 2 (e2: HIDDEN1 -> HIDDEN2) */
    float g_eh1[HIDDEN1];
    memset(g_eh1, 0, sizeof g_eh1);
    for (int i = 0; i < HIDDEN2; i++) {
        float gi = g_eh2p[i];
        for (int j = 0; j < HIDDEN1; j++) {
            g_eh1[j]   += gi * e2_w[i][j];
            e2_w[i][j] -= lr * gi * eh1[j];
        }
        e2_b[i] -= lr * gi;
    }
    float g_eh1p[HIDDEN1];
    for (int i = 0; i < HIDDEN1; i++)
        g_eh1p[i] = clipf(g_eh1[i], 0.1f) * drelu(eh1p[i]);

    /* encoder layer 1 (e1: MODEL_INPUT -> HIDDEN1) */
    for (int i = 0; i < HIDDEN1; i++) {
        float gi = g_eh1p[i];
        for (int j = 0; j < MODEL_INPUT; j++)
            e1_w[i][j] -= lr * gi * x[j];
        e1_b[i] -= lr * gi;
    }

    return loss;
}

/* ============================================================
   compress / decompress
   ============================================================ */

void compress(const float* x, int* zq, float lambda) {
    float z[LATENT];
    encode(x, z);
    for (int i = 0; i < LATENT; i++)
        zq[i] = (int)floorf(z[i] * lambda + 0.5f);
}

void decompress(const int* zq, float* out, float lambda) {
    float z[LATENT];
    for (int i = 0; i < LATENT; i++)
        z[i] = (float)zq[i] / lambda;
    decode(z, out);
}
