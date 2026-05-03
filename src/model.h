#ifndef MODEL_H
#define MODEL_H

/* ============================================================
   Autoencoder with Bottleneck Scaling (Fake-Quant / STE)
   Architecture: MODEL_INPUT -> HIDDEN1 -> HIDDEN2 -> LATENT
                         -> HIDDEN2 -> HIDDEN1 -> MODEL_INPUT
   ============================================================ */

#define MODEL_INPUT   1024   /* 32x32 grayscale */
#define HIDDEN1  512
#define HIDDEN2  128
#define LATENT   128   /* bottleneck */

/* init weights (Xavier) */
void model_init(void);

/* save / load weights to binary file */
void model_save(const char* path);
void model_load(const char* path);

/* forward passes */
void encode(const float* x, float* z);
void decode(const float* z, float* out);

/*
 * one gradient-descent step on sample x.
 * lambda  - quantisation scale (e.g. 8.0 -> roughly 3-bit range [-1,1])
 * lr      - learning rate (e.g. 1e-3)
 * returns MSE loss on this sample
 */
float train_step(const float* x, float lambda, float lr);

/* compress to integer codes / decompress back to float [0,1] */
void   compress  (const float* x, int* zq, float lambda);
void   decompress(const int* zq, float* out, float lambda);

#endif /* MODEL_H */
