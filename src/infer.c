#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model.h"
#include "bmp.h"

int main(int argc, char* argv[]) {

    const char* input_path  = "test.bmp";
    const char* output_path = "output.bmp";
    float       lambda      = 8.0f;

    /* optional CLI args: infer [input.bmp] [output.bmp] [lambda] */
    if (argc > 1) input_path  = argv[1];
    if (argc > 2) output_path = argv[2];
    if (argc > 3) lambda = (float)atof(argv[3]);

    printf("=== Autoencoder Inference ===\n");
    printf("input:  %s\noutput: %s\nlambda: %.2f\n\n", input_path, output_path, lambda);

    /* ---- load weights ---- */
    model_load("weights/weights.bin");
    printf("Weights loaded.\n");

    /* ---- load image ---- */
    int w, h;
    unsigned char* img = load_bmp_gray(input_path, &w, &h);
    if (!img) { printf("Error: cannot load %s\n", input_path); return 1; }
    printf("Image loaded: %dx%d\n", w, h);

    /* ---- encode to 32x32 float ---- */
    float x[MODEL_INPUT];
    resize_to_32x32(img, w, h, x);

    /* ---- compress → integer codes ---- */
    int zq[LATENT];
    compress(x, zq, lambda);

    printf("Compressed codes (first 16):");
    for (int i = 0; i < 16; i++) printf(" %d", zq[i]);
    printf(" ...\n");

    /* theoretical bits: LATENT * ceil(log2(2*lambda+1)) */
    int levels  = (int)(2.0f * lambda) + 1;
    int bits_per = 1; while ((1 << bits_per) < levels) bits_per++;
    printf("Bottleneck: %d codes × %d bits = %d bits (%.1f bytes)\n",
           LATENT, bits_per, LATENT * bits_per, LATENT * bits_per / 8.0f);
    printf("Original:   %d × %d × 8 bits = %d bits (%.1f KB)\n",
           w, h, w * h * 8, w * h / 128.0f);

    /* ---- decompress ---- */
    float out[MODEL_INPUT];
    decompress(zq, out, lambda);

    /* ---- reconstruct full-size image ---- */
    unsigned char* result = (unsigned char*)malloc(w * h);
    if (!result) { printf("Out of memory\n"); free(img); return 1; }

    upsample_from_32x32(out, w, h, result);

    /* ---- save ---- */
    if (save_bmp_gray(output_path, result, w, h))
        printf("Saved: %s\n", output_path);
    else
        printf("Error saving %s\n", output_path);

    free(img);
    free(result);
    return 0;
}
