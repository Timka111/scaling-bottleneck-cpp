#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "model.h"
#include "bmp.h"

/*
 * compress.exe  input.bmp  codes.bin  [lambda]
 *
 * Splits image into non-overlapping 32x32 patches.
 * Each patch is encoded independently by the autoencoder.
 *
 * codes.bin format (binary):
 *   4 bytes   magic "AEP\0"
 *   4 bytes   original width  (int32)
 *   4 bytes   original height (int32)
 *   4 bytes   lambda (float32)
 *   4 bytes   LATENT (int32)
 *   4 bytes   n_patches_x (int32)
 *   4 bytes   n_patches_y (int32)
 *   --- then row-major patches ---
 *   LATENT*4 bytes per patch (int32 codes)
 */

int main(int argc, char* argv[]) {

    const char* input_path  = "test.bmp";
    const char* output_path = "codes.bin";
    float       lambda      = 8.0f;

    if (argc > 1) input_path  = argv[1];
    if (argc > 2) output_path = argv[2];
    if (argc > 3) lambda = (float)atof(argv[3]);

    printf("=== Autoencoder Compress (patch 32x32) ===\n");
    printf("input:  %s\noutput: %s\nlambda: %.2f\n\n",
           input_path, output_path, lambda);

    model_load("weights/weights.bin");
    printf("Weights loaded.\n");

    int w, h;
    unsigned char* img = load_bmp_gray(input_path, &w, &h);
    if (!img) { printf("Error: cannot load '%s'\n", input_path); return 1; }
    printf("Image loaded: %dx%d px\n", w, h);

    /* ceil-divide into 32x32 patches */
    int nx = (w + 31) / 32;
    int ny = (h + 31) / 32;
    int n_patches = nx * ny;
    printf("Patches: %d x %d = %d total\n\n", nx, ny, n_patches);

    FILE* f = fopen(output_path, "wb");
    if (!f) {
        printf("Error: cannot write '%s'\n", output_path);
        free(img); return 1;
    }

    /* --- write header --- */
    const char magic[4] = {'A','E','P','\0'};
    int lat = LATENT;
    fwrite(magic,   1,             4, f);
    fwrite(&w,      sizeof(int),   1, f);
    fwrite(&h,      sizeof(int),   1, f);
    fwrite(&lambda, sizeof(float), 1, f);
    fwrite(&lat,    sizeof(int),   1, f);
    fwrite(&nx,     sizeof(int),   1, f);
    fwrite(&ny,     sizeof(int),   1, f);

    /* --- encode patches --- */
    float patch[MODEL_INPUT];
    int   zq[LATENT];

    for (int py = 0; py < ny; py++) {
        for (int px = 0; px < nx; px++) {

            /* copy 32x32 pixels, clamping at image borders */
            for (int row = 0; row < 32; row++) {
                for (int col = 0; col < 32; col++) {
                    int ix = px * 32 + col; if (ix >= w) ix = w - 1;
                    int iy = py * 32 + row; if (iy >= h) iy = h - 1;
                    patch[row * 32 + col] = img[iy * w + ix] / 255.0f;
                }
            }

            compress(patch, zq, lambda);
            fwrite(zq, sizeof(int), LATENT, f);
        }
        printf("\rEncoding... %3d%%", (py + 1) * 100 / ny);
        fflush(stdout);
    }
    printf("\n");

    fclose(f);
    free(img);

    /* --- stats --- */
    long orig_bytes = (long)w * h;
    long code_bytes = 28L + (long)n_patches * LATENT * (int)sizeof(int);
    int  levels     = (int)(2.0f * lambda) + 1;
    int  bpc        = 1; while ((1 << bpc) < levels) bpc++;  /* bits per code */
    long packed_bits= (long)n_patches * LATENT * bpc;

    printf("\n--- Compression stats ---\n");
    printf("Original:       %dx%d = %ld bytes (%.1f KB)\n",
           w, h, orig_bytes, orig_bytes / 1024.0f);
    printf("codes.bin:      %ld bytes (%.1f KB)\n",
           code_bytes, code_bytes / 1024.0f);
    printf("Packed (ideal): %.1f KB  [%d patches x %d codes x %d bits]\n",
           packed_bits / 8.0f / 1024.0f, n_patches, LATENT, bpc);
    printf("Ratio:          %.1fx\n", (float)orig_bytes / (float)code_bytes);
    printf("\nSaved: %s\n", output_path);
    return 0;
}
