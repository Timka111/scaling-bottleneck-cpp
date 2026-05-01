#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model.h"
#include "bmp.h"

/*
 * decompress.exe  codes.bin  output.bmp
 *
 * Reads patch-based codes.bin, decodes each 32x32 patch,
 * stitches them back into a full image of original w x h.
 */

int main(int argc, char* argv[]) {

    const char* input_path  = "codes.bin";
    const char* output_path = "output.bmp";

    if (argc > 1) input_path  = argv[1];
    if (argc > 2) output_path = argv[2];

    printf("=== Autoencoder Decompress (patch 32x32) ===\n");
    printf("codes:  %s\noutput: %s\n\n", input_path, output_path);

    model_load("weights/weights.bin");
    printf("Weights loaded.\n");

    /* --- read header --- */
    FILE* f = fopen(input_path, "rb");
    if (!f) { printf("Error: cannot open '%s'\n", input_path); return 1; }

    char magic[4];
    fread(magic, 1, 4, f);
    if (magic[0]!='A' || magic[1]!='E' || magic[2]!='P') {
        printf("Error: not a valid patch codes file (bad magic)\n");
        fclose(f); return 1;
    }

    int   w, h, lat, nx, ny;
    float lambda;
    fread(&w,      sizeof(int),   1, f);
    fread(&h,      sizeof(int),   1, f);
    fread(&lambda, sizeof(float), 1, f);
    fread(&lat,    sizeof(int),   1, f);
    fread(&nx,     sizeof(int),   1, f);
    fread(&ny,     sizeof(int),   1, f);

    if (lat != LATENT) {
        printf("Error: LATENT mismatch (file=%d, binary=%d)\n", lat, LATENT);
        fclose(f); return 1;
    }

    printf("Original size: %dx%d  patches: %dx%d  lambda: %.2f\n\n",
           w, h, nx, ny, lambda);

    /* --- allocate output image --- */
    unsigned char* out = (unsigned char*)calloc(w * h, 1);
    if (!out) { printf("Out of memory\n"); fclose(f); return 1; }

    /* --- decode patches and stitch --- */
    int   zq[LATENT];
    float decoded[MODEL_INPUT];   /* 32x32 float */

    for (int py = 0; py < ny; py++) {
        for (int px = 0; px < nx; px++) {

            fread(zq, sizeof(int), LATENT, f);
            decompress(zq, decoded, lambda);

            /* write decoded pixels back to correct position */
            for (int row = 0; row < 32; row++) {
                for (int col = 0; col < 32; col++) {
                    int ix = px * 32 + col;
                    int iy = py * 32 + row;
                    /* skip padding pixels outside original image */
                    if (ix >= w || iy >= h) continue;
                    float v = decoded[row * 32 + col];
                    if (v < 0.0f) v = 0.0f;
                    if (v > 1.0f) v = 1.0f;
                    out[iy * w + ix] = (unsigned char)(v * 255.0f + 0.5f);
                }
            }
        }
        printf("\rDecoding... %3d%%", (py + 1) * 100 / ny);
        fflush(stdout);
    }
    printf("\n");

    fclose(f);

    /* --- save --- */
    if (save_bmp_gray(output_path, out, w, h))
        printf("\nSaved: %s  (%dx%d)\n", output_path, w, h);
    else
        printf("Error: cannot save '%s'\n", output_path);

    free(out);
    return 0;
}
