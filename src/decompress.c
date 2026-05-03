#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model.h"
#include "bmp.h"

/*
 * decompress.exe  codes.bin  output.bmp
 *
 * Reads codes.bin (magic AEQ), decodes each patch,
 * denormalizes using stored per-patch min/max,
 * stitches back to full image.
 */

int main(int argc, char* argv[]) {

    const char* input_path  = "codes.bin";
    const char* output_path = "output.bmp";

    if (argc > 1) input_path  = argv[1];
    if (argc > 2) output_path = argv[2];

    printf("=== Autoencoder Decompress ===\n");
    printf("codes:  %s\noutput: %s\n\n", input_path, output_path);

    model_load("weights/weights.bin");
    printf("Weights loaded.\n");

    FILE* f = fopen(input_path, "rb");
    if (!f) { printf("Error: cannot open '%s'\n", input_path); return 1; }

    char magic[4];
    fread(magic, 1, 4, f);
    if (magic[0]!='A' || magic[1]!='E' || magic[2]!='Q') {
        printf("Error: not a valid codes file (bad magic: %c%c%c)\n",
               magic[0], magic[1], magic[2]);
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
        printf("Error: LATENT mismatch (file=%d, binary=%d)\n"
               "Retrain the network and recompress the image.\n", lat, LATENT);
        fclose(f); return 1;
    }

    printf("Size: %dx%d  patches: %dx%d  lambda: %.2f\n\n", w, h, nx, ny, lambda);

    unsigned char* out = (unsigned char*)calloc(w * h, 1);
    if (!out) { printf("Out of memory\n"); fclose(f); return 1; }

    int   zq[LATENT];
    float decoded[MODEL_INPUT];
    float pmin, pmax;

    for (int py = 0; py < ny; py++) {
        for (int px = 0; px < nx; px++) {

            /* read per-patch min/max and codes */
            fread(&pmin, sizeof(float), 1,      f);
            fread(&pmax, sizeof(float), 1,      f);
            fread(zq,    sizeof(int),   LATENT, f);

            /* decode */
            decompress(zq, decoded, lambda);

            /* denormalize: map [0,1] back to [pmin, pmax] */
            float range = pmax - pmin;
            if (range < 1e-6f) range = 1e-6f;

            for (int r = 0; r < 32; r++) {
                for (int c = 0; c < 32; c++) {
                    int ix = px*32+c;
                    int iy = py*32+r;
                    if (ix >= w || iy >= h) continue;

                    float v = decoded[r*32+c] * range + pmin;
                    if (v < 0.0f) v = 0.0f;
                    if (v > 1.0f) v = 1.0f;
                    out[iy*w+ix] = (unsigned char)(v * 255.0f + 0.5f);
                }
            }
        }
        printf("\rDecoding... %3d%%", (py+1)*100/ny);
        fflush(stdout);
    }
    printf("\n");

    fclose(f);

    if (save_bmp_gray(output_path, out, w, h))
        printf("\nSaved: %s  (%dx%d)\n", output_path, w, h);
    else
        printf("Error: cannot save '%s'\n", output_path);

    free(out);

#ifdef _WIN32
    printf("\nPress Enter to close...");
    fflush(stdout);
    getchar(); getchar();
#endif
    return 0;
}
