#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

#include "model.h"
#include "bmp.h"

/* ============================================================
   Cross-platform directory listing
   ============================================================ */

#ifdef _WIN32
  #include <windows.h>
  typedef struct { HANDLE h; WIN32_FIND_DATAA d; int first; char base[256]; } DirIter;
  static int dir_open(DirIter* it, const char* pattern) {
      strncpy(it->base, pattern, 255);
      it->h = FindFirstFileA(pattern, &it->d);
      it->first = 1;
      return it->h != INVALID_HANDLE_VALUE;
  }
  static int dir_next(DirIter* it, char* path_out, int path_max) {
      if (it->first) { it->first = 0; }
      else if (!FindNextFileA(it->h, &it->d)) return 0;
      char base[256]; strncpy(base, it->base, 255);
      char* star = strrchr(base, '*'); if (star) *star = '\0';
      snprintf(path_out, path_max, "%s%s", base, it->d.cFileName);
      return 1;
  }
  static void dir_close(DirIter* it) { FindClose(it->h); }
#else
  #include <dirent.h>
  typedef struct { DIR* d; char base[256]; } DirIter;
  static int dir_open(DirIter* it, const char* dir_path) {
      strncpy(it->base, dir_path, 255);
      it->d = opendir(dir_path);
      return it->d != NULL;
  }
  static int dir_next(DirIter* it, char* path_out, int path_max) {
      struct dirent* e;
      while ((e = readdir(it->d)) != NULL) {
          size_t n = strlen(e->d_name);
          if (n < 4) continue;
          const char* ext = e->d_name + n - 4;
          if (strcmp(ext, ".bmp") != 0 && strcmp(ext, ".BMP") != 0) continue;
          snprintf(path_out, path_max, "%s/%s", it->base, e->d_name);
          return 1;
      }
      return 0;
  }
  static void dir_close(DirIter* it) { closedir(it->d); }
#endif

/* ============================================================
   Load all BMP files from dir, extract 32x32 patches
   Returns total number of patches. *out_data is malloc'd.
   ============================================================ */

static int load_patches(const char* dir, float** out_data) {
    /* first pass: count patches */
    int total = 0;
    char path[512];
    DirIter it;

#ifdef _WIN32
    char pat[512]; snprintf(pat, sizeof pat, "%s/*.bmp", dir);
    if (!dir_open(&it, pat)) { printf("[train] cannot open dir: %s\n", dir); return 0; }
#else
    if (!dir_open(&it, dir)) { printf("[train] cannot open dir: %s\n", dir); return 0; }
#endif
    while (dir_next(&it, path, sizeof path)) {
        int w, h;
        unsigned char* img = load_bmp_gray(path, &w, &h);
        if (!img) continue;
        total += ((w + 31) / 32) * ((h + 31) / 32);
        free(img);
    }
    dir_close(&it);

    if (total == 0) { printf("[train] no patches found in %s\n", dir); return 0; }
    printf("[train] total patches: %d\n", total);

    float* data = (float*)malloc((size_t)total * MODEL_INPUT * sizeof(float));
    if (!data) { printf("[train] out of memory\n"); return 0; }

    /* second pass: fill patches */
    int idx = 0;
#ifdef _WIN32
    if (!dir_open(&it, pat)) { free(data); return 0; }
#else
    if (!dir_open(&it, dir)) { free(data); return 0; }
#endif
    while (dir_next(&it, path, sizeof path)) {
        int w, h;
        unsigned char* img = load_bmp_gray(path, &w, &h);
        if (!img) continue;
        int nx = (w + 31) / 32;
        int ny = (h + 31) / 32;
        for (int py = 0; py < ny; py++) {
            for (int px = 0; px < nx; px++) {
                float* p = data + (size_t)idx * MODEL_INPUT;
                for (int r = 0; r < 32; r++) {
                    for (int c = 0; c < 32; c++) {
                        int ix = px * 32 + c; if (ix >= w) ix = w - 1;
                        int iy = py * 32 + r; if (iy >= h) iy = h - 1;
                        p[r * 32 + c] = img[iy * w + ix] / 255.0f;
                    }
                }
                /* local min/max normalization per patch */
                float pmin = p[0], pmax = p[0];
                for (int i = 1; i < MODEL_INPUT; i++) {
                    if (p[i] < pmin) pmin = p[i];
                    if (p[i] > pmax) pmax = p[i];
                }
                float rng = pmax - pmin;
                if (rng < 1e-6f) rng = 1e-6f;
                for (int i = 0; i < MODEL_INPUT; i++)
                    p[i] = (p[i] - pmin) / rng;
                idx++;
            }
        }
        free(img);
    }
    dir_close(&it);

    *out_data = data;
    return idx;
}

static void shuffle(int* idx, int n) {
    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        int tmp = idx[i]; idx[i] = idx[j]; idx[j] = tmp;
    }
}

int main(void) {
    srand((unsigned)time(NULL));

    float lambda = 8.0f;
    float lr     = 1e-2f;   /* initial learning rate */
    int   epochs = 500;

    printf("=== Autoencoder Bottleneck Scaling Training (patch 32x32) ===\n");
    printf("Architecture: %d -> %d -> %d -> %d (latent) -> %d -> %d -> %d\n",
           MODEL_INPUT, HIDDEN1, HIDDEN2, LATENT, HIDDEN2, HIDDEN1, MODEL_INPUT);
    printf("Optimizer: SGD + Momentum (lr=%.4f, mu=0.9)\n", lr);
    printf("Epochs: %d\n\n", epochs);

    printf("lambda (quantisation scale, default %.1f, press Enter to keep): ", lambda);
    fflush(stdout);
    { float v; if (scanf("%f", &v) == 1 && v > 0.0f) lambda = v; }

    float* dataset = NULL;
    int n = load_patches("data/train", &dataset);
    if (n == 0) return 1;

    int* idx = (int*)malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) idx[i] = i;

    model_init();


    for (int ep = 0; ep < epochs; ep++) {
        float t   = (float)ep / (float)(epochs - 1);
        float lrt = lr * 0.05f + 0.5f * (lr - lr * 0.05f) * (1.0f + cosf(3.14159265f * t));

        shuffle(idx, n);

        double total_loss = 0.0;
        for (int s = 0; s < n; s++)
            total_loss += (double)train_step(dataset + (size_t)idx[s] * MODEL_INPUT, lambda, lrt);

        if ((ep + 1) % 10 == 0 || ep == 0)
            printf("epoch %4d/%d | loss=%.6f | lr=%.6f\n",
                   ep + 1, epochs, (float)(total_loss / n), lrt);
    }

    model_save("weights/weights.bin");
    printf("\nDone. Weights saved to weights/weights.bin\n");

    free(idx);
    free(dataset);

#ifdef _WIN32
    printf("\nPress Enter to close...");
    fflush(stdout);
    getchar();
#endif
    return 0;
}
