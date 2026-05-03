#include "bmp.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// -------------------------------------
// LOAD BMP -> GRAYSCALE
// -------------------------------------

unsigned char* load_bmp_gray(const char* path, int* w, int* h){

    FILE* f = fopen(path, "rb");
    if (!f) return NULL;

    unsigned char header[54];
    fread(header, 1, 54, f);

    *w = *(int*)&header[18];
    *h = *(int*)&header[22];

    int rowSize = ((*w * 3 + 3) & ~3);
    int dataSize = rowSize * (*h);

    unsigned char* data = (unsigned char*)malloc(dataSize);
    fread(data, 1, dataSize, f);
    fclose(f);

    unsigned char* gray = (unsigned char*)malloc((*w) * (*h));

    for (int y = 0; y < *h; y++) {
        for (int x = 0; x < *w; x++) {

            int i = y * rowSize + x * 3;

            int b = data[i + 0];
            int g = data[i + 1];
            int r = data[i + 2];

            int lum = (int)(0.299*r + 0.587*g + 0.114*b);
            gray[y * (*w) + x] = (unsigned char)lum;
        }
    }

    free(data);
    return gray;
}

// -------------------------------------
// SAVE GRAYSCALE -> BMP
// -------------------------------------

int save_bmp_gray(const char* path, unsigned char* data, int w, int h){

    FILE* f = fopen(path, "wb");
    if (!f) return 0;

    int rowSize = ((w * 3 + 3) & ~3);
    int imageSize = rowSize * h;

    unsigned char header[54] = {0};

    header[0] = 'B';
    header[1] = 'M';
    *(int*)&header[2] = 54 + imageSize;
    header[10] = 54;
    header[14] = 40;
    *(int*)&header[18] = w;
    *(int*)&header[22] = h;
    *(short*)&header[26] = 1;
    *(short*)&header[28] = 24;
    *(int*)&header[34] = imageSize;

    fwrite(header, 1, 54, f);

    unsigned char* row = (unsigned char*)malloc(rowSize);

    for (int y = h - 1; y >= 0; y--) {

        memset(row, 0, rowSize);

        for (int x = 0; x < w; x++) {
            unsigned char v = data[y * w + x];

            row[x*3 + 0] = v;
            row[x*3 + 1] = v;
            row[x*3 + 2] = v;
        }

        fwrite(row, 1, rowSize, f);
    }

    free(row);
    fclose(f);
    return 1;
}

// -------------------------------------
// RESIZE -> 32x32 (bilinear)
// -------------------------------------

void resize_to_32x32(unsigned char* src, int sw, int sh, float* dst){

    for (int y = 0; y < 32; y++) {
        for (int x = 0; x < 32; x++) {

            float gx = (x + 0.5f) * sw / 32.0f;
            float gy = (y + 0.5f) * sh / 32.0f;

            int x0 = (int)gx;
            int y0 = (int)gy;

            int x1 = (x0 + 1 < sw) ? x0 + 1 : x0;
            int y1 = (y0 + 1 < sh) ? y0 + 1 : y0;

            float dx = gx - x0;
            float dy = gy - y0;

            float v00 = src[y0 * sw + x0];
            float v10 = src[y0 * sw + x1];
            float v01 = src[y1 * sw + x0];
            float v11 = src[y1 * sw + x1];

            float v =
                v00 * (1-dx)*(1-dy) +
                v10 * dx*(1-dy) +
                v01 * (1-dx)*dy +
                v11 * dx*dy;

            dst[y * 32 + x] = v / 255.0f;
        }
    }
}

// -------------------------------------
// UPSAMPLE <- 32x32
// -------------------------------------

void upsample_from_32x32(float* src, int dw, int dh, unsigned char* dst){

    for (int y = 0; y < dh; y++) {
        for (int x = 0; x < dw; x++) {

            float sx = (x + 0.5f) * 32.0f / dw;
            float sy = (y + 0.5f) * 32.0f / dh;

            int x0 = (int)sx;
            int y0 = (int)sy;

            int x1 = (x0 + 1 < 32) ? x0 + 1 : x0;
            int y1 = (y0 + 1 < 32) ? y0 + 1 : y0;

            float dx = sx - x0;
            float dy = sy - y0;

            float v00 = src[y0 * 32 + x0];
            float v10 = src[y0 * 32 + x1];
            float v01 = src[y1 * 32 + x0];
            float v11 = src[y1 * 32 + x1];

            float v =
                v00 * (1-dx)*(1-dy) +
                v10 * dx*(1-dy) +
                v01 * (1-dx)*dy +
                v11 * dx*dy;

            int val = (int)(v * 255.0f);

            if (val < 0) val = 0;
            if (val > 255) val = 255;

            dst[y * dw + x] = (unsigned char)val;
        }
    }
}