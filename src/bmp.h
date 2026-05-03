#ifndef BMP_H
#define BMP_H

/* Load BMP -> 8-bit grayscale. Returns malloc'd buffer, sets w/h. */
unsigned char* load_bmp_gray(const char* path, int* w, int* h);

/* Save 8-bit grayscale -> 24-bit BMP (R=G=B). Returns 1 on success. */
int save_bmp_gray(const char* path, unsigned char* data, int w, int h);

/* Bilinear resize src[sw*sh] -> dst[32*32] float [0,1] */
void resize_to_32x32(unsigned char* src, int sw, int sh, float* dst);

/* Bilinear upsample src[32*32] float [0,1] -> dst[dw*dh] uint8 */
void upsample_from_32x32(float* src, int dw, int dh, unsigned char* dst);

#endif /* BMP_H */
