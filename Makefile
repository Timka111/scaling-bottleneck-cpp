# ============================================================
#  Makefile — Autoencoder Bottleneck Scaling
# ============================================================

CC      = gcc
CFLAGS  = -O2 -Wall -std=c99 -Isrc
LDFLAGS = -lm
SRC     = src/bmp.c src/model.c

.PHONY: all clean

all: train compress decompress

train: $(SRC) src/train.c
	$(CC) $(CFLAGS) -o train $(SRC) src/train.c $(LDFLAGS)

compress: $(SRC) src/compress.c
	$(CC) $(CFLAGS) -o compress $(SRC) src/compress.c $(LDFLAGS)

decompress: $(SRC) src/decompress.c
	$(CC) $(CFLAGS) -o decompress $(SRC) src/decompress.c $(LDFLAGS)

clean:
	rm -f train compress decompress train.exe compress.exe decompress.exe
