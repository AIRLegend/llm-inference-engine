# -mcpu=apple-m4 enables NEON, the int8 dot-product (SDOT) and fp16 instructions.
CC = clang
CFLAGS = -O3 -mcpu=apple-m4 -Wall -Wextra -fPIC

all: libkernels.dylib libmetal.dylib

libkernels.dylib: kernels.c
	$(CC) $(CFLAGS) -shared -o $@ $<

clean:
	rm -f libkernels.dylib libmetal.dylib

libmetal.dylib: metal/bridge.m
	$(CC) -O2 -fobjc-arc -Wall -shared -framework Metal -framework Foundation -o $@ $<
