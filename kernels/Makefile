# -mcpu=native targets the machine you're building on. Any Apple Silicon chip (M1 or newer)
# has what the kernels need: NEON, the int8 dot-product instruction (SDOT) and fp16.
CC = clang
CFLAGS = -O3 -mcpu=native -Wall -Wextra -fPIC

all: libkernels.dylib libmetal.dylib

libkernels.dylib: kernels.c
	$(CC) $(CFLAGS) -shared -o $@ $<

clean:
	rm -f libkernels.dylib libmetal.dylib

libmetal.dylib: metal/bridge.m
	$(CC) -O2 -fobjc-arc -Wall -shared -framework Metal -framework Foundation -o $@ $<
