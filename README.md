# llm-inference-engine

A small inference engine for Llama-style language models, written from scratch in Python,
NumPy, C and Metal, to learn *why* tools like llama.cpp and vLLM are fast. It was built in
eleven steps, each adding one technique and measuring what it bought: a KV cache, hand-written
SIMD kernels, 4-bit quantization, GPU decoding, batching, PagedAttention, prefix caching,
speculative decoding and FlashAttention.

On an M4 Pro laptop, it decodes SmolLM2-1.7B at **170 tokens/s** on the GPU, within about 2 %
of llama.cpp on the same model.

**[DOC.md](DOC.md)** explains every step: the idea, the code to read, the measurements and the
lessons. It starts with a short introduction to the hardware concepts involved, so you only need
the high-level math of a transformer to follow it.

## Requirements

- A Mac with Apple Silicon (M1 or newer). The CPU kernels use ARM NEON instructions and the GPU
  code uses Metal, so other platforms aren't supported.
- Python 3.10 or newer, and the Xcode command-line tools (`xcode-select --install`) for `clang`
  and `make`. The C and Metal code is compiled automatically the first time it's used.
- Disk space: 270 MB for the small model, 3.4 GB more for the 1.7B model, plus the converted
  model files if you run `make convert`.

## Quick start

```bash
make            # create a virtualenv, install dependencies, download SmolLM2-135M, run the tests
.venv/bin/python -m engine.generate "What is the capital of France?"
```

To reproduce the performance numbers (steps 2 to 10), get the larger model and convert it to
the engine's file format:

```bash
make models-big convert
.venv/bin/python -m engine.generate "Tell me a story" --model models/SmolLM2-1.7B-Instruct.q4_0.llmq --metal
```

The tests compare the engine's output with Hugging Face `transformers`, which only the tests
use. If a model hasn't been downloaded, the tests that need it are skipped.

## Usage

```bash
.venv/bin/python -m engine.generate "Why is the sky blue?" --fmt q4_0     # CPU, 4-bit weights
.venv/bin/python -m engine.llmq models/SmolLM2-1.7B-Instruct q4_0          # convert a model to one format
.venv/bin/python -m bench.bench --phase my-run --model models/SmolLM2-1.7B-Instruct.q4_0.llmq --metal
.venv/bin/python -m bench.serve_bench --help                              # multi-user benchmarks
```

Each benchmark saves its numbers to `bench/results/<name>.json`. The files already there are the
measurements quoted in [DOC.md](DOC.md).

To see the code as it was at a given step, check out its tag: `phase-0` (step 0), `phase-1`
(step 1), `phase-2` (steps 2–5), `phase-3` (steps 6–8) or `phase-4` (steps 9–10).

## Layout

```
engine/    the model and everything around it, in Python
             model.py       forward pass (single sequence and batched)
             loader.py      reads .safetensors weight files
             kv_cache.py    the KV cache for a single sequence
             quant.py       bf16, Q8_0 and Q4_0 formats (NumPy reference)
             kernels.py     Python bindings for the C kernels
             llmq.py        the engine's own memory-mappable model format
             metal.py       GPU decoding
             paged.py       paged KV cache shared by many sequences
             scheduler.py   serves many requests (continuous batching)
             prefix_cache.py, speculative.py, flash.py, sampler.py, tokenizer.py, generate.py
kernels/   kernels.c (CPU: NEON + thread pool), metal/ (GPU kernels + Objective-C bridge)
tests/     the engine must match Hugging Face, and optimizations must not change the output
bench/     benchmarks, with their results in bench/results/
DOC.md     step-by-step explanation of the engine
```

## Results

All numbers are from an Apple M4 Pro (48 GB, 273 GB/s of memory bandwidth). "Decode" is the speed
of generating tokens one at a time. "Context" is how many tokens are already in the conversation.
"% of roofline" compares the speed with the limit set by memory bandwidth (see [DOC.md](DOC.md)).

**SmolLM2-135M, decode tokens/s**

| Step | What changed | Context 16 | Context 512 | Note |
|---|---|---:|---:|---|
| 0 | [NumPy reference](DOC.md#0-reference-implementation) | 30.4 | 2.6 | no cache yet |
| 1 | [KV cache](DOC.md#1-kv-cache) | 166.7 | 150.2 | 58× faster at 512 tokens |
| 2 | [C kernels](DOC.md#2-c-kernels-simd-threads-and-the-memory-wall) | 186.7 | 185.8 | limited by Python overhead |
| 3 | [4-bit weights](DOC.md#3-quantization), CPU | 356.3 | 255.1 | +25 % perplexity at this size |
| 5 | [GPU](DOC.md#5-decoding-on-the-gpu-with-metal), 4-bit | 563.9 | 291.5 | limited by kernel launches |

**SmolLM2-1.7B, decode tokens/s**

| Step | What changed | Context 16 | Context 512 | % of roofline | llama.cpp |
|---|---|---:|---:|---:|---:|
| 1 | NumPy float32 + KV cache | 25.4 | 23.2 | 64 % | |
| 2 | C kernels, float32 | 30.3 | 25.7 | 76 % | |
| 3 | C kernels, bf16 / 8-bit / 4-bit | 45.7 / 80.6 / **103.4** | 37.2 / 50.7 / 69.1 | 57 / 54 / 38 % | CPU 4-bit: 166.6 |
| 4 | [Memory-mapped model file](DOC.md#4-fast-loading-with-mmap) | | | | loading: 6.3 s → 0.01 s |
| 5 | GPU, bf16 / 8-bit / 4-bit | 67.3 / 113.5 / **170.5** | 61.3 / 97.3 / 137.6 | 84 / 76 / 63 % | GPU: 68.0 / 114.5 / 174.3 |

**Serving many users** (SmolLM2-1.7B, float32, CPU; 48 requests arriving faster than they can be
served). Throughput is tokens/s for all users together; time to first token is the median wait.

| Step | What changed | Throughput | Time to first token | Note |
|---|---|---:|---:|---|
| 6 | [Static batching](DOC.md#6-batching-and-the-roofline) | 50.9 tokens/s | 51.8 s | |
| 6 | Continuous batching | 58.9 tokens/s | 46.5 s | only 6 requests fit in memory at once |
| 7 | [PagedAttention](DOC.md#7-pagedattention) | 80.7 tokens/s | 3.6 s | cache space actually used: 33 % → 97 % |
| 8 | [Chunked prefill](DOC.md#8-chunked-prefill-and-prefix-caching) | | | worst pauses between tokens: 9.3 s → 0.83 s |
| 8 | Prefix caching (shared 512-token prompt) | 25.1 → 58.4 tokens/s | 121 s → 11 s | 84 % of prompt blocks reused |

**Single-user extras**

| Step | What changed | Result |
|---|---|---|
| 9 | [Speculative decoding](DOC.md#9-speculative-decoding) | 1.7B float32 with the 135M model guessing 3 tokens: 26.8 → 39.1 tokens/s, same output |
| 10 | [FlashAttention](DOC.md#10-flashattention) | 2,048-token prompt: 14.5 s → 9.1 s, peak memory 4.1 → 2.0 GB |

## Where the speed comes from

1. **Don't recompute** (KV cache): 58× faster at 512 tokens of context.
2. **Read fewer bytes** (bf16, 8-bit, 4-bit): decode speed is roughly memory bandwidth divided by
   the size of the weights.
3. **Read them faster** (SIMD, threads, GPU): from 9 GB/s with a plain loop to 245 GB/s on the
   GPU, 90 % of the hardware's limit.
4. **Use each read for more tokens** (batching, speculative decoding), until arithmetic becomes the
   limit.
5. **Don't waste the memory that limits the batch** (PagedAttention, prefix caching).
6. **Don't make one request wait for another** (continuous batching, chunked prefill).

## License

[MIT](LICENSE)
