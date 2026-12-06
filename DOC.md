# How the engine works, step by step

This document explains what the engine does and why each technique makes it faster. It's
organized in eleven steps, in the order they were built. Each step explains the idea, says
which files to read, shows what was measured, and ends with the lessons.

You only need to know the high-level math of a transformer: embeddings, attention, softmax,
matrix multiplications. The hardware side is explained in the first section, and each step
reminds you of the terms it uses.

All numbers come from one machine: an Apple M4 Pro laptop with 48 GB of memory and a
memory bandwidth of 273 GB/s. The raw measurements are in `bench/results/`.

**Seeing the code at each step.** The git history has one tag per phase of the project. To
read the code as it was at a given step, check out its tag (for example `git checkout phase-2`):

| Steps | Tag |
|---|---|
| 0 | `phase-0` |
| 1 | `phase-1` |
| 2–5 | `phase-2` |
| 6–8 | `phase-3` |
| 9–10 | `phase-4` |

**Contents:** [The hardware you need to know](#the-hardware-you-need-to-know) ·
[0 · Reference implementation](#0-reference-implementation) · [1 · KV cache](#1-kv-cache) ·
[2 · C kernels](#2-c-kernels-simd-threads-and-the-memory-wall) · [3 · Quantization](#3-quantization) ·
[4 · Fast loading with mmap](#4-fast-loading-with-mmap) · [5 · Metal GPU](#5-decoding-on-the-gpu-with-metal) ·
[6 · Batching](#6-batching-and-the-roofline) · [7 · PagedAttention](#7-pagedattention) ·
[8 · Chunked prefill and prefix caching](#8-chunked-prefill-and-prefix-caching) ·
[9 · Speculative decoding](#9-speculative-decoding) · [10 · FlashAttention](#10-flashattention)

---

## The hardware you need to know

### Memory is slow, arithmetic is fast

A processor does two things: it moves numbers from memory into the chip, and it does
arithmetic with them. Moving is usually the slow part. This machine's memory delivers about
273 GB per second, while its processors can do hundreds of billions to trillions of
multiply-adds per second.

If a piece of code uses each number it loads for only one or two operations, the arithmetic
finishes long before the next numbers arrive, and the chip waits. Such code is
**memory-bound**: its speed depends on how fast bytes arrive. Code that does a lot of
arithmetic per byte is **compute-bound**: its speed depends on how fast the chip calculates.

### Prefill and decode

An LLM answers in two phases:

- **Prefill** reads the whole prompt in one pass. Each weight matrix is multiplied by a
  matrix that has one row per prompt token, so each weight loaded from memory is used for
  every prompt token. This is compute-bound.
- **Decode** then writes the answer one token at a time. Each weight matrix is multiplied by a
  single vector, so each weight is loaded from memory and used **once** per token. This is
  memory-bound.

Since decode reads every weight once per token, its speed has a simple upper limit, called the
**roofline**:

```
decode tokens/s  ≤  memory bandwidth  ÷  bytes of weights read per token
```

For example, SmolLM2-1.7B stored in float32 takes 6.8 GB, so this machine can generate at most
273 ÷ 6.8 ≈ 40 tokens per second with it. Almost every step below either **reads fewer bytes**,
**reads them faster**, **uses each byte for more than one token**, or **stops wasting memory
or time**.

### Number formats

How many bytes a weight takes depends on its format: float32 uses 4 bytes, bfloat16 (bf16)
uses 2, an 8-bit integer uses 1, and a 4-bit integer uses half a byte. bf16 is simply a float32
with its last 16 bits removed. Because decode is memory-bound, halving the bytes per weight
roughly doubles the decode speed.

### Caches

Caches are small, fast memories next to the processor cores: about 128 KB per core and 16 MB
shared on this chip. A model's weights take gigabytes, so they never fit; during decode, every
weight comes from main memory, for every token. Beware of benchmarks that run one small piece
of the model many times in a row: that piece stays in the cache and looks much faster than it
really is inside the full model.

### Parallelism on the CPU

A CPU core can apply one instruction to several numbers at once. This is called **SIMD**
(single instruction, multiple data); on ARM chips the SIMD instructions are called **NEON**,
and one NEON instruction can do four float32 multiply-adds. A core can also be given work in
parallel with other cores by splitting it into **threads**. A single core can't keep the memory
busy by itself, but four to eight cores together can, and at that point memory becomes the
limit (the **memory wall**).

### Arithmetic intensity and the ridge point

**Arithmetic intensity** is how many floating-point operations (FLOPs) the code does per byte
it loads; a multiply-add counts as 2 FLOPs. Every processor has a **ridge point**: its peak
FLOPs per second divided by its bandwidth in bytes per second. Code below the ridge point is
memory-bound, so extra arithmetic is nearly free because it hides behind the wait for memory.
Code above it is compute-bound, so every extra operation costs time. Batching (step 6) and
speculative decoding (step 9) add arithmetic per byte on purpose; 4-bit weights start close to
the ridge already, because unpacking them takes extra arithmetic.

### GPU vocabulary

A GPU runs small functions called **kernels** on thousands of threads at once. Starting a
kernel is called a **dispatch**, and each dispatch has a fixed cost of a few microseconds. GPU
threads run in groups of 32, called **SIMD groups** on Apple GPUs, which can add up a value
across the group in one step (`simd_sum`). The CPU sends work to the GPU in a **command
buffer**, a list of dispatches. On Apple Silicon the CPU and GPU share the same memory
(**unified memory**), so data never has to be copied between them.

### Memory pages and mmap

The operating system manages memory in fixed-size **pages** (16 KB on Apple Silicon), and keeps
a **page table** for each program that says where each page physically lives. The `mmap` system
call makes a file look like memory without reading it; each page is loaded from disk the first
time it's touched. Files that were read recently stay in memory, in the operating system's
**page cache**, so mapping them again is instant.

### Serving vocabulary

When a server handles many users at once, these are the usual measurements:

- **Throughput:** tokens per second produced for all users together.
- **Time to first token (TTFT):** how long a user waits before the answer starts.
- **Inter-token latency (ITL):** the gap between two consecutive tokens of one answer.
- **p50 and p99:** the median value, and the value that 99 % of measurements stay below (the
  worst 1 %).
- **Preemption:** stopping a running request to free memory, and restarting it later.

---

## 0. Reference implementation

**Idea.** Start with a correct and deliberately slow forward pass of a Llama-style model in
plain NumPy, and check it against Hugging Face `transformers`. Every later optimization must
still pass that check.

**What to read.**

- `engine/model.py` implements the model: an embedding lookup, then 30 layers of attention and
  MLP, then the output projection. Each layer uses RMSNorm (a cheap normalization), rotary
  position embeddings (RoPE, which rotate queries and keys by an angle that depends on the
  position), grouped-query attention (GQA, where several query heads share one key/value head),
  and a SwiGLU MLP.
- `engine/loader.py` reads the `.safetensors` weight file by hand: 8 bytes with the header
  length, a JSON header describing each tensor, then the raw bytes. The weights are stored in
  bf16, and converting them to float32 is a 16-bit left shift.
- `tests/test_vs_hf.py` compares every logit with `transformers` (allowed difference: 1e-3;
  measured: about 5e-5) and checks that 24 tokens of greedy generation are identical.

**Result (SmolLM2-135M, float32).** 30.4 tokens/s with 16 tokens of context, but only
**2.6 tokens/s with 512**. Without a cache, every new token reruns the whole sequence through
the model, so generating N tokens costs O(N²). That's about 6 % of the roofline.

**Lessons.**

- Per token, prefill is about 60 times cheaper than decode: processing 64 prompt tokens takes
  about as long as generating one token, because both read all the weights once.
- In Hugging Face's Llama, RoPE pairs dimension *i* with dimension *i + d/2*, not *i + 1*. Getting
  this wrong still produces fluent-looking text, just the wrong text.
- **The float64 bug.** `scores / np.sqrt(64)` divides by a NumPy *float64* number, and in NumPy 2
  that turns the whole result into float64. From there, the entire model silently ran in
  float64, **5.4 times slower**, with the same output. The fix was `math.sqrt` and an assertion
  that checks the data type. Check data types and memory layouts before anything else.

## 1. KV cache

**Idea.** In attention, each token produces a query, a key and a value. A token's key and value
depend only on that token and the ones before it, so they never change. Store them in a
**KV cache**, and from then on run only the new token through the model at each step.

**What to read.**

- `engine/kv_cache.py`: two preallocated arrays (keys and values) of shape
  `[layers, kv_heads, max_len, head_dim]`, plus a counter of how many positions are filled.
- `engine/model.py`: positions for RoPE now start at the counter, and the causal mask becomes a
  rectangle (new tokens × all tokens so far). Grouped-query attention is done by reshaping the
  queries into groups that share a key/value head, so the cache is never copied.
- The test feeds a prompt in chunks of 10, 1, 5, 1… tokens and checks the result equals a single
  full pass.

**Result (SmolLM2-135M).** At 512 tokens of context, each new token went from **392 ms to 6.7 ms
(58 times faster)**, and from 33 ms to 6.0 ms at 16 tokens. Of those 6 ms, 4.3 ms is spent
reading 538 MB of weights at 125 GB/s: the model is now memory-bound.

**Lessons.** The cache costs memory: layers × 2 (keys and values) × key/value heads × head size ×
4 bytes per token. That's 46 KB per token for the 135M model, and **393 KB per token for the 1.7B
model**, which doesn't use grouped-query attention. With long contexts or many users, the cache,
not the weights, runs out of memory first. Step 7 deals with that.

## 2. C kernels: SIMD, threads and the memory wall

**Idea.** Almost all of decode is matrix–vector multiplication. Write it in C, and get as close
as possible to the speed of the memory.

**What to read.** `kernels/kernels.c` contains the C code. It's compiled automatically by
`kernels/Makefile` and called from Python through `ctypes` in `engine/kernels.py`.
`bench/kernels_bench.py` measures it on 24 matrices of 8192 × 2048, about 1.6 GB in total, which
is far more than the caches hold.

| Kernel | Threads | Weights read per second |
|---|---:|---:|
| Plain C loop | 1 | 8.8 GB/s |
| NEON, 4 independent accumulators | 1 | 69 GB/s |
| NEON | 4 | 187 GB/s |
| NEON | 8 | **208 GB/s** |
| NEON | 12 (including 4 efficiency cores) | 180 GB/s |
| Apple Accelerate `sgemv` | automatic | 170–190 GB/s |

**Why each step helps.**

- **The plain loop** (`s += w[i] * x[i]`) is slow because each addition has to wait for the
  previous one to finish. The compiler isn't allowed to reorder floating-point additions, so it
  can't fix this by itself.
- **NEON with four accumulators** keeps 16 independent partial sums, which the core can work on
  at the same time. They're added together at the end. This was 8 times faster.
- **Threads** split the rows of the matrix between cores. One core can't have enough memory
  requests in flight to keep memory busy; eight cores can. This was another 3 times faster, and
  then the curve goes flat: memory is now the limit.
- **The thread pool.** A decode step makes about 170 kernel calls of a few microseconds each, and
  creating a thread takes about 20 microseconds. So the threads are created once and kept waiting
  in a loop for the next job. Rows are handed out in groups of 16 from a shared counter, so one
  slow thread doesn't hold up the others. The threads are marked as high priority so macOS runs
  them on the performance cores; without that, the 4-bit kernels in step 3 varied by 2 times
  between runs. Adding the four slower efficiency cores made it *slower*.
- **Fusion.** The query, key and value projections read the same input, so their weight matrices
  are stacked into one; the same goes for the MLP's gate and up matrices. Each layer needs four
  matrix calls instead of seven.

**Result.** SmolLM2-1.7B in float32 decodes at **30.3 tokens/s, 76 % of its 40 tokens/s
roofline**. The 135M model only got 12 % faster, because its weights are small enough that most
of each step is spent in about 600 Python calls; it's limited by overhead, not by memory. That's
why all performance work from here uses the 1.7B model.

**Prefill takes a different path.** When a call processes many tokens at once, the engine expands
the weights to float32 and uses Apple Accelerate's matrix–matrix routine (`sgemm`), which runs on
a dedicated matrix unit (AMX). The number of tokens at which this pays off depends on the format:
8 for float32, 16 for bf16, 64 for 8-bit and 4-bit (`_THRESHOLDS` in `engine/kernels.py`).

## 3. Quantization

**Idea.** Decode speed is limited by bytes per weight, so store each weight in fewer bits: a small
integer plus a scale factor shared by a block of weights.

**The formats** (the same as llama.cpp's). Weights are split into blocks of 32, and each block
stores one 16-bit scale `d`:

```
Q8_0:  w ≈ d · q,        q from -127 to 127   34 bytes per 32 weights = 8.5 bits per weight
Q4_0:  w ≈ d · (q − 8),  q from 0 to 15       18 bytes per 32 weights = 4.5 bits per weight
```

A separate scale per block means one large weight doesn't force all the small weights of its row
to round to zero. bf16 loses nothing here, because the model was trained in bf16.

**The kernel trick.** The input vector is also converted to 8-bit integers. Then each block's dot
product is pure integer arithmetic, which ARM's `SDOT` instruction does 16 multiply-adds at a
time, and the two scales are applied once per block. See `engine/quant.py` for a NumPy version
and `dot_q4_0_q8_0` in `kernels/kernels.c` for the fast one.

**Result (SmolLM2-1.7B, CPU).** Quality is measured with perplexity on WikiText-2: roughly, how
surprised the model is by real text. Lower is better.

| Format | Bits per weight | Decode tokens/s | Speed-up | Perplexity |
|---|---:|---:|---:|---:|
| float32 | 32 | 30.3 | 1.0× | 10.176 |
| bf16 | 16 | 45.7 | 1.5× | 10.176 |
| Q8_0 | 8.5 | 80.6 | 2.7× | 10.189 (+0.1 %) |
| Q4_0 | 4.5 | **103.4** | **3.4×** | 11.415 (+12 %) |

**Lessons.**

- 8 bits costs almost nothing in quality. 4 bits hurts small models more: the 135M model's
  perplexity rose by 25 %.
- **The 4-bit kernel became compute-bound.** It only reads weights at 115 GB/s, against 208 for
  float32, because unpacking the 4-bit values and applying the scales takes longer than loading
  the 18 bytes of a block. That's why it's 3.4 times faster and not 7.
- The output layer (`lm_head`) is kept at 8 bits when the rest is 4-bit, as llama.cpp does,
  because its errors go straight into the final scores.
- At 2048 tokens of context, the 1.7B model's KV cache (805 MB) is larger than its 4-bit weights,
  and quantizing the weights does nothing about that.
- llama.cpp is 1.6 times faster than this on CPU at 4 bits. It rearranges the weights when loading
  so that one instruction (`SMMLA`) can process several rows at once: a memory layout trick.

## 4. Fast loading with mmap

**Idea.** Convert the model once into the exact bytes the kernels use, save that to a file, and
map the file into memory with `mmap` instead of loading it.

**What to read.** `engine/llmq.py` writes and reads the `.llmq` format: a short header, a JSON
description of every tensor, and the tensors themselves, already fused and quantized, each
starting at a multiple of 16 KB (the page size). Convert a model with
`python -m engine.llmq <model_dir> <format>`.

**Result (SmolLM2-1.7B, 4-bit).** Loading went from **6.3 s to 0.01 s**, and peak memory from
**10.1 GB to 1.0 GB**. Pages are only read when first used, the page cache makes a second run
instant, and two processes using the same model share its memory. Starting every tensor on a page
boundary is also what lets the GPU use the file's memory directly in step 5.

## 5. Decoding on the GPU with Metal

**Idea.** Run decode on the GPU, which has more memory bandwidth to spare and much more arithmetic
than the CPU.

**What to read.** `kernels/metal/kernels.metal` contains the GPU kernels,
`kernels/metal/bridge.m` is a small Objective-C layer that drives Metal, and `engine/metal.py` is
the Python side.

- **One command buffer per token.** A decode step of the 1.7B model is 290 GPU kernels. Python
  builds the list of operations once, and for each token the whole list is sent to the GPU in a
  single command buffer, so the CPU's overhead is only 0.25 ms per token. ggml and CUDA Graphs use
  the same idea.
- **No copies.** The memory-mapped model file is handed to the GPU as it is, without copying it.
  The KV cache lives in memory that both sides can see: the CPU fills it during prefill, and the
  GPU reads it during decode.
- **The matrix–vector kernel.** Each group of 32 GPU threads computes 4 output rows. The threads
  take turns along the row, each keeping a partial sum, and `simd_sum` adds the 32 partial sums
  at the end.

**Result (SmolLM2-1.7B decode, tokens/s).**

| Format | This engine, CPU | **This engine, GPU** | llama.cpp, GPU |
|---|---:|---:|---:|
| bf16 | 45.7 | **67.3** | 68.0 |
| Q8_0 | 80.6 | **113.5** | 114.5 |
| Q4_0 | 103.4 | **170.5** | 174.3 |

**Within 1–2 % of llama.cpp.** In float32 the GPU reads memory at 245 GB/s, 90 % of the hardware's
maximum.

**Lessons.**

- The 135M model is limited by dispatches on the GPU: its 362 kernels per token take 1.7 ms of GPU
  time for only 0.33 ms worth of memory reads. llama.cpp merges small operations to have fewer
  dispatches.
- Prefill is where llama.cpp is far ahead: about 1,630 tokens/s against about 275 for a 512-token
  prompt, because it has dedicated GPU matrix–matrix kernels.
- For 8-bit and 4-bit weights, the CPU and GPU logits differ by about 1, because the CPU kernels
  round the input vector to 8 bits and the GPU kernels don't.

## 6. Batching and the roofline

**Idea.** If B users each need one token, read the weights once and multiply them by all B input
vectors together, instead of reading them B times.

**What to read.** `Llama.decode_batch` in `engine/model.py` (everything is shared except
attention, since each sequence attends to its own history), the 4-token kernels in
`kernels/kernels.c` (they load and unpack a block of weights once and use it for four tokens),
`engine/scheduler.py`, `bench/batch_bench.py` and `bench/serve_bench.py`.

**Measured (SmolLM2-1.7B, 128 tokens of context):**

| Batch size | float32 ms per step | float32 tokens/s, all users | 4-bit tokens/s, all users |
|---:|---:|---:|---:|
| 1 | 33.5 | 30 | 98 |
| 4 | 42.8 | 93 | 197 |
| 16 | 114.9 | 139 | 212 |
| 64 | 218.8 | **292** | 212 |

Serving 4 users costs only 28 % more time than serving 1. Extra users are almost free as long as
the code is memory-bound, and stop being free at the ridge point (see the hardware section). The
batch size where that happens is roughly ridge point × bytes per weight ÷ 2: about 3 for float32
on the NEON kernels, about 17 with Accelerate's matrix unit (which the engine uses from 8 tokens),
and below 1 for 4-bit weights, which are compute-bound even for a single user. That's why, with
many users, **float32 on the matrix unit beats 4-bit** (292 against 212 tokens/s). 4-bit weights
make a single user faster much more than they increase a server's total output.

**Static and continuous batching.** The serving benchmark sends 48 requests at about 4 per
second. Each asks for up to 512 tokens but actually stops after 16 to 256, and the KV cache has
room for 4,096 tokens in total. That's more work than the machine can keep up with, on purpose.
*Static batching* runs a group of requests until all of them finish. *Continuous batching* lets
requests join and leave at every step.

| | Static | Continuous |
|---|---:|---:|
| Throughput | 50.9 tokens/s | 58.9 tokens/s |
| Median time to first token | 51.8 s | 46.5 s |
| Largest batch | 6 | 6 |

Both got stuck at 6 requests at a time. Each request reserved cache space for its prompt plus
512 tokens, and only 33 % of that reserved space was ever used.

## 7. PagedAttention

**Idea (from vLLM).** Manage the KV cache the way an operating system manages memory. The cache
is a pool of blocks of 16 tokens. Each sequence has a **block table**, the list of blocks that
hold its tokens, and gets a new block only when its last one is full. A sequence wastes less than
one block. For example, a 40-token sequence with block table `[7, 2, 19]` keeps its token 37 in
block 19, slot 5.

**What to read.** `engine/paged.py` has both `PagedAllocator` and the older `ReservingAllocator`,
working on the same pool so they can be compared fairly. `paged_attention` in `kernels/kernels.c`
looks up the block table once every 16 keys.

**Preemption.** Requests are now admitted as soon as their prompt fits. When running requests
grow and the pool fills up, the newest request is stopped, its blocks are freed, and it's
restarted later. At first this caused a *preemption storm*: 395 preemptions for 48 requests, as
the same requests were let in and kicked out over and over. Admitting new requests only while
10 % of the pool stays free fixed it.

**Result (same workload and memory as step 6).**

| | Reserved space | Paged, 10 % kept free |
|---|---:|---:|
| Cache space holding real tokens | 33 % | 97 % |
| Average batch size | 4.6 | 14.3 |
| Throughput | 58.9 tokens/s | **80.7 tokens/s** |
| Median time to first token | 46.5 s | **3.6 s** |
| Median time per output token | 79 ms | 208 ms |

**Lessons.** Less wasted memory means more requests at once, which means more throughput. On a
GPU, where a batch of 14 costs about the same as a batch of 1, the gain would be close to the 2–4
times reported by vLLM; on this CPU it's 37 %. Bigger batches also make each user's tokens arrive
more slowly: that's the basic trade-off between total throughput and each user's speed.

## 8. Chunked prefill and prefix caching

**Chunked prefill.** Processing a 1,000-token prompt takes about 3.5 s, and while it runs, every
other user's answer stops streaming. The fix is to process at most N prompt tokens per step and
alternate with decode steps (`Scheduler(prefill_chunk=N)`). With long prompts (512 to 1,024
tokens):

| | No chunks | Chunks of 128 | Chunks of 32 |
|---|---:|---:|---:|
| Worst 1 % of gaps between tokens | **9.3 s** | **0.83 s** | 0.69 s |
| Throughput | 21.8 tokens/s | 22.1 | 16.5 |

Chunks of 128 removed the freezes without costing throughput. Chunks of 32 cost 25 % throughput,
because every step reads all the weights again. vLLM goes further and puts the chunk and the
decode tokens in the same forward pass; this engine doesn't.

**Prefix caching.** When many prompts start with the same text, such as a shared system prompt,
the keys and values for that part are identical, so they're computed once and the blocks are
shared (`engine/prefix_cache.py`). Each full block is identified by a hash of its tokens combined
with the hash of the block before it, because the same tokens after a different beginning have
different keys and values. Shared blocks have a reference count, and blocks nobody is using stay
cached until the memory is needed, oldest first. With 48 requests sharing a 512-token system
prompt:

| | Prefix caching off | On |
|---|---:|---:|
| Prompt blocks reused | — | 84 % |
| Throughput | 25.1 tokens/s | **58.4 tokens/s (2.3×)** |
| Median time to first token | 121 s | **11 s** |
| Preemptions | 325 | 17 |

It saves computation, since the shared part is processed once, and memory, since all 48 requests
point to the same 32 blocks.

## 9. Speculative decoding

**Idea.** A small *draft* model guesses the next k tokens. The big *target* model checks all of
them in one pass, keeps the guesses it agrees with, and adds one token of its own. The output is
**exactly** what the big model would have written alone. Rejected guesses are discarded by moving
the KV cache's length back. See `engine/speculative.py` and `bench/spec_bench.py`.

**Result (SmolLM2-1.7B in float32 as the target, SmolLM2-135M as the draft).**

| Guesses (k) | Tokens/s | Speed-up | Guesses accepted |
|---:|---:|---:|---:|
| none (target alone) | 26.8 | 1.00× | |
| 1 | 30.9 | 1.15× | 76 % |
| **3** | **39.1** | **1.46×** | 61 % |
| 6 | 27.1 | 1.01× | 43 % |

**Lessons.**

- **The best k depends on the kernel.** With k = 3 the target checks 4 tokens, exactly what the
  4-token kernels from step 6 handle in one go. A 4-token pass costs 1.33 times a 1-token pass,
  while a 3-token pass costs 1.43 times.
- **With a 4-bit target it's slower** (0.6 to 0.7 times the normal speed). The 4-bit kernel is
  compute-bound, so checking 2 tokens costs twice as much as checking one. Speculation only pays
  off when checking several tokens costs about the same as generating one.
- With an 8-bit target the output once differed from normal decoding, at a token where the top two
  scores were only 0.04 apart: the 1-token and 4-token passes round their inputs slightly
  differently. "Exactly the same output" holds up to floating-point rounding.

## 10. FlashAttention

**Idea.** During prefill, standard attention builds a table with one score for every pair of
tokens: for 32 heads and 4,096 tokens that's 32 × 4096 × 4096 × 4 bytes = 2.1 GB, plus the same
again for the softmax. FlashAttention computes exactly the same result in tiles and never builds
the full table. For each query it keeps the highest score seen so far, the running sum of the
softmax and the running output; when a new tile has a higher score, it rescales what it has so far
by `exp(old max − new max)`. Tiles that are entirely in a query's future are skipped, since the
causal mask would hide them anyway. See `engine/flash.py`; the engine uses it for prefill chunks of
256 tokens or more.

**Result (attention of one layer of SmolLM2-1.7B, 32 heads).**

| Tokens | Standard: time | Standard: memory | Flash: time | Flash: memory |
|---:|---:|---:|---:|---:|
| 1,024 | 118 ms | 411 MB | 51 ms | 19 MB |
| 4,096 | 2,278 ms | 6,476 MB | 746 ms | **44 MB** |

The results agree to within 1e-6. On the full model with a 2,048-token prompt (1.7B, 4-bit),
prefill went from **14.5 s to 9.1 s** and peak memory from **4.1 GB to 2.0 GB**. A first version
still built the full score table before switching to the tiled path, and only reached 10.5 s:
measure memory, not just time.

**Lesson.** On a GPU, the point of FlashAttention is to keep each tile in the chip's small on-chip
memory instead of writing the big table out to main memory and reading it back. On a CPU the same
effect shows up as tiles that fit in the cache. The paged decode kernel from step 7 already used
the same running softmax.
