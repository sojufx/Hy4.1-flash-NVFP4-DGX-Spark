# Hy4.1-flash NVFP4 on One DGX Spark: ~40 tok/s on code, ~51 tok/s at 4 users (thinking off)

This is my setup for running [Tencent's Hy4.1-flash](https://huggingface.co/tencent/Hy4.1-flash) on a single NVIDIA DGX Spark (GB10, 128 GB), using the NVFP4 checkpoint [RadixArk/Hy4.1-flash-NVFP4](https://huggingface.co/RadixArk/Hy4.1-flash-NVFP4) and vLLM with my patch.

The checkpoint is 227 GB, so it doesn't fit in the Spark's memory as it is. Two changes make it fit and run faster:

- **The Engram tables stay on the SSD.** They are 127 GB of lookup tables, and each token needs only a few rows. My reader fetches those rows from the SSD while the model runs, so only about 87 GiB goes into memory.
- **The dense layers become 4-bit at load.** The checkpoint has 4-bit experts but leaves about 11 GB of attention, gate and shared layers in BF16, and those are read at every step. I convert them to NVFP4 weights with BF16 activations, which needs no calibration.

Vision, tool calling, reasoning and the DFly drafter work, with 4 users at 131K context each.

## Speed

Decode tok/s on one DGX Spark, 24 December 2026, 512 output tokens at most, temperature 0. One user is the decode rate after the first token. 4 users is all tokens from 4 simultaneous requests divided by wall time. Raw results are in [`results/`](results/).

**Thinking off** ([`eval/nothink.py`](eval/nothink.py), 2-3 short prompts per kind, one pass):

| Draft tokens | Code | JSON | HTML | Prose | 4 users, mixed |
| --- | ---: | ---: | ---: | ---: | ---: |
| **3 (default)** | **39.4** | **39.6** | **42.7** | **21.8** | **51.3** |
| 7 (`DRAFT=7`) | 40.4 | 42.3 | 50.3 | 17.2 | 43.0 |

The drafter guesses code and markup much better than prose, so speed depends on what the model writes. `DRAFT=7` helps if one user mostly writes HTML or JSON; 3 is better for prose and for several users.

**Thinking on** (`eval/checks.py bench`, one run each):

| Setup | One user, code / prose | 4 users, code / prose |
| --- | ---: | ---: |
| Dense layers in BF16, 7 draft tokens | 19.3 / 17.5 | 46.2 / 46.4 |
| 4-bit dense layers, 2 draft tokens | 28.8 / 27.4 | 67.1 / 61.3 |
| **4-bit dense layers, 3 draft tokens (default)** | **29.2 / 25.9** | **66.0 / 64.4** |

**The speed of this model on a Spark is set by how many bytes each step reads.** On one 8,192 × 4,096 layer, a BF16 multiply took about 295 µs and FlashInfer's 4-bit-weight kernel for this chip took 86 µs. vLLM picks a different kernel on GB10, which failed at load on my Spark (driver 580), so the patch selects this one directly.

**Fewer draft tokens suit this chip when thinking is on.** Each draft token wakes up to 16 more experts per layer. With 7 drafts, the last three were accepted 6% of the time or less.

The smaller dense layers also leave room for about 1.09M tokens of KV cache, up from about 0.3M.

## Install

You need a DGX Spark with Docker, about 230 GB of SSD space for the model and about 50 GB for the image.

```bash
git clone https://github.com/sojufx/Hy4.1-flash-NVFP4-DGX-Spark.git
cd Hy4.1-flash-NVFP4-DGX-Spark
hf download RadixArk/Hy4.1-flash-NVFP4 --local-dir ~/models/Hy4.1-flash-NVFP4
./build.sh      # about 20-30 min; stop any running model first
./start.sh      # port 8000 on localhost, model name "hy4.1-flash"
```

A start takes about 3–4 minutes with the model on a USB SSD. The first one takes longer, because some kernels are compiled then; they are kept in a Docker volume. Put the model on your fastest SSD, since the Engram rows are read from it while the model runs.

Check it with `python3 eval/checks.py smoke`, and measure it with `python3 eval/checks.py bench > out.jsonl && python3 eval/benchsum.py out.jsonl`.

### Settings (`start.sh`)

| Variable | Default | |
| --- | --- | --- |
| `TRUNK` | `w4a16` | 4-bit dense layers. `bf16` = as in the checkpoint. `fp8` is there but I haven't tested it |
| `DRAFT` | `3` | draft tokens per step, 1–7, `0` = off |
| `CONTEXT` | `131072` | tokens per request |
| `SEQS` | `4` | concurrent requests |
| `MEMORY` | `0.86` | vLLM `--gpu-memory-utilization` |
| `CHUNK` | `2048` | prompt tokens per step |
| `MODEL_DIR` / `STATE_DIR` / `PORT` / `NAME` / `IMAGE` | | |

## Using it

The API is OpenAI-compatible. The model has two reasoning modes, off and high. My chat template maps `reasoning_effort` `none` and `minimal` to off and everything else to high. The model's default temperature is 0.9.

## Known limits

- **I haven't measured quality yet.** Math, code, image and tool-call checks pass, but I haven't run a full eval on the 4-bit dense layers. Use `TRUNK=bf16` for the checkpoint's own precision.
- **I haven't run `build.sh` from start to finish for this model.** Its steps are the same as in my [Mistral 5 Nano recipe](https://github.com/sojufx/Mistral5-NemoChonk-Nano-NVFP4-DGX-Spark), which builds cleanly, and I ran this patch and `start.sh` on my own image made that way. If the build fails for you, please open an issue.
- **Answers can differ between runs at temperature 0.** I haven't found the cause.
- **Long new prompts are limited by the SSD.** Reading Engram rows for 2,048 new tokens took 2.2 s on my USB SSD, which caps prompt speed at about 930 tok/s there.
- **Context above 131K is untested**, although the model supports 1M.
- **The license has conditions.** The weights are under Tencent's Hy license; read it before commercial use.

## What's in the patch

[`patches/hy41-spark.diff`](patches/hy41-spark.diff) applies to the vLLM sources that `build.sh` clones at a pinned commit:

- Hy4.1 support from [vLLM PR 77374](https://github.com/vllm-project/vllm/pull/77374);
- the Engram SSD reader (`engram_disk.c`, 64 read threads, works inside CUDA graphs);
- the load-time 4-bit dense layers (`online/trunk.py`). The output head stays BF16 because the drafter shares it, and `kv_b_proj` stays BF16 because the attention kernel reads it as a plain matrix;
- a fix so the BF16 drafter loads next to an NVFP4 model;
- a fix so answers with reasoning off arrive as normal content.

## Credits

[Tencent](https://huggingface.co/tencent) for the model, [RadixArk](https://huggingface.co/RadixArk) for the NVFP4 checkpoint, and the [vLLM](https://github.com/vllm-project/vllm) and [FlashInfer](https://github.com/flashinfer-ai/flashinfer) teams for the engine and kernels. My code is Apache-2.0; see [`NOTICE`](NOTICE).
