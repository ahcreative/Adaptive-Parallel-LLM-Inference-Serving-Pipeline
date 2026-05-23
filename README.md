# ⚡ AdapServe: Adaptive Parallel Prefill Scheduling + Speculative Decoding for LLM Inference

> A five-stage LLM serving pipeline that slashes inference latency through CUDA multi-stream chunked prefill and greedy speculative decoding — built from scratch and benchmarked on real GPU hardware.

---

## 🧠 What Problem Does This Solve?

LLM inference has two fundamentally different bottlenecks:

**Prefill** — compute-bound, builds the KV cache, blocks the GPU for the entire prompt duration. A single 400-token summarization prompt freezes all other requests until it finishes.

**Decode** — memory-bandwidth-bound, generates one token at a time, leaves most CUDA cores sitting idle.

Production systems like vLLM co-schedule both phases on the same GPU, causing head-of-line blocking. AdapServe tackles both problems with a single co-designed pipeline.

---

## 🚀 Key Results

| Metric | Value |
|---|---|
| Wall-clock speedup (40 mixed requests) | **1.63x** over sequential baseline |
| Speculative decoder acceptance rate | **47.6%** across Benchmark B |
| QA TTFT reduction (sequential mode) | **12.8% avg** across 10 requests |
| CUDA streams verified non-default | ✅ All 4 confirmed |
| Adaptive draft depth K (initial → final) | **5 → 3** (self-tuned at runtime) |

---

## 🏗️ System Architecture

AdapServe is a 5-stage pipeline. Every stage is thread-safe and supports real concurrent execution.

```
Incoming Requests
       ↓
 RequestQueue (thread-safe FIFO)
       ↓
 ThreadPoolExecutor (4 workers)
       ↓
 WorkloadProfiler → classifies by prompt length (threshold: 120 tokens)
       ↓                              ↓
 Direct Prefill               ChunkedPrefillScheduler
 (default CUDA stream)        (4 non-default CUDA streams, round-robin)
       ↓                              ↓
              KVCacheManager (LRU, max 32 entries, threading.Lock)
                             ↓
                    SpeculativeDecoder
              (LLaMA-3.2-3B draft → LLaMA-3-8B verify)
                             ↓
                    AdaptiveScheduler
              (adjusts chunk size + draft depth K live)
                             ↓
              Generated Tokens + TTFT / TBT / P99 metrics
```

---

## 🔧 Pipeline Stages

### Stage 1: WorkloadProfiler
Tokenizes each prompt (truncated at 2048 tokens) and routes it based on a 120-token threshold. Prompts above threshold go to chunked prefill; below go to single-pass direct prefill.

### Stage 2: ChunkedPrefillScheduler 🔀
Splits long prompts into 128-token chunks. Each chunk is dispatched on a separate CUDA stream selected round-robin from a pool of 4 pre-created non-default streams. The default stream stays free for decode operations. All streams are synchronized after the final chunk.

```python
for i, start in enumerate(range(0, seq_len, chunk_size)):
    stream = self.streams[i % len(self.streams)]
    with torch.cuda.stream(stream):
        out = model(chunk, past_key_values=cache, use_cache=True)
        cache = out.past_key_values
for stream in self.streams:
    stream.synchronize()
```

### Stage 3: KVCacheManager 💾
Stores completed KV cache blocks in an `OrderedDict` (max 32 entries, LRU eviction). All inserts and evictions are protected by a `threading.Lock` for safe concurrent access across `ThreadPoolExecutor` workers.

### Stage 4: SpeculativeDecoder ⚡
Two sub-steps per decode iteration:

**Draft step** — `Llama-3.2-3B-Instruct` generates K candidate tokens autoregressively using `torch.argmax`, reusing its own KV cache.

**Verify step** — current sequence + all K draft tokens are concatenated and passed to `Meta-Llama-3-8B-Instruct` in a single batched forward pass.

At each position, if `torch.argmax(target_logits[i])` matches `draft_tokens[i]`, the token is committed. First mismatch appends the target's correction. Each step commits between 1 and K+1 tokens. Output is provably identical to standard autoregressive greedy decoding.

### Stage 5: AdaptiveScheduler 🎛️
Reads live system signals after each completed request and adjusts two control parameters:

| Signal | Condition | Action |
|---|---|---|
| Acceptance rate | > 0.75 | Increment K (max 8) |
| Acceptance rate | < 0.40 | Decrement K (min 2) |
| KV occupancy | > 85% | Decrease chunk size by 64 (min 64) |
| Prefill queue depth | > 4 | Increase chunk size by 64 (max 512) |

---

## 📊 Benchmark Results

### Benchmark A vs B (40 Mixed Requests)

| Metric | Sequential (BM-A) | Parallel (BM-B) |
|---|---|---|
| Wall-clock total | 753.2s | 460.8s |
| Speedup | 1.00x | **1.63x** |
| Speculative acceptance rate | — | 47.6% |
| Final draft depth K | — | 3 |

### QA TTFT — Sequential Mode (10 Requests)
Average reduction: **12.8%** (9 of 10 requests improved)

### Summarization TTFT — Sequential Mode
TTFT increases on T4 due to the single compute engine (multiple chunk calls vs 1 baseline call). The chunked prefill benefit is request interleaving under concurrent load — not single-request TTFT. The 1.63x wall-clock speedup in Benchmark B is the correct evidence.

---

## 🛠️ Models and Config

| Parameter | Value |
|---|---|
| Target model | `meta-llama/Meta-Llama-3-8B-Instruct` (4-bit NF4) |
| Draft model | `meta-llama/Llama-3.2-3B-Instruct` (fp16) |
| Shared vocabulary | 128K LLaMA-3 tokenizer |
| Prefill threshold | 120 tokens |
| Default chunk size | 128 tokens (range: 64–512) |
| Default draft depth K | 5 (range: 2–8) |
| Max output tokens | 80 |
| CUDA prefill streams | 4 |
| Concurrent workers | 4 (ThreadPoolExecutor) |
| Hardware | Google Colab T4 (16GB VRAM) |

---

## 📁 Repository Structure

```
AdapServe/
├── AdapServe-Adaptive Parallel LLM Inference Serving Pipeline.ipynb    # Full pipeline implementation and benchmarks
├── AdapServe-Adaptive Parallel LLM Inference Serving Pipeline.pdf   # IEEE-style paper writeup
└── README.md
```

---

## 🔬 Datasets Used

| Dataset | Task | Count |
|---|---|---|
| CNN/DailyMail | Summarization (prefill-heavy) | 20 articles |
| Natural Questions | QA (decode-heavy) | 10 questions |
| ShareGPT | Dialogue (mixed-length) | 10 turns |

---

## ⚠️ Known Limitations

**Global model lock** — limits parallel speedup to CPU-side work. GPU compute is never truly parallel across requests on a single GPU instance.

**T4 single compute engine** — CUDA stream overlap between chunk calls does not occur at the GPU compute level. The multi-stream architecture is correct for multi-engine hardware (A100, H100).

**Byte-level memory tracking gap** — the KVCacheManager tracks entry counts, not GPU bytes. At queue depth 8, one request hit CUDA OOM (112 MB needed, 111.81 MB free with 14.45 GB in use). A byte-level admission guard would prevent this.

**No production system comparison** — baseline is a hand-written sequential decoder. Direct comparison against vLLM or DeepSpeed-FastGen is future work.

---

## 🔮 Future Work

Byte-level GPU memory monitoring with admission control to prevent OOM at high queue depths.

True multi-GPU serving by replacing the global model lock with per-GPU model replicas.

Direct benchmarking against vLLM and DeepSpeed-FastGen on identical hardware.

---

## 📚 References

Built on ideas from vLLM (PagedAttention), DistServe (phase disaggregation), EAGLE / EAGLE-2 (speculative decoding), and greedy acceptance proof (Xia et al., ACL 2024).

---

## 👨‍💻 Authors

**22i-1951 and 22i-1937** — PDC + NLP Course Project, Cluster 1: Integrated PDC + NLP
