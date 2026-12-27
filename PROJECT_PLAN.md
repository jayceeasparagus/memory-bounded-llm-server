# Memory-Bounded LLM Inference Server

**Current milestone · Phase 3F complete, shared-pool pressure and reclamation** — [Experiment log](EXPERIMENT_LOG.md)

The worker accepts either KVCacheManager for static storage or BlockCacheManager for a shared block pool. Run `python -m benchmarks.demo_block_cache` to trace one request. Tests manually interleave token iterators. The queue still runs each selected request to completion. Next, compare unused capacity and gathering costs against the [static pilot](results/kv_utilization.csv). Account for contiguous copies separately. The current gather uses standard tensor operations, without a paged attention kernel.

Build a local HTTP inference server that shares one language model across requests. Give each request private attention state and enforce a configurable limit on the combined KV storage. The goal is to explain when allowing more requests to start improves responsiveness and when it makes completion slower.

**Main question**

With a fixed cache budget, how much waiting comes from reserving too much space per request, and how much comes from strictly following arrival order?

## The experiment in one example

Assume 1,024 token slots. A running request reserves 768. The next request needs 512 and a later one needs 128. There are 256 slots free.

- Strict FIFO leaves both waiting until the first request finishes.
- A scheduler that allows a smaller request to pass can start the 128-token request now. Its first token may arrive sooner. The extra work can delay the running request, which in turn delays the 512-token request.
- If every request reserves 1,024 slots, neither policy can start a second request. That is a useful control.

Make this a deterministic demonstration with a visible timeline. Record arrival, admission, first token, completion and reserved bytes after each decision. Explain the expected order before running it.

## Machine, model and memory contract

Start on the Intel Core Ultra 9 288V laptop with approximately 32 GB of system memory. Use Ubuntu 24.04 under WSL 2, CPU PyTorch in FP32, Python, Transformers, pytest and a simple plotting library. Pin the environment and model revision once the first run works. Keep the model resident. Check WSL's available memory and time a small pilot before sizing long runs.

Use [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Its roughly 0.49 billion parameters require about 1.96 GB of FP32 weights before runtime overhead. Limit prompt plus requested output to 1,024 tokens. Count special tokens after formatting. Use a fixed prompt format and greedy decoding.

From the [model configuration](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json), head dimension is 896 / 14 = 64. Count two KV heads per layer. The model has 14 query heads.

    bytes per token = 2 (key and value) × 24 layers × 2 KV heads × 64 elements × 4 bytes
                    = 24,576 bytes = 24 KiB
    1,024 slots     = 24 MiB per full-length request

These are predictions to check against actual tensor shapes, storage and dtype. Use 24, 48 and 96 MiB as starting budgets. Artificially small budgets make memory pressure reproducible without exhausting the laptop.

**Budget invariant**

For static requests reserve before allocation. For block requests preallocate the pool once, then guarantee whole blocks for the maximum request length before assigning any. Filled bytes ≤ assigned bytes ≤ reserved bytes ≤ pool backing bytes ≤ budget. A free block can still be promised to an active request. Count actual backing allocations once, including unused capacity. Record peak process memory separately because weights, temporary tensors and allocator overhead also consume RAM.

Use one [Transformers static cache](https://huggingface.co/docs/transformers/en/kv_cache) per active request with a maximum length set by the policy. Verify that the pinned implementation honors that capacity and reuses storage during decode. If it rounds up, charge that capacity before admission. If it cannot support the contract, stop at this milestone and change the cache adapter. Document any temporary copies. Static caches can change masked attention work as well as storage, so profile both effects.

## What to build

| Component | Responsibility |
|---|---|
| Model runner | Load the existing model and tokenizer. Run prefill, choose the first token from the final prompt logits, then feed one new token per decode step with the correct attention mask and positions. |
| Request state | Keep ID, prompt IDs, output limit, generated IDs, cache handle, reservation, status and timestamps. A waiting request owns no KV tensors. |
| Cache manager | Predict capacity, reserve atomically, inspect storage and release exactly once on completion, cancellation or error. |
| Scheduler | Own the queue and active set. Admit at most one new prompt per round, then give each previously active request one decode step. Check arrivals between operations. |
| HTTP server | Accept overlapping generation requests, submit them to the shared worker and return each response to the right client. Report invalid requests and queue overflow. |
| Workload runner | Replay saved arrivals independently of completions. Record request events and resource use. Generate summary tables and plots from raw logs. |

One worker owns model execution and mutable cache state. Multiple requests can be active while model calls run serially. This provides interleaved service. Claim batching only after a single forward pass actually processes multiple requests. Use the command-line workload runner to isolate scheduling effects. Measure HTTP performance separately from the client so the report distinguishes runtime and server latency.

Queue requests that temporarily cannot fit. Reject invalid requests and those that can never fit up front. Set a bounded queue and report overflow explicitly. Do not discard active state to make room in version one.

## Comparisons that isolate the decisions

| Run | Cache reservation | Admission | What it tells you |
|---|---|---|---|
| A | Prompt length + output limit | One request at a time | Sequential baseline |
| B | Full 1,024 slots | FIFO | Cost of reserving the global maximum |
| C | Prompt length + output limit | FIFO | Compare with B for sizing and A for interleaving |
| D | Same as C | Bounded bypass | Compare with C for queue order |

In D, when the oldest request cannot fit, admit the earliest later request that fits. Allow at most two passes over that oldest request, then wait for it. Track the count on the waiting request. Report the longest wait and the latency of long prompts separately. Keep the worker, maximum active count (initially eight), attention backend and execution order identical across B–D. Run a small control with equal reservation lengths, where bypass should have no advantage.

## Build and learning plan

| Stage | Focused hours | Exit criterion and learning exercise |
|---|---:|---|
| 1. Build single-request generation | 8–14 | Implement uncached and cached greedy loops. Trace prompt IDs, logits and KV shapes through prefill and two decode steps. Match every generated token against independent greedy generation across varied prompts, one-token outputs and stopping cases. |
| 2. Enforce the limit | 10–16 | Predict bytes before running. Reconcile estimates with actual tensors. Exercise exact fit, one slot short, impossible requests and repeated release/reuse. |
| 3. Serve concurrent requests | 12–20 | Implement A–C. Replay overlapping arrivals, early completion, cancellation and a failed request. Verify surviving outputs against isolated runs and prove all reservations return to zero. |
| 3b. Expose the HTTP server | TBD | Send overlapping requests from separate clients. Check response routing, queue overflow and cleanup. Save a reproducible server demo. |
| 4. Test the scheduling idea | 8–14 | Implement D. Reproduce the three-request example and a long stream of short jobs. Check the bypass limit, progress and output isolation under pressure. |
| 5. Measure and explain | 14–24 | Run matched comparisons, profile a surprising case, and publish a reproducible report with a recommendation and its limitations. |

**Estimated runtime and evaluation effort** is 52–88 focused hours, plus the HTTP integration, unattended runs and any environment troubleshooting. Stages 1–3 give a working runtime. Stage 3b turns it into a local server.

### First work session

1. Record environment details. Load the model once in evaluation and inference mode. Fix greedy settings, stop IDs and output limit. Disable extra generation processors for a plain argmax comparison.
2. Use one short prompt. Before coding the loop, write down which token each forward pass predicts and what the cache contains. The last sampled token has not entered the cache until it is fed back.
3. Compare a full-prefix uncached loop, a cached loop and the library's greedy `generate()` reference. Save token IDs and the first divergent step if any. Expand the prompt set after this works. Defer scheduling and HTTP until the baseline passes.

## Measurement protocol

- Start with tokenized prompts of 96, 480 and 736 tokens and 32 generated tokens. This produces the 128, 512 and 768 slot reservations above. Include a separate boundary case of 992 + 32. Use identical saved inputs and output limits across runs. For fixed work, disable early stopping consistently in the timing experiment. Exercise normal EOS behavior separately.
- Warm up, then estimate sequential capacity on the mixed trace. Replay steady arrivals at about 70% of that rate and bursts of eight at the same average rate. Add an always-busy trace for throughput. A lightly loaded run mostly measures the arrival rate. Save planned arrival times so worker stalls count toward waiting.
- Pilot every configuration on a short trace. For the headline comparisons, aim for at least 200 requests per run and three repetitions if the pilot permits. Rotate run order, fix thread count and power mode, and report sample sizes and run-to-run spread. Label small tail samples as exploratory.
- Measure queue delay, time to first token and completion latency from scheduled arrival. Report p50/p95 and split by prompt length. Count successful requests and generated tokens per elapsed second through the last completion. Show rejections, failures and mismatches alongside throughput.
- Log peak reserved bytes, allocated KV bytes, filled slots, active count and peak process memory. Use a separate profiler run to attribute time to prefill, decode, cache setup and scheduling. Keep profiling overhead outside headline timings.
- Compare each output with its isolated greedy reference. Report mismatches, investigate the first differing token and check precision, masks and cache isolation. Never hide a failed run or average a correctness error away.

## Evidence to publish

1. A README with a one-command demo, the three-request timeline, environment details and a diagram of who owns each cache.
2. A small correctness suite with a recorded case count, pressure scenarios, budget assertions and cleanup checks.
3. A saved workload, raw per-request logs, repeatable plot commands and two figures showing latency by prompt length and throughput versus cache budget.
4. A short technical report explaining a prediction, a measured outcome, the cause supported by a trace, and when to choose each policy. Include absolute numbers and the baseline behind each percentage.

**Stretch decision**

If profiling shows that serial model calls dominate, try a true batched decode for compatible requests and account for any extra cache buffers. If unused reservations dominate, investigate incremental allocation and preemption with recomputation instead. Pick one. Compare with [vLLM on CPU](https://docs.vllm.ai/en/stable/getting_started/installation/cpu/) if the environment supports a fair comparison. Record unmatched settings and avoid attributing backend differences to the scheduler.

## Reading order

- [Hugging Face on caching](https://huggingface.co/docs/transformers/en/cache_explanation) explains the model state to inspect in stage 1.
- [Orca, OSDI 2022](https://www.usenix.org/conference/osdi22/presentation/yu) motivates scheduling at iteration boundaries. Distinguish the paper's batching from the single-worker experiment.
- [vLLM architecture](https://docs.vllm.ai/en/stable/design/arch_overview/) and [paged attention](https://docs.vllm.ai/en/stable/design/paged_attention/) provide context for later optimizations. This design uses contiguous per-request caches and standard model attention.
