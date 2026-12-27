# Inference server experiment log

Follow the [measurement protocol](PROJECT_PLAN.md#measurement-protocol) for comparable runs. Keep raw results for failed runs and regressions too.

## Phase 1 setup observations

- **1A — model initialization passed.** The user's WSL run of `python -m engine.model_runner` loaded `Qwen/Qwen2.5-0.5B-Instruct` on CPU in FP32 with training disabled. The configuration reports 24 layers, hidden size 896, 14 query heads, 2 KV heads and 151,936 vocabulary positions. Local Hugging Face main revision at inspection was `7ae557604adf67be50417f59c2c2f167def9a775`.
- **1B — standalone tokenizer check.** In the WSL `kv-lab` environment, “What is the capital of France?” encoded to 7 IDs without special tokens. Qwen's default chat template with one user message and `add_generation_prompt=True` produced 36 IDs including the system message and assistant prefix. Input IDs were int64. IDs and attention mask both had shape `[1, 36]`, with all positions valid. This check used the cached tokenizer independently of the runner.

- **1B — runner tokenization passed.** The user confirmed the corrected `ModelRunner.tokenize` works. The 1C check below also used that method.
- **1C — first forward pass, standalone WSL check.** Using the same prompt and CPU FP32 runner, called the model once under `torch.inference_mode()` with the input IDs, attention mask and `use_cache=False`. Logits had shape `[1, 36, 151936]` (21,878,784 bytes of FP32 values). The final position ranked ID 785 (`The`, 21.528) above 59604 (`Paris`, 18.730). Greedy selection returned `[[785]]`. The scores are raw logits. This check ran separately from the saved module's main block.

- **1C — saved runner and second-token trace.** Ran the saved main block with the same prompt. The penultimate position predicted ID 198 (newline), which was already the final input token. The final position predicted ID 785 (`The`). In a separate in-memory extension, appended 785 and a valid mask entry, then ran another uncached forward pass over 37 positions. The new final position predicted ID 6722 (` capital`, including the leading space). Combined output was `The capital`. This trace covers 36 + 37 = 73 input positions processed across two calls.

### 1D — uncached greedy loop

Ran the proposed method in WSL on CPU in FP32, then reproduced the same output with the saved `ModelRunner.generate_uncached` during the 1E check. For “What is the capital of France?” the chat template produced 36 input positions. With a 32-token output limit and a raw argmax at each step, the loop produced the following IDs.

```text
[785, 6722, 315, 9625, 374, 12095, 13, 151645]
```

The response decoded to “The capital of France is Paris.” The eighth ID was a stop token. The eight full-prefix calls processed 36 through 43 positions, totaling 316 by calculation. This is a count of input positions, not a timing result. Output limits 0 and 1 returned `[]` and `[785]`. A limit of -1 and a total request of 1,025 positions both raised the intended validation error.

### 1E — first dynamic cache trace, in-memory trial

Used the same prompt and output limit, CPU FP32, four PyTorch threads and the local Qwen runner. The saved uncached method and a separate in-memory cached method agreed on all eight IDs including EOS for this one prompt. The cached method used `cache=cache`, `use_cache=True` and `outputs.cache`. After prefill it passed only the latest predicted ID and extended the mask by one per step.

| Call | Input positions | Mask length | Cached positions after call | Live KV storage (KiB) | Predicted ID |
|---:|---:|---:|---:|---:|---:|
| 1 | 36 | 36 | 36 | 864 | 785 |
| 2 | 1 | 37 | 37 | 888 | 6722 |
| 3 | 1 | 38 | 38 | 912 | 315 |
| 4 | 1 | 39 | 39 | 936 | 9625 |
| 5 | 1 | 40 | 40 | 960 | 374 |
| 6 | 1 | 41 | 41 | 984 | 12095 |
| 7 | 1 | 42 | 42 | 1008 | 13 |
| 8 | 1 | 43 | 43 | 1032 | 151645 |

Summed unique backing storage by data pointer across the layer key and value tensors after each call. The sum matched the tensor payload and grew by 24 KiB per position. These snapshots exclude transient allocations during cache growth. The cached loop processed 43 input positions against 316 uncached.

### 1E — 100-position FP32 prefill

Encoded `' hello' * 100` without special tokens or chat formatting and checked the input shape was `[1, 100]`. One cached forward pass on CPU produced 24 cache layers. The first key tensor had shape `[1, 2, 100, 64]` and occupied 51,200 bytes. Summing the key and value payloads across all layers and independently summing unique backing storage both gave 2,457,600 bytes (2,400 KiB).

### 1F — first reference comparison

Ran both saved methods and an in-memory Hugging Face reference check for “What is the capital of France?” under WSL CPU FP32 with four PyTorch threads. Used the same 36-token formatted prompt and a 32-token limit. Reference settings were `do_sample=False`, `num_beams=1`, `repetition_penalty=1.0` and `temperature=top_p=top_k=None`. Removed the 36 prompt IDs from the reference's 44 IDs. Both methods matched the eight reference IDs shown in 1D, including EOS (1/1 prompt). The saved cached method ended at 43 positions and 1,032 KiB. Broader correctness testing and performance measurements remain open.

### 1F — five generation cases with the saved runner

Ran an in-memory Python `unittest` check using the three saved methods in WSL, CPU FP32, four PyTorch threads and the same local model. Both custom loops matched the expected list in all five cases. The four positive limits covered 21 generated positions per loop, including two EOS tokens. At zero, the reference wrapper returns an empty list without calling Hugging Face generation. That case checks the wrapper contract. Elapsed test time includes setup and diagnostics and is unsuitable for benchmarking.

| Prompt | Formatted length | Output limit | Expected IDs |
|---|---:|---:|---|
| What is the capital of France? | 36 | 32 | 785, 6722, 315, 9625, 374, 12095, 13, 151645 |
| What is 2 + 2? | 37 | 1 | 17 |
| Count from 1 to 100. | 39 | 6 | 39814, 11, 1588, 594, 264, 1140 |
| `'The sky is blue. ' * 30 + 'What color is the sky?'` | 185 | 12 | 785, 12884, 374, 6303, 13, 151645 |
| Hello | 30 | 0 | Empty |

The saved suite also passed via `HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m unittest tests.test_generation -v` in WSL. It contains one test method with five subtests.

### 1G — single-prompt CPU pilot

Ran the proposed benchmark in memory against the saved runner in WSL, Qwen2.5-0.5B-Instruct, CPU FP32, `torch.set_num_threads(4)`, model resident. Prompt “What is the capital of France?” had 36 formatted tokens. Both loops returned the eight IDs in 1D including EOS with a limit of 32. Checked all outputs against one untimed reference generation. Warmed each loop once. Timed each method call with `perf_counter`, including tokenization, prefill, generation and returning IDs. Loading, reference generation, checks, printing and text decoding were outside the timer.

| Trial | First method | Uncached seconds | Cached seconds |
|---:|---|---:|---:|
| 1 | Uncached | 1.392171 | 0.419294 |
| 2 | Cached | 1.339706 | 0.426066 |
| 3 | Uncached | 1.567378 | 0.418029 |
| 4 | Cached | 1.609688 | 0.527314 |

Median call duration fell from 1.479774 s to 0.422680 s, a 3.50× speedup for this prompt. Eight IDs divided by median call duration gives 5.41 and 18.93 tokens/s, respectively. All eight timed calls matched the reference. Four trials on one short prompt do not establish tail latency, steady-state decode rate or multi-request server throughput.

### 1G.2 — prompt and output length pilot

Ran the proposed scaling benchmark in memory against the saved methods. Used WSL CPU FP32, four PyTorch threads, one resident model and the 1G timing boundaries. For each case, computed an untimed reference, required the specified output count, warmed each method once, then alternated which method ran first over four trials. All 32 timed calls matched the corresponding reference IDs. Prompt construction was `'The sky is blue. ' * repeats + 'Count from 1 to 100.'` for 0 and 30 repeats. Token counts include the chat template.

| Input | Output | Uncached seconds in trial order | Cached seconds in trial order | Median speedup |
|---:|---:|---|---|---:|
| 39 | 1 | 0.199838, 0.186021, 0.201017, 0.166637 | 0.186339, 0.188075, 0.185795, 0.160587 | 1.04× |
| 39 | 8 | 1.761082, 1.996748, 2.137493, 2.011728 | 0.435783, 0.470074, 0.511564, 0.546119 | 4.08× |
| 189 | 1 | 0.882193, 0.797860, 0.751907, 0.949434 | 0.923109, 0.931343, 0.928830, 0.829453 | 0.91× |
| 189 | 8 | 6.629086, 7.043939, 7.589032, 6.316080 | 1.277565, 1.292952, 1.083364, 1.166726 | 5.59× |

Reference IDs for 8 outputs were `[39814, 11, 1588, 594, 264, 1140, 315, 5109]` and `[16, 13, 576, 12884, 374, 6303, 624, 17]` in order of increasing input length. One-output cases returned the first ID only.

Generating one token gives no opportunity to reuse cached keys or values. The one-token time ranges overlap for each prompt. Both eight-token cases had lower cached medians. These are exploratory comparisons within a prompt. The prompts differed in content and generated IDs, and the conditions ran in a fixed order. A larger sample is needed to characterize scaling and variability.

### 1G.3 — first token and subsequent tokens, CPU pilot

Tried the proposed optional token callback in memory with both saved loops. WSL CPU FP32, four PyTorch threads, model resident, one warmup per method and four alternating trials each. Used 39 formatted input tokens for “Count from 1 to 100.” and the eight reference IDs from 1G.2. All eight timed calls matched. The timer started before tokenization. Each ID was timestamped immediately after appending it to the generated list, before the EOS check. TTFT includes tokenization and prefill through first ID selection. TPOT is the mean of the seven gaps between IDs within a request.

| Trial | First method | Uncached TTFT (ms) | Cached TTFT (ms) | Uncached TPOT (ms) | Cached TPOT (ms) |
|---:|---|---:|---:|---:|---:|
| 1 | Uncached | 213.346 | 308.020 | 214.319 | 135.431 |
| 2 | Cached | 198.522 | 408.029 | 250.766 | 43.748 |
| 3 | Uncached | 482.313 | 313.465 | 337.187 | 51.700 |
| 4 | Cached | 200.281 | 313.277 | 223.894 | 50.524 |
| Median | | 206.8 | 313.4 | 237.3 | 51.1 |

On this prompt the ratio of median TPOTs was 4.64× in favor of caching. Cached TTFT was higher in this run. With four variable trials, the cause and repeatability of that difference remain open. These are local engine measurements. Queueing, network transport and text rendering are excluded.

The saved timing benchmark and both callback sites were inspected. The saved five-case correctness suite passed after the callback change with callbacks omitted, using the 1F command.

### 1G.4 — CPU prefill memory inspection

Ran an in-memory prefill probe with the saved runner in WSL, CPU FP32, four PyTorch threads, the two 1G.2 prompts in short-to-long order and cache enabled. Each forward ran inside a function so the first output went out of scope before the second call. Counted distinct live CPU storage by starting address within each group. Model parameter storage was 1,884.59 MiB. The Linux process lifetime peak RSS was 3,256.01 MiB including initialization and both prefills.

| Positions | KV payload (KiB) | KV backing storage (KiB) | Full logits (MiB) | Last row payload (MiB) | Last row backing storage (MiB) |
|---:|---:|---:|---:|---:|---:|
| 39 | 936 | 936 | 22.604 | 0.580 | 22.604 |
| 189 | 4,536 | 4,536 | 109.542 | 0.580 | 109.542 |

Both KV payloads matched 24 KiB per token. The last row is a view and shares the full logits storage. Do not add those columns. These CPU storage snapshots do not measure allocator overhead or peak transient workspace. Peak RSS is a process-wide high-water mark and cannot be attributed to a particular request.

Re-ran the saved `python -m benchmarks.benchmark_memory` in WSL with the locally cached model. Both FP32 payload assertions passed. Weights and tensor sizes matched the first probe. Process peak RSS was 3,255.45 MiB in the repeat run.

### 1G.5 — scaling pilot figure

Exported the recorded 1G.2 trials to [CSV](results/scaling_pilot.csv). Each of the 16 rows pairs two method times in seconds at the same input length, output length and trial number. The [figure](results/scaling_pilot.png) divides the uncached median by the cached median within each workload. The 1× line marks equal latency. Times are rounded to the six decimals recorded in the 1G.2 log. The plotting code below uses WSL system Python with Matplotlib, independently of the model environment.

<details>
<summary>Recreate the figure from the project root</summary>

```bash
MPLBACKEND=Agg /usr/bin/python3 - <<'PY'
import csv
from collections import defaultdict
from statistics import median

import matplotlib.pyplot as plt

groups = defaultdict(list)
with open('results/scaling_pilot.csv', newline='') as file:
    for row in csv.DictReader(file):
        key = (int(row['input_tokens']), int(row['output_tokens']))
        groups[key].append((float(row['uncached_s']), float(row['cached_s'])))

labels, speeds = [], []
for (inputs, outputs), pairs in sorted(groups.items()):
    uncached, cached = zip(*pairs)
    labels.append(f'{inputs} in / {outputs} out')
    speeds.append(median(uncached) / median(cached))

fig, ax = plt.subplots(figsize=(8, 3.7))
colors = ['#06766e' if s >= 1 else '#bc501f' for s in speeds]
bars = ax.barh(labels, speeds, color=colors, height=0.56)
ax.invert_yaxis()
ax.axvline(1, color='#39475a', linestyle='--', linewidth=1, zorder=0)
ax.bar_label(bars, labels=[f'{s:.2f}×' for s in speeds], padding=12)
ax.set_xlim(0, max(speeds) * 1.19)
ax.set_xlabel('Median uncached time / median cached time    (1× = equal)')
ax.set_title('KV cache speedup by token count', loc='left', weight='bold', pad=12)
ax.spines[['top', 'right', 'left']].set_visible(False)
ax.tick_params(axis='y', length=0, pad=9)
fig.text(0.03, 0.03, 'Qwen2.5-0.5B-Instruct   /   CPU FP32   /   4 threads   /   4 trials per method and workload', fontsize=9)
fig.tight_layout(rect=(0, 0.08, 1, 1))
fig.savefig('results/scaling_pilot.png', dpi=160)
PY
```

</details>

## Phase 2A — KV capacity calculator, in-memory trial

Used the saved Qwen runner in WSL with four PyTorch threads. With FP32 keys and values, the configuration predicted 2 × 24 layers × 2 KV heads × 64 values × 4 bytes = 24,576 bytes per position. The model's downloaded config lists BF16, but the loaded runner and the cache tensors in these calls both used FP32.

| Formatted positions (1G.2 prompts) | Calculated KV bytes | Observed KV tensor payload in bytes |
|---:|---:|---:|
| 39 | 958,464 | 958,464 |
| 189 | 4,644,864 | 4,644,864 |

48 MiB held 2,048 whole positions by calculation. Reducing the budget by one byte gave 2,047. Both conversions returned zero for zero and rejected negative inputs. This verifies the calculator for these cases. Allocation and budget enforcement are separate milestones.

### 2A integration and 2B reservation checks

The saved memory benchmark now predicts bytes from the model configuration and loaded dtype before prefill. In WSL, `python -m benchmarks.benchmark_memory` matched the actual FP32 KV payload and backing storage at 39 positions (936 KiB) and 189 positions (4,536 KiB).

Ran `HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m unittest discover -s tests -v` inside kv-lab. All six test methods passed, including five reservation tests and the generation test with its five subcases. The reservation checks use a small Qwen configuration fixture. FP16 is an accounting check only.

| Event with a 48 MiB budget | Reserved MiB | Free MiB |
|---|---:|---:|
| Reserve A (1,024), B (512), C (256) | 42 | 6 |
| D (512) cannot fit | 42 | 6 |
| Release A | 18 | 30 |
| Retry D successfully | 30 | 18 |
| Release B, C and D | 0 | 48 |

The single worker tracks promised capacity per request. The manager is not yet connected to inference, so these tests establish reservation accounting only. The next integration must release each reservation on completion, cancellation or error.

### 2C — single-worker request lifecycle

Ran `HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m unittest discover -s tests -v` in WSL kv-lab. All 10 methods passed, including four new lifecycle checks using the saved runner.

- Held one position in a 68-position budget. The 36 + 32 request waited without taking capacity. After release it ran, matched reference output, stopped early and returned all capacity.
- Cancelled a running request from its second token callback. Both IDs matched the reference prefix. Repeated cancellation was harmless.
- Raised a simulated output error after the first token. The request retained one ID, recorded the failure, returned its reservation and propagated the exception.
- Cancelled before admission and completed a zero-output request under a zero budget.

The new request path uses dynamic KV tensors and logical reservations. The worker retries waiting requests explicitly. Physical capacity enforcement and automatic scheduling remain future milestones. Creation timestamps start after prompt tokenization.

### 2D — physical KV storage for managed requests

Ran `HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m unittest discover -s tests -v` in WSL kv-lab with the local FP32 Qwen model. All 13 test methods passed. The managed path now creates a Transformers StaticCache after admission. The independent dynamic baseline stays available for comparisons.

For the 36-token France prompt with 32 allowed outputs, 68 positions cost 1,632 KiB. The hook before each model call observed the same 48 distinct K/V storage addresses and capacities. The cache started empty and held 36 through 43 valid positions after successive calls. The eighth prediction was EOS. At that point 1,032 KiB was filled and 600 KiB was unused (63.24% utilization). Weak references confirmed the original K/V tensors were gone after normal completion. This does not imply a drop in process RSS.

The managed path matched the reference in all five generation cases, including the zero-output shortcut. Separate 32- and 64-position allocations had disjoint storage and together filled a 96-position budget. Waiting requests acquired no storage. Cancellation, callback failure and a mismatched byte estimate all returned manager accounting to zero. The budget counts persistent K/V tensors only. These single-worker checks do not establish concurrent serving performance or quantify transient memory.

## Phase 2E — bounded FIFO under KV pressure

WSL CPU, Qwen2.5-0.5B-Instruct FP32. Reproduce from the project root in kv-lab with `HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m unittest discover -s tests -v`.

All 16 tests passed in 22.499 s including three new queue tests. Suite duration is not serving latency.

- With a 68-position budget (1,632 KiB), one live 24 KiB cache left 67 positions free. The 68-position France request blocked the smaller Hello request despite room for Hello. Neither started. After releasing the blocker, both finished in order and matched isolated greedy token IDs (2/2). At token callbacks allocated bytes equaled reserved bytes within budget. Both counters returned to zero after each request.
- A one-entry queue distinguished an impossible request from overflow, handled zero output immediately and reused a cancelled waiting slot. A separate simulated stream failure left the next arrival runnable.
- This is serial service with a controlled blocker. It demonstrates head-of-line blocking and cleanup. It does not quantify latency or throughput under concurrent decoding.

## Phase 2F — repeated pressure and error recovery

Same WSL CPU setup and command as Phase 2E. All 19 tests passed in 27.944 seconds on the final run. This is test duration only.

- Seed 42 generated 10,000 reservation and release attempts against 2,048 positions plus 17 bytes. An independent position ledger matched the byte counters after every operation. No model tensors were allocated in this test.
- Twelve FIFO cycles started one position short. After releasing the blocker, 24 serial Qwen requests ran with a three-token limit across two prompts. All 16 completions matched isolated reference IDs. Four cancellations and four injected stream failures preserved the first reference token. All 12 follow-up requests completed. At each token callback, allocated bytes stayed within reservations and budget. After each request both counters were zero and all 48 tracked KV tensor objects had expired.
- A separate decode hook raised after one emitted token. Keeping the exception alive retained 48/48 KV tensor objects despite zero counters. Clearing frame locals and forcing garbage collection still left 48. Saving the worker traceback as text and detaching its frames left 0/48 alive without forced collection. A fresh retry matched the reference. Worker frame locals are no longer available for postmortem inspection.
- Weak references measure Python tensor lifetime. These checks do not establish process RSS recovery, concurrent execution, or performance improvements.

## Phase 2G — final static KV utilization pilot

Run from the project root in WSL with kv-lab active and the cached model.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m benchmarks.benchmark_utilization
MPLBACKEND=Agg /usr/bin/python3 -m benchmarks.plot_utilization
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m unittest discover -s tests -v
```

[Per-request CSV](results/kv_utilization.csv) · [Plot](results/kv_utilization.png)

Qwen2.5-0.5B-Instruct, CPU FP32, 24 KiB/position, 24 MiB managed budget. Three prompts × limits of 8, 32 and 64, one serial greedy run each with normal EOS. All 9 outputs matched the isolated reference. All 21 tests passed. At each token callback the manager reported the expected filled length and backing bytes equal to reservations within budget. Both byte counters returned to zero after each request.

Use the last callback before each release. Divide 917 filled positions by summed capacity, weighting each position equally. These sums across runs are neither peak simultaneous storage nor time averages.

| Policy | Capacity in positions | Unused | Utilization |
|---|---:|---:|---:|
| Static, measured | 1,092 | 175 | 83.97% |
| 4 per block, estimate | 932 | 15 | 98.39% |
| 8 per block, estimate | 944 | 27 | 97.14% |
| 16 per block, estimate | 960 | 43 | 95.52% |
| 32 per block, estimate | 1,056 | 139 | 86.84% |

Static unused positions include one final predicted token per request plus any ungenerated output allowance. Incremental estimates round each filled length up to a whole block. At 64 output tokens allowed, Capital goes from 100 static positions to 48 estimated with 16-token blocks, while Count goes from 103 to 112. Compare both workloads in Phase 3. Estimates exclude free pool storage, future growth guarantees, metadata and gather buffers. No block allocator ran and no speed or process memory improvement was measured.

## Phase 3A — physical KV block pool

In WSL with kv-lab active, run `HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m engine.kv_block_pool`. The standalone demo reads the cached Qwen2.5-0.5B-Instruct config and allocates CPU FP32 storage without loading weights.

| Observation | Result |
|---|---:|
| Budget and measured backing storage | 50,331,648 bytes (48 MiB) |
| Whole blocks × positions | 128 × 16 = 2,048 |
| Predicted bytes per block and observed address stride | 393,216 bytes |
| Unusable budget remainder | 0 bytes |

The tensor axes are [block, layer, K or V, KV head, position, head dimension] with shape [128, 24, 2, 2, 16, 64]. Each K or V view has shape [2, 16, 64]. Four new tests checked capacity boundaries, invalid indices, dtype and block size, and isolated writes within shared storage. The Phase 2G unittest command passed 25/25 in 40.877 seconds. This is suite duration. Generation still uses the static baseline. Pool storage measurements do not establish RSS, inference speed, or utilization gains.

## Phase 3B — free-list allocation and reuse

Reproduce in WSL with kv-lab active using the Phase 2G unittest command. All 30 tests passed in 39.206 seconds, including five new allocator tests. Suite duration does not measure inference latency.

- A seed-42 trace exercised 10,000 allocation attempts and releases across 32 blocks and three owner IDs. Free counts and all owner entries agreed with an independent ledger after every operation. The final allocation recovered all 32 unique IDs.
- An eight-block test rejected a four-block claim with only three free. After release the next successful four-block claim returned (5, 6, 7, 0). Invalid releases, including double frees and wrong owners, preserved existing assignments.
- A two-block FP32 tensor pool with a 17-byte budget remainder reused the released block's address. Writing through the new view preserved the neighboring key values. After release, assigned storage was zero and all 786,432 backing bytes remained reusable.
- The single worker validates ownership when freeing. Raw tensor views remain writable and freed data is not erased. The integration must prevent stale access and read only valid positions. No Qwen generation used the pool in this phase.

## Phase 3C — ordered request block tables

Run `HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m unittest discover -s tests -v` in WSL with kv-lab active. All 35 tests passed in 30.272 seconds including five new block-table tests. This measures test duration only.

- Four physical blocks of 16 positions each. A simulated 36-position prefill held three blocks through position count 48. Appending position 49 claimed the fourth. A separate reuse test retained logical order (0, 2, 3, 1).
- With 15 committed positions and one free block, a request for 18 more positions needed two additional blocks. Admission failed without changing the prefix or consuming the remaining block. After the competing request released its storage, retry produced (0, 3, 1).
- Abort preserved committed metadata both within a block and across a boundary. Releasing a pending request returned its blocks. These tests simulate writes with begin/commit calls. Actual tensor writes, valid-range checks during reads and Qwen integration are still pending. The table layer must control allocations for its requests to keep mappings consistent.

## Phase 3D — KV tensor writes and ordered reads

Run `HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m unittest discover -s tests -v` in WSL with kv-lab active. All 40 tests passed in 47.364 seconds (suite duration).

- The Qwen FP32 round trip used the France prompt and a 64-position pool with 16-position blocks. Copy the 36-position prefill from the model's cache, then append only the new position after one decode step. After each commit, compare each gathered K and V with the entire corresponding reference tensor. All 96 comparisons (24 layers × 2 tensors × 2 snapshots) passed exact equality and contiguity checks. Release returned assigned bytes to zero.
- Synthetic cases tested scattered blocks (0, 2, 3), an append spanning three blocks, isolation of a neighboring request, invalid inputs, incomplete writes, abort and retry. Reusing a block with stale values outside its new valid length returned only the new prefix.
- Gathering copies the committed prefix into separate tensors for one layer. Calculated FP32 payload at 37 positions is 2 × 2 × 37 × 64 × 4 = 37,888 bytes (37 KiB) outside persistent pool storage. This excludes allocator overhead. The model still computed attention using its own cache. No end-to-end custom cache speed or memory improvement established.

## Phase 3E — Qwen generates through the block cache

WSL kv-lab, CPU FP32, cached Qwen2.5-0.5B-Instruct. Reproduce with the following commands.

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m benchmarks.demo_block_cache
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m unittest discover -s tests -v
```

All 43 tests passed (71.103 seconds, demo overlapped the suite, no performance inference). Block generation matched reference IDs for the five existing greedy cases including zero output, plus 17 counting tokens with eight-position blocks wrapping from (1, 2, 3, 4, 5) to (1, 2, 3, 4, 5, 6, 0). A forced failure after layer 12 rolled capacity from 40 back to 36 positions, preserved layer 0 and allowed a reference-matching retry. Queue tests covered rounded rejection and cancellation.

France demo, 36 prompt tokens, limit 32. IDs 785, 6722, 315, 9625, 374, 12095, 13, 151645 matched the reference. Filled positions increased from 36 to 43. Blocks (0, 1, 2) held 48 positions (1,152 KiB assigned). Worst-case 68 positions rounded to 80 (1,920 KiB reserved, equal to the entire five-block pool). After release, all five were free and reservations were zero. The static pilot assigned 1,632 KiB for that case. Fewer blocks assigned did not increase admission capacity under this guarantee.

Prefill returns the incoming tensors after storing them. Decode gathers each layer's committed prefix plus its just-written tail into temporary contiguous K/V. The pool budget excludes those temporary copies. This run checks correctness, not throughput, total RAM savings or concurrent service.

## Phase 3F — shared-pool pressure and reclamation

The full Phase 3E unittest command passed 45/45 tests in 69.652 seconds. The test duration is separate from the latency pilot.

The shared-pool test manually interleaved two live Qwen requests on one worker. The pool held 21 four-position blocks (2,016 KiB). Initial reservations consumed all admission capacity even though two blocks were still unassigned. A third request waited. After both live requests grew, all 21 blocks were assigned.

Three rounds exercised completion, cancellation and a forced layer-12 exception. In each round the replacement occupied exactly the ten released blocks. The surviving counter and replacement both matched their isolated greedy references. The interrupted requests preserved both emitted IDs. Each round ended with all 21 blocks free and zero reserved or assigned bytes. A separate early-close test returned all capacity after one output token. No automatic scheduling or parallel model execution was involved.

### Static versus block timing pilot

Run `HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m benchmarks.cache_overhead_pilot`. [Raw paired measurements](results/cache_overhead_pilot.csv). The pilot ran before the request iterator refactor. CPU FP32, 512-position budget, 16-position blocks, one warmup per path and prompt, four timed pairs with alternating order. Each prepared request generated eight tokens matching the reference. Timing includes cache setup for each request through release, excludes tokenizer, model loading and initial pool allocation. Post-first-token time per token is the median of (elapsed − TTFT) / 7, including cleanup.

| Prompt tokens | Static median ms | Block median ms | Static post-first ms/token | Block post-first ms/token |
|---:|---:|---:|---:|---:|
| 39 | 748.5 | 1,114.2 | 61.8 | 108.1 |
| 189 | 2,114.6 | 1,818.6 | 55.9 | 75.0 |

Both post-first medians were higher with blocks. Total request times moved in opposite directions and varied substantially across repetitions. This small pilot does not isolate gathering costs or predict concurrent throughput. Repeat with the final worker and a larger workload in Phase 3G.

## First experiment — single-request greedy decoding

**Question** — Does reusing Qwen's KV cache preserve every generated token, and how does it change decode time as the prompt grows?

1. Start with one short prompt. Save its input IDs and the output IDs from uncached decoding, cached decoding and the greedy library reference. Record the first differing position and token IDs for each mismatch.
2. Expand to several prompts, one-token outputs and normal stopping. Record exact matches out of total cases for each loop.
3. For timing, warm up the resident model and use the same saved prompts and fixed output lengths for both loops. Record time to first token separately from decode time. For a single request with more than one output token, mean time per subsequent token is (last token time − first token time) / (output count − 1).

## Run entry template

Copy this section for each experiment. Link the raw files so a reader can reproduce the result.

| Field | Record |
|---|---|
| Run identity | Date, run ID, code revision, command and raw result paths |
| Question | Prediction, baseline and the one change being compared |
| Environment | Hardware, thread count, software versions, model revision, dtype and attention backend |
| Workload | Saved prompts or trace, output limits, stopping rules, warmups, repetitions and timing boundaries |
| Correctness | Cases matched / attempted, first divergence, failures and rejections |
| Performance | Absolute baseline and variant values with units, sample counts and spread |
| Interpretation | What improved, what got worse, limits of the evidence and next decision |

## Evidence to collect as features land

| Milestone | Save |
|---|---|
| Generation | Token comparisons and cached versus uncached timings by prompt length |
| Memory limit | Budget, peak reserved and allocated KV bytes, filled slots, peak process memory, budget violations and storage remaining after cleanup |
| Concurrent serving | Per-request arrival, admission, first token, completion and status. Keep client HTTP timings separate from internal timestamps. |
| Scheduling | Policy, workload, queue waits, bypass counts, longest wait, p50/p95 latency by prompt length, successful requests/s and generated tokens/s |

For each résumé claim, link the supporting runs and keep the baseline, absolute values, workload, hardware, memory budget and correctness results together.
