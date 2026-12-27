# Memory-Bounded LLM Server

A single-worker inference runtime for [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). The experiment asks how much waiting comes from KV memory reservations and how much comes from request order.

**Current scope** — Local Python inference, a bounded FIFO queue and token-by-token request stepping. The tests interleave live requests under a fixed cache budget. Automatic interleaving, batching and HTTP serving are future work.

## Run the CPU demo

Tested on Ubuntu under WSL 2 with Python 3.12, CPU PyTorch 2.16.0 and Transformers 5.27.1. The first run downloads the model. The adapter depends on this Transformers cache interface.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==5.27.1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
python -m benchmarks.demo_block_cache
python -m unittest discover -s tests -v
```

The demo prints token IDs, occupied positions, assigned bytes, reservations and physical block IDs. It checks the output against greedy Transformers generation and releases the request. With a cached model, set `HF_HUB_OFFLINE=1` for offline runs.

## How it works

1. The [runner](engine/model_runner.py) processes the formatted prompt, then feeds back one token per decode step. The context limit is 1,024 positions including the requested output allowance.
2. The [manager](engine/block_cache.py) guarantees enough whole blocks for each admitted request. The [allocator](engine/block_allocator.py) assigns blocks only as the request grows.
3. [Block tables](engine/block_tables.py) preserve logical sequence order. The [pool](engine/kv_block_pool.py) stores keys and values across all 24 layers. A forward pass commits after all layers succeed. Interrupted appends roll back.
4. Decode gathers scattered blocks into contiguous tensors for standard attention. This adds copies. The persistent KV budget excludes temporary tensors, weights and Python metadata. There is no custom paged-attention kernel.

## Reproduce the measurements

| Command | Question | Data |
|---|---|---|
| `python -m benchmarks.benchmark_utilization` | How much static capacity is left unused at completion? | [Static observations and block estimates](results/kv_utilization.csv) |
| `python -m benchmarks.cache_overhead_pilot` | How long does a prepared, eight-token request take on each path? | [Paired CPU pilot](results/cache_overhead_pilot.csv) |
| `python -m unittest tests.test_generation.TestGeneration.test_shared_pool_pressure_and_reclamation -v` | Does a survivor stay correct while another request's blocks are reclaimed and reused? | [Pressure test](tests/test_generation.py) |

Run timing experiments without other workloads. Optional plot scripts require Matplotlib. See the [experiment log](EXPERIMENT_LOG.md) for results and limitations and the [project plan](PROJECT_PLAN.md) for upcoming comparisons.
