"""Paired CPU pilot. Time prepared requests through release, without other workers."""
import csv
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from engine.block_cache import BlockCacheManager
from engine.kv_cache_calculator import KVCacheCalculator
from engine.kv_cache_manager import KVCacheManager
from engine.model_runner import ModelRunner
from engine.request import RequestState


def main():
    torch.set_num_threads(4)
    runner = ModelRunner()
    calc = KVCacheCalculator(runner.model.config, runner.model.dtype)
    budget = calc.bytes_for(512)
    managers = {"static": KVCacheManager(calc, budget),
                "blocks": BlockCacheManager(runner.model, budget, block_size=16)}
    rows = []
    for repeats in (0, 30):
        prompt = "The sky is blue. " * repeats + "Count from 1 to 100."
        expected = runner.generate_reference(prompt, 8)
        if len(expected) != 8:
            raise RuntimeError("Expected eight tokens for the fixed-work comparison")
        times = {name: [] for name in managers}
        for pair in range(5):  # first pair warms both paths
            order = list(managers)
            if pair % 2:
                order.reverse()
            for name in order:
                req = runner.prepare_request(prompt, 8)
                start = perf_counter()
                state = runner.run_request(req, managers[name])
                end = perf_counter()
                if state != RequestState.COMPLETED or req.generated_ids != expected:
                    raise AssertionError(f"Incorrect {name} output")
                if pair:
                    elapsed = (end - start) * 1000
                    times[name].append(elapsed)
                    rows.append(dict(prompt_tokens=len(req.prompt_ids), output_tokens=8,
                                     pair=pair, cache=name, elapsed_ms=elapsed,
                                     ttft_ms=(req.first_token_at - start) * 1000))
        a, b = (median(t) for t in times.values())
        print(f"{len(req.prompt_ids)} positions: static {a:.1f} ms, blocks {b:.1f} ms, "
              f"change {100 * (b / a - 1):+.1f}%", flush=True)
    path = Path("results/cache_overhead_pilot.csv")
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
