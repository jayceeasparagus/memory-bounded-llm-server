"""Measure final live static KV capacity and estimate incremental block demand."""
import csv
from pathlib import Path

import torch

from engine.kv_cache_calculator import KVCacheCalculator
from engine.kv_cache_manager import KVCacheManager
from engine.model_runner import ModelRunner
from engine.request import RequestState


PROMPTS = {
    "Capital": "What is the capital of France?",
    "Count": "Count from 1 to 100.",
    "Long context": "The sky is blue. " * 30 + "What color is the sky?",
}
LIMITS = (8, 32, 64)
BLOCKS = (4, 8, 16, 32)


def rounded_slots(filled, block):
    """Only whole blocks can be assigned to a request."""
    return ((filled + block - 1) // block) * block


def measure(runner, manager, name, prompt, limit):
    req = runner.prepare_request(prompt, limit)
    calc = manager.calculator
    snapshots = []

    def observe(token_id):
        # Capture before the runner releases storage, including the last token.
        reserved = manager.reserved_bytes
        allocated = manager.allocated_bytes
        filled = manager.filled_positions
        if not (reserved == allocated == calc.bytes_for(req.positions) <= manager.budget_bytes):
            raise AssertionError("Unexpected static KV capacity")
        if filled != len(req.prompt_ids) + len(req.generated_ids) - 1:
            raise AssertionError("Unexpected cache length")
        snapshots.append((reserved, allocated, filled))

    if runner.run_request(req, manager, observe) != RequestState.COMPLETED:
        raise RuntimeError(req.error or req.state.value)
    if manager.allocated_bytes or manager.reserved_bytes:
        raise AssertionError("KV storage or reservation still owned after completion")
    if req.generated_ids != runner.generate_reference(prompt, limit):
        raise AssertionError(f"Reference mismatch for {name} at limit {limit}")

    reserved, allocated, filled = snapshots[-1]
    used = calc.bytes_for(filled)
    row = dict(
        workload=name, prompt=prompt, prompt_tokens=len(req.prompt_ids),
        max_new_tokens=limit, generated_tokens=len(req.generated_ids),
        reserved_bytes=reserved, allocated_bytes=allocated, filled_positions=filled,
        filled_bytes=used, unused_bytes=allocated - used,
        utilization_pct=round(100 * used / allocated, 3),
        bytes_per_position=calc.bytes_per_token, reference_match=True,
    )
    for block in BLOCKS:
        slots = rounded_slots(filled, block)
        row[f"estimated_b{block}_bytes"] = calc.bytes_for(slots)
        row[f"estimated_b{block}_unused_positions"] = slots - filled
    return row


def main():
    torch.set_num_threads(4)
    runner = ModelRunner()
    calc = KVCacheCalculator(runner.model.config, runner.model.dtype)
    manager = KVCacheManager(calc, 24 * 1024 ** 2)
    rows = []
    for name, prompt in PROMPTS.items():
        for limit in LIMITS:
            row = measure(runner, manager, name, prompt, limit)
            rows.append(row)
            print(name, limit, row["filled_positions"], row["utilization_pct"], flush=True)

    path = Path("results/kv_utilization.csv")
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    filled = sum(r["filled_bytes"] for r in rows)
    for key in ["allocated_bytes"] + [f"estimated_b{b}_bytes" for b in BLOCKS]:
        total = sum(r[key] for r in rows)
        print(f"{key}: {total // calc.bytes_per_token} slots, {100 * filled / total:.2f}% filled")


if __name__ == "__main__":
    main()
