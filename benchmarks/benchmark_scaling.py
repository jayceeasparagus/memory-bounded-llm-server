from statistics import median
from time import perf_counter

import torch

from engine.model_runner import ModelRunner


def benchmark_case(runner, prompt, limit):

    length = runner.tokenize(prompt)["input_ids"].shape[1]

    expected = runner.generate_reference(prompt, limit)

    if len(expected) != limit:
        raise ValueError(
            "Reference stopped early. Choose another prompt."
        )

    methods = [
        ("uncached", runner.generate_uncached),
        ("cached", runner.generate_cached),
    ]

    times = {
        "uncached": [],
        "cached": [],
    }

    # Warmup
    for name, generate in methods:
        ids = generate(prompt, limit)

        assert ids == expected, name

    # Measured trials
    for trial in range(4):
        order = methods if trial % 2 == 0 else methods[::-1]

        for name, generate in order:
            start = perf_counter()

            ids = generate(prompt, limit)

            elapsed = perf_counter() - start

            assert ids == expected, name

            times[name].append(elapsed)

    uncached = median(times["uncached"])
    cached = median(times["cached"])

    speedup = uncached / cached

    print(f"\nInput Tokens: {length}")
    print(f"Output Tokens: {limit}")

    print(f"Uncached Latency: {uncached:.4f} s")
    print(f"Cached Latency: {cached:.4f} s")
    print(f"Speedup: {speedup:.2f}x")

    print(f"Raw Measurements: {times}")


if __name__ == "__main__":
    torch.set_num_threads(4)

    runner = ModelRunner()

    for repeats in (0, 30):

        prompt = (
            "The sky is blue. " * repeats
            + "Count from 1 to 100."
        )

        for limit in (1, 8):
            benchmark_case(runner, prompt, limit)