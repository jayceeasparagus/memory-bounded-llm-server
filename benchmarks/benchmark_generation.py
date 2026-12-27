from statistics import median
from time import perf_counter

import torch

from engine.model_runner import ModelRunner


def main():
    torch.set_num_threads(4)

    runner = ModelRunner()

    prompt = "What is the capital of France?"
    limit = 32

    expected = runner.generate_reference(prompt, limit)

    methods = [
        ("uncached", runner.generate_uncached),
        ("cached", runner.generate_cached),
    ]

    times = {
        "uncached": [],
        "cached": [],
    }

    print("\n===== Warmup =====")

    for name, generate in methods:
        ids = generate(prompt, limit)

        assert ids == expected, name

    print("Warmup complete.")

    print("\n===== Benchmark Trials =====")

    for trial in range(4):
        order = methods if trial % 2 == 0 else methods[::-1]

        for name, generate in order:
            start = perf_counter()

            ids = generate(prompt, limit)

            elapsed = perf_counter() - start

            assert ids == expected, name

            times[name].append(elapsed)

            print(
                f"Trial {trial + 1} | "
                f"{name:10} | "
                f"{len(ids)} tokens | "
                f"{elapsed:.4f} seconds"
            )

    print("\n===== Benchmark Results =====")

    for name, samples in times.items():
        seconds = median(samples)

        tokens_per_second = len(expected) / seconds

        print(f"\n{name.upper()}")
        print(f"Median latency: {seconds:.4f} seconds")
        print(f"Tokens/sec: {tokens_per_second:.2f}")

    speedup = (
        median(times["uncached"])
        / median(times["cached"])
    )

    print(f"\nKV Cache Speedup: {speedup:.2f}x")


if __name__ == "__main__":
    main()