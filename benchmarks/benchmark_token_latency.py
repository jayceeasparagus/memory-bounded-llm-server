from statistics import median
from time import perf_counter

import torch

from engine.model_runner import ModelRunner


def measure(generate, prompt, expected):

    stamps = []

    def record_token(token_id):
        stamps.append(perf_counter())

    start = perf_counter()

    ids = generate(
        prompt,
        len(expected),
        on_token=record_token,
    )

    assert ids == expected
    assert len(stamps) == len(ids) >= 2

    ttft = stamps[0] - start

    tpot = (
        (stamps[-1] - stamps[0])
        / (len(stamps) - 1)
    )

    return 1000 * ttft, 1000 * tpot


if __name__ == "__main__":
    torch.set_num_threads(4)

    runner = ModelRunner()

    prompt = "Count from 1 to 100."

    expected = runner.generate_reference(prompt, 8)

    assert len(expected) == 8

    methods = [
        ("uncached", runner.generate_uncached),
        ("cached", runner.generate_cached),
    ]

    samples = {
        "uncached": [],
        "cached": [],
    }

    # Warmup
    for name, generate in methods:
        measure(generate, prompt, expected)

    # Measured trials
    for trial in range(4):

        order = methods if trial % 2 == 0 else methods[::-1]

        for name, generate in order:
            result = measure(generate, prompt, expected)

            samples[name].append(result)

            print(trial + 1, name, result)

    # Calculate median metrics
    for name, results in samples.items():

        first, later = zip(*results)

        print(
            f"{name}: "
            f"TTFT {median(first):.1f} ms, "
            f"TPOT {median(later):.1f} ms"
        )