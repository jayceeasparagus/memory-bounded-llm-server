import resource

import torch

from engine.kv_cache_calculator import KVCacheCalculator
from engine.model_runner import ModelRunner


MIB = 1024 ** 2


def storage_bytes(tensors):
    sizes = {}

    for tensor in tensors:
        storage = tensor.untyped_storage()

        sizes[storage.data_ptr()] = storage.nbytes()

    return sum(sizes.values())


@torch.inference_mode()
def inspect_prefill(runner, prompt):

    inputs = runner.tokenize(prompt)

    length = inputs["input_ids"].shape[1]
    calculator = KVCacheCalculator(runner.model.config, runner.model.dtype)
    predicted = calculator.bytes_for(length)

    outputs = runner.model(
        **inputs,
        use_cache=True,
    )

    tensors = []

    for layer in outputs.cache.layers:
        tensors.extend([
            layer.keys,
            layer.values,
        ])

    payload = sum(t.nbytes for t in tensors)

    allocated = storage_bytes(tensors)

    last = outputs.logits[:, -1, :]

    print("\n===== Prefill Memory =====")

    print("Tokens:", length)

    print("Predicted KV payload (KiB):", predicted / 1024)

    print("KV payload (KiB):", payload / 1024)

    print("KV storage (KiB):", allocated / 1024)

    print("Full logits (MiB):", outputs.logits.nbytes / MIB)

    print("Last row (MiB):", last.nbytes / MIB)

    print(
        "Last row storage (MiB):",
        storage_bytes([last]) / MIB,
    )

    assert payload == predicted, (payload, predicted)


if __name__ == "__main__":
    torch.set_num_threads(4)

    runner = ModelRunner()

    weights = storage_bytes(
        runner.model.parameters()
    )

    print("\n===== Model Memory =====")
    print("Weights (MiB):", weights / MIB)

    for repeats in (0, 30):

        prompt = (
            "The sky is blue. " * repeats
            + "Count from 1 to 100."
        )

        inspect_prefill(runner, prompt)

    peak = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss

    print("\n===== Process Memory =====")
    print("Peak process RSS (MiB):", peak / 1024)
