import torch


class KVCacheCalculator:

    def __init__(self, config, cache_dtype: torch.dtype):

        layers = config.num_hidden_layers

        kv_heads = config.num_key_value_heads

        head_dim = (
            config.hidden_size
            // config.num_attention_heads
        )

        bytes_per_value = torch.empty(
            (),
            dtype=cache_dtype,
        ).element_size()

        self.bytes_per_token = (
            2
            * layers
            * kv_heads
            * head_dim
            * bytes_per_value
        )

    def bytes_for(self, positions: int) -> int:

        if positions < 0:
            raise ValueError(
                "Positions cannot be negative"
            )

        return positions * self.bytes_per_token

    def capacity(self, budget_bytes: int) -> int:

        if budget_bytes < 0:
            raise ValueError(
                "Budget cannot be negative"
            )

        return budget_bytes // self.bytes_per_token

if __name__ == "__main__":

    from engine.model_runner import ModelRunner

    torch.set_num_threads(4)

    runner = ModelRunner()

    calculator = KVCacheCalculator(
        runner.model.config,
        runner.model.dtype,
    )

    MIB = 1024 ** 2

    print("\n===== KV Cache Calculator =====")

    print(
        "Bytes per token:",
        calculator.bytes_per_token,
    )

    print(
        "KiB per token:",
        calculator.bytes_per_token / 1024,
    )

    print("\n===== Request Memory =====")

    for positions in (128, 256, 512, 1024):

        memory = calculator.bytes_for(positions)

        print(
            f"{positions} positions: "
            f"{memory / MIB:.2f} MiB"
        )

    print("\n===== Budget Capacity =====")

    for budget in (24, 48, 96):

        positions = calculator.capacity(
            budget * MIB
        )

        print(
            f"{budget} MiB: "
            f"{positions} positions"
        )

    print("\n===== Boundary Checks =====")

    assert calculator.bytes_for(0) == 0

    assert calculator.bytes_for(1024) == 24 * MIB

    assert calculator.capacity(48 * MIB) == 2048

    assert calculator.capacity(
        48 * MIB - 1
    ) == 2047

    print("All boundary checks passed.")