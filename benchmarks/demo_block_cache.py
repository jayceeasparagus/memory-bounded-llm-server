"""Trace a single managed Qwen request with a five-block KV pool."""

from engine.block_cache import BlockCacheManager
from engine.kv_cache_calculator import KVCacheCalculator
from engine.model_runner import ModelRunner
from engine.request import RequestState


def main():
    runner = ModelRunner()
    model = runner.model
    calc = KVCacheCalculator(model.config, model.dtype)
    manager = BlockCacheManager(model, calc.bytes_for(80), block_size=16)
    req = runner.prepare_request("What is the capital of France?", 32)
    expected = runner.generate_reference(req.prompt, req.max_new_tokens)

    print("output_count token_id filled assigned_KiB reserved_KiB pool_KiB block_ids")

    def trace(token):
        print(len(req.generated_ids), token, manager.filled_positions,
              manager.assigned_bytes // 1024, manager.reserved_bytes // 1024,
              manager.allocated_bytes // 1024, manager.pool.tables.block_ids(req.request_id))

    state = runner.run_request(req, manager, trace)
    if state != RequestState.COMPLETED or req.generated_ids != expected:
        raise AssertionError("Block generation failed to match reference")
    if manager.assigned_bytes or manager.reserved_bytes:
        raise AssertionError("Request did not release its blocks")
    print("Exact reference match:", runner.tokenizer.decode(req.generated_ids, skip_special_tokens=True))
    print("All blocks returned:", manager.pool.allocator.free_count)


if __name__ == "__main__":
    main()
