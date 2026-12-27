"""Fixed storage for Qwen KV blocks with single-worker ownership tracking."""

import torch

from engine.block_allocator import BlockAllocator
from engine.block_tables import BlockTables
from engine.kv_cache_calculator import KVCacheCalculator


class KVBlockPool:
    """One contiguous tensor. A physical block covers all layers of a token range."""

    def __init__(self, config, dtype: torch.dtype, budget_bytes: int,
                 block_size: int = 16, device: str | torch.device = "cpu"):
        if type(budget_bytes) is not int or budget_bytes < 0:
            raise ValueError("budget_bytes must be a nonnegative integer")
        if type(block_size) is not int or block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        if not dtype.is_floating_point:
            raise ValueError("KV storage requires a floating-point dtype")

        calc = KVCacheCalculator(config, dtype)
        self.budget_bytes = budget_bytes
        self.block_size = block_size
        self.block_bytes = calc.bytes_for(block_size)
        self.num_blocks, self.unusable_bytes = divmod(budget_bytes, self.block_bytes)
        self.capacity_positions = self.num_blocks * block_size
        self.num_layers = config.num_hidden_layers

        # Block first so each block occupies a contiguous span. K and V each
        # have the model's [KV heads, token positions, head dimension] layout.
        shape = (self.num_blocks, self.num_layers, 2, config.num_key_value_heads,
                 block_size, config.hidden_size // config.num_attention_heads)
        self._storage = torch.zeros(shape, dtype=dtype, device=device)
        if self.allocated_bytes != self.num_blocks * self.block_bytes:
            raise RuntimeError("Pool backing storage differs from predicted size")
        self.allocator = BlockAllocator(self.num_blocks)
        self.tables = BlockTables(self.allocator, self.block_size, self.num_layers)

    @property
    def assigned_bytes(self) -> int:
        return self.allocator.assigned_count * self.block_bytes

    @property
    def free_bytes(self) -> int:
        return self.allocator.free_count * self.block_bytes

    @property
    def allocated_bytes(self) -> int:
        return self._storage.untyped_storage().nbytes()

    @property
    def shape(self) -> torch.Size:
        return self._storage.shape

    def layer_views(self, block_id: int, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Writable K and V views. No copies. Callers must track valid positions."""
        if type(block_id) is not int or not 0 <= block_id < self.num_blocks:
            raise IndexError("Invalid physical block ID")
        if type(layer) is not int or not 0 <= layer < self.num_layers:
            raise IndexError("Invalid layer index")
        pair = self._storage[block_id, layer]
        return pair[0], pair[1]

    def _chunks(self, request_id, layer, start, count):
        """Pair each block slice with its matching sequence slice."""
        done = 0
        while done < count:
            logical, offset = divmod(start + done, self.block_size)
            physical = self.tables.physical_block(request_id, logical)
            keys, values = self.layer_views(physical, layer)
            n = min(count - done, self.block_size - offset)
            yield (keys[:, offset:offset+n], values[:, offset:offset+n],
                   slice(done, done+n))
            done += n

    @torch.no_grad()
    def write_layer(self, request_id: str, layer: int, keys: torch.Tensor,
                    values: torch.Tensor) -> None:
        """Copy a complete pending layer from [1, KV heads, new positions, head dim]."""
        start, count = self.tables.pending_span(request_id, layer)
        shape = (1, self.shape[3], count, self.shape[-1])
        for tensor in (keys, values):
            if tensor.shape != shape:
                raise ValueError(f"Expected KV shape {shape}")
            if tensor.dtype != self._storage.dtype or tensor.device != self._storage.device:
                raise ValueError("KV dtype and device must match the pool")
        for k, v, span in self._chunks(request_id, layer, start, count):
            k.copy_(keys[0, :, span])
            v.copy_(values[0, :, span])
        self.tables._finish_layer(request_id, layer)

    @torch.no_grad()
    def gather_layer(self, request_id: str, layer: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy the committed prefix into two contiguous, independent attention inputs."""
        if type(layer) is not int or not 0 <= layer < self.num_layers:
            raise IndexError("Invalid layer index")
        return self._gather(request_id, layer, self.tables.filled_positions(request_id))

    def update_layer(self, request_id, layer, keys, values):
        """Only this attention call can see its freshly written, uncommitted tail."""
        self.write_layer(request_id, layer, keys, values)
        prefix = self.tables.filled_positions(request_id)
        if prefix == 0:
            # Prefill already has the complete attention inputs.
            return keys, values
        return self._gather(request_id, layer, prefix + keys.shape[2])

    @torch.no_grad()
    def _gather(self, request_id, layer, count):
        shape = (1, self.shape[3], count, self.shape[-1])
        keys = self._storage.new_empty(shape)
        values = self._storage.new_empty(shape)
        for k, v, span in self._chunks(request_id, layer, 0, count):
            keys[0, :, span].copy_(k)
            values[0, :, span].copy_(v)
        return keys, values


if __name__ == "__main__":
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    pool = KVBlockPool(config, torch.float32, 48 * 1024 ** 2)
    print("Pool shape:", tuple(pool.shape))
    print("Bytes per block:", pool.block_bytes)
    print("Total positions:", pool.capacity_positions)
    print("Backing storage (bytes):", pool.allocated_bytes)
    print("Unusable budget (bytes):", pool.unusable_bytes)
    keys, values = pool.layer_views(0, 0)
    next_keys, _ = pool.layer_views(1, 0)
    print("Key view shape:", tuple(keys.shape))
    print("Distance to next block (bytes):", next_keys.data_ptr() - keys.data_ptr())
