"""Single-request, full-attention Qwen adapter for the installed Transformers API."""
from contextlib import contextmanager

from transformers.cache_utils import Cache, CacheLayerMixin

from engine.kv_block_pool import KVBlockPool
from engine.kv_cache_calculator import KVCacheCalculator
from engine.kv_cache_manager import KVCacheManager


class _BlockLayer(CacheLayerMixin):
    supports_early_init = False

    def __init__(self, pool, request_id, index):
        super().__init__()
        self.pool = pool
        self.request_id = request_id
        self.index = index

    def lazy_initialization(self, key_states, value_states):
        # The pool already owns storage. Never retain gathered tensors here.
        pass

    def get_seq_length(self):
        return self.pool.tables.filled_positions(self.request_id)

    def get_mask_sizes(self, query_length):
        return self.get_seq_length() + query_length, 0

    def get_max_length(self):
        return -1  # The visible sequence grows at each forward pass.

    def update(self, key_states, value_states, *args, **kwargs):
        return self.pool.update_layer(self.request_id, self.index, key_states, value_states)


class BlockCache(Cache):
    def __init__(self, pool, request_id, capacity):
        super().__init__(layers=[
            _BlockLayer(pool, request_id, i) for i in range(pool.num_layers)
        ])
        self.pool = pool
        self.request_id = request_id
        self.capacity = capacity
        pool.tables.create(request_id)

    @contextmanager
    def forward_step(self, count):
        """Reserve once per forward, including prefill. Publish only on success."""
        tables = self.pool.tables
        if self.get_seq_length() + count > self.capacity:
            raise RuntimeError("Forward exceeds reserved KV capacity")
        if not tables.begin_append(self.request_id, count):
            raise RuntimeError("Reserved KV blocks unavailable")
        try:
            yield
            tables.commit(self.request_id)
        except BaseException:
            tables.abort(self.request_id)
            raise


class BlockCacheManager(KVCacheManager):
    """Guarantee rounded worst-case capacity, assign actual blocks on demand."""

    def __init__(self, model, budget_bytes, block_size=16):
        super().__init__(KVCacheCalculator(model.config, model.dtype), budget_bytes)
        self.pool = KVBlockPool(model.config, model.dtype, budget_bytes, block_size, model.device)
        self._model = model

    @property
    def allocated_bytes(self):
        """Physical pool storage stays allocated even when no requests are live."""
        return self.pool.allocated_bytes

    @property
    def assigned_bytes(self):
        return self.pool.assigned_bytes

    def reservation_bytes(self, positions):
        size = super().reservation_bytes(positions)
        block = self.pool.block_bytes
        return ((size + block - 1) // block) * block

    def allocate(self, request_id, model):
        if model is not self._model:
            raise ValueError("Pool belongs to another model")
        if request_id in self._caches:
            raise ValueError("Request already has a cache")
        capacity = self.calculator.capacity(self._reservations[request_id])
        cache = BlockCache(self.pool, request_id, capacity)
        self._caches[request_id] = cache
        return cache

    def release(self, request_id):
        if request_id in self._caches:
            self.pool.tables.release(request_id)
        return super().release(request_id)
