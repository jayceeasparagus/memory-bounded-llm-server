from transformers import Cache, StaticCache

from engine.kv_cache_calculator import KVCacheCalculator


class KVCacheManager:
    """Track guaranteed KV capacity for a single worker, in bytes."""

    def __init__(self, calculator: KVCacheCalculator, budget_bytes: int):
        if type(budget_bytes) is not int or budget_bytes < 0:
            raise ValueError("Budget must be a nonnegative integer number of bytes")
        self.calculator = calculator
        self._budget_bytes = budget_bytes
        self._reservations: dict[str, int] = {}
        self._caches: dict[str, Cache] = {}

    @property
    def allocated_bytes(self) -> int:
        return sum(
            sum(self.storage_sizes(cache).values()) for cache in self._caches.values()
        )

    @property
    def filled_positions(self) -> int:
        return sum(int(cache.get_seq_length()) for cache in self._caches.values())

    @staticmethod
    def storage_sizes(cache: StaticCache) -> dict[int, int]:
        """Map each distinct live KV storage address to its capacity in bytes."""
        sizes = {}
        for layer in cache.layers:
            for tensor in (layer.keys, layer.values):
                storage = tensor.untyped_storage()
                sizes[storage.data_ptr()] = storage.nbytes()
        return sizes

    def allocate(self, request_id: str, model) -> Cache:
        """Materialize an existing reservation for one unpadded Qwen request."""
        if request_id in self._caches:
            raise ValueError("Request already has a cache")
        reserved = self._reservations[request_id]
        config = model.config
        actual = KVCacheCalculator(config, model.dtype)
        if actual.bytes_per_token != self.calculator.bytes_per_token:
            raise ValueError("Reservation size does not match the loaded model")

        capacity = actual.capacity(reserved)
        cache = StaticCache(config=config, max_cache_len=capacity)
        cache.early_initialization(
            batch_size=1,
            num_heads=config.num_key_value_heads,
            head_dim=config.hidden_size // config.num_attention_heads,
            dtype=model.dtype,
            device=model.device,
        )
        if sum(self.storage_sizes(cache).values()) != reserved:
            raise RuntimeError("Static KV storage differs from the reservation")
        self._caches[request_id] = cache
        return cache

    @property
    def budget_bytes(self) -> int:
        return self._budget_bytes

    @property
    def reserved_bytes(self) -> int:
        return sum(self._reservations.values())

    @property
    def available_bytes(self) -> int:
        return self.budget_bytes - self.reserved_bytes

    def reservation_bytes(self, positions: int) -> int:
        if type(positions) is not int or positions <= 0:
            raise ValueError("A reservation requires a positive integer position count")
        return self.calculator.bytes_for(positions)

    def can_reserve(self, positions: int) -> bool:
        """Check capacity without changing any reservation."""
        return self.reservation_bytes(positions) <= self.available_bytes

    def reserve(self, request_id: str, positions: int) -> bool:
        """Return False on insufficient space. Duplicate ownership is an error."""
        if request_id in self._reservations:
            raise ValueError(f"Request {request_id!r} already has a reservation")
        if not self.can_reserve(positions):
            return False

        self._reservations[request_id] = self.reservation_bytes(positions)
        return True

    def release(self, request_id: str) -> int:
        """Return the bytes released. An unknown or already released ID raises KeyError."""
        self._caches.pop(request_id, None)
        return self._reservations.pop(request_id)
