"""Single-worker ownership of fixed physical blocks. No tensor copies."""
from collections import deque
from collections.abc import Iterable


class BlockAllocator:
    """FIFO free list with an owner for each assigned block."""

    def __init__(self, num_blocks: int):
        if type(num_blocks) is not int or num_blocks < 0:
            raise ValueError("num_blocks must be a nonnegative integer")
        self._free = deque(range(num_blocks))
        self._owners: list[str | None] = [None] * num_blocks

    @property
    def free_count(self) -> int:
        return len(self._free)

    @property
    def assigned_count(self) -> int:
        return len(self._owners) - self.free_count

    def owner_of(self, block_id: int) -> str | None:
        if type(block_id) is not int or not 0 <= block_id < len(self._owners):
            raise IndexError("Invalid physical block ID")
        return self._owners[block_id]

    @staticmethod
    def _validate_owner(request_id: str) -> None:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("Expected a nonempty request ID")

    def allocate(self, request_id: str, count: int = 1) -> tuple[int, ...] | None:
        """Claim all requested blocks or return None without changing ownership."""
        self._validate_owner(request_id)
        if type(count) is not int or count <= 0:
            raise ValueError("count must be a positive integer")
        if count > self.free_count:
            return None
        ids = tuple(self._free.popleft() for _ in range(count))
        for block_id in ids:
            self._owners[block_id] = request_id
        return ids

    def free(self, request_id: str, block_ids: Iterable[int]) -> None:
        """Validate the entire release before returning any IDs to the free list."""
        self._validate_owner(request_id)
        ids = tuple(block_ids)
        seen = set()
        for block_id in ids:
            owner = self.owner_of(block_id)
            if block_id in seen:
                raise ValueError("Duplicate block ID")
            if owner is None:
                raise ValueError("Block already free")
            if owner != request_id:
                raise ValueError("Block belongs to another request")
            seen.add(block_id)
        for block_id in ids:
            self._owners[block_id] = None
        self._free.extend(ids)
