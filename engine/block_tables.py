"""Ordered per-request KV mappings for the single inference worker."""
from dataclasses import dataclass, field

from engine.block_allocator import BlockAllocator


@dataclass
class _Table:
    blocks: list[int] = field(default_factory=list)
    filled: int = 0
    pending: int = 0
    written_layers: set[int] = field(default_factory=set)


class BlockTables:
    """Reserve space before a write. Publish the new length only after all layers finish."""

    def __init__(self, allocator: BlockAllocator, block_size: int, num_layers: int):
        if type(block_size) is not int or block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        self._allocator = allocator
        self._block_size = block_size
        if type(num_layers) is not int or num_layers <= 0:
            raise ValueError("num_layers must be a positive integer")
        self._num_layers = num_layers
        self._tables: dict[str, _Table] = {}

    def create(self, request_id: str) -> None:
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("Expected a nonempty request ID")
        if request_id in self._tables:
            raise ValueError("Request already has a block table")
        self._tables[request_id] = _Table()

    def block_ids(self, request_id: str) -> tuple[int, ...]:
        """Immutable snapshot in sequence order, including blocks pending writes."""
        return tuple(self._tables[request_id].blocks)

    def filled_positions(self, request_id: str) -> int:
        return self._tables[request_id].filled

    def capacity(self, request_id: str) -> int:
        return len(self._tables[request_id].blocks) * self._block_size

    def physical_block(self, request_id: str, logical_block: int) -> int:
        """Look up assigned storage for reads or writes. Check filled length before reading."""
        blocks = self._tables[request_id].blocks
        if type(logical_block) is not int or not 0 <= logical_block < len(blocks):
            raise IndexError("Invalid logical block")
        physical = blocks[logical_block]
        if self._allocator.owner_of(physical) != request_id:
            raise RuntimeError("Block ownership mismatch")
        return physical

    def address(self, request_id: str, position: int) -> tuple[int, int]:
        """Translate a committed zero-based token position for reading."""
        if type(position) is not int or not 0 <= position < self.filled_positions(request_id):
            raise IndexError("Position outside committed KV sequence")
        logical, offset = divmod(position, self._block_size)
        return self.physical_block(request_id, logical), offset

    def pending_span(self, request_id: str, layer: int) -> tuple[int, int]:
        table = self._tables[request_id]
        if type(layer) is not int or not 0 <= layer < self._num_layers:
            raise IndexError("Invalid layer index")
        if not table.pending or layer in table.written_layers:
            raise RuntimeError("No outstanding write for this layer")
        return table.filled, table.pending

    def _finish_layer(self, request_id: str, layer: int) -> None:
        self.pending_span(request_id, layer)
        self._tables[request_id].written_layers.add(layer)

    def begin_append(self, request_id: str, count: int) -> bool:
        """Claim only missing blocks. Insufficient capacity leaves the table unchanged."""
        table = self._tables[request_id]
        if type(count) is not int or count <= 0:
            raise ValueError("Expected a positive number of positions")
        if table.pending:
            raise RuntimeError("Append already pending")
        required = (table.filled + count + self._block_size - 1) // self._block_size
        missing = required - len(table.blocks)
        if missing:
            ids = self._allocator.allocate(request_id, missing)
            if ids is None:
                return False
            table.blocks.extend(ids)
        table.pending = count
        return True

    def commit(self, request_id: str) -> None:
        """Publish the append only after every layer's K and V copies succeeded."""
        table = self._tables[request_id]
        if not table.pending:
            raise RuntimeError("No pending append")
        if len(table.written_layers) != self._num_layers:
            raise RuntimeError("Incomplete layer writes")
        table.filled += table.pending
        table.pending = 0
        table.written_layers.clear()

    def abort(self, request_id: str) -> None:
        """Discard an unfinished append, keeping the previously committed prefix."""
        table = self._tables[request_id]
        if not table.pending:
            raise RuntimeError("No pending append")
        keep = (table.filled + self._block_size - 1) // self._block_size
        self._allocator.free(request_id, table.blocks[keep:])
        del table.blocks[keep:]
        table.pending = 0
        table.written_layers.clear()

    def release(self, request_id: str) -> None:
        """Release both committed and pending storage on completion or cancellation."""
        self._allocator.free(request_id, self._tables[request_id].blocks)
        del self._tables[request_id]
