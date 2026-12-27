from collections import deque

from engine.kv_cache_manager import KVCacheManager
from engine.model_runner import ModelRunner
from engine.request import GenerationRequest, RequestState


class RequestQueue:
    """Bounded FIFO for a single worker. One run_next call serves at most one job."""

    def __init__(self, runner: ModelRunner, manager: KVCacheManager, max_waiting: int):
        if type(max_waiting) is not int or max_waiting < 1:
            raise ValueError("max_waiting must be a positive integer")
        self.runner = runner
        self.manager = manager
        self.max_waiting = max_waiting
        self._waiting: deque[GenerationRequest] = deque()
        self._busy = False

    def _prune_cancelled(self) -> None:
        self._waiting = deque(
            req for req in self._waiting if req.state != RequestState.CANCELLED
        )

    @property
    def waiting_count(self) -> int:
        self._prune_cancelled()
        return len(self._waiting)

    def submit(self, request: GenerationRequest) -> RequestState:
        if not request.check_capacity(self.manager):
            return request.state
        if request.max_new_tokens == 0:
            request.try_start(self.manager)
            return request.state
        if request in self._waiting:
            raise ValueError("Request is already queued")
        if self.waiting_count >= self.max_waiting:
            request.reject("queue_full")
        else:
            self._waiting.append(request)
        return request.state

    def run_next(self, on_token=None) -> GenerationRequest | None:
        """Return None when idle or blocked. Retry after a release, never spin."""
        if self._busy:
            raise RuntimeError("Worker is already running")
        if not self.waiting_count:
            return None
        head = self._waiting[0]
        if not self.manager.can_reserve(head.positions):
            return None

        # Single owner: no other admission between checking and reserving.
        self._waiting.popleft()
        self._busy = True
        try:
            self.runner.run_request(head, self.manager, on_token)
        finally:
            self._busy = False
        return head
