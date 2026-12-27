from enum import Enum
from time import perf_counter
from uuid import uuid4

from engine.kv_cache_manager import KVCacheManager


class RequestState(str, Enum):
    WAITING = "waiting"
    RUNNING = "running"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"
    REJECTED = "rejected"


class GenerationRequest:
    """One single-worker request. Only a running request owns a reservation."""

    def __init__(self, prompt: str, prompt_ids: tuple[int, ...], max_new_tokens: int):
        if not prompt_ids or type(max_new_tokens) is not int or max_new_tokens < 0:
            raise ValueError("Expected a tokenized prompt and a nonnegative output limit")
        if len(prompt_ids) + max_new_tokens > 1024:
            raise ValueError("Request exceeds the 1024-token context")
        self._id = uuid4().hex
        self.prompt = prompt
        self.prompt_ids = prompt_ids
        self.max_new_tokens = max_new_tokens
        self.generated_ids: list[int] = []
        self._state = RequestState.WAITING
        self._manager: KVCacheManager | None = None
        self.created_at = perf_counter()
        self.started_at = None
        self.first_token_at = None
        self.finished_at = None
        self.error = None
        self.cancel_requested = False

    @property
    def request_id(self) -> str:
        return self._id

    @property
    def state(self) -> RequestState:
        return self._state

    @property
    def positions(self) -> int:
        return len(self.prompt_ids) + self.max_new_tokens

    def check_capacity(self, manager: KVCacheManager) -> bool:
        """Reject impossible work even if the waiting queue is already full."""
        if self.state != RequestState.WAITING:
            raise RuntimeError("Only waiting requests can start")
        if self.max_new_tokens and manager.reservation_bytes(self.positions) > manager.budget_bytes:
            self.reject("exceeds_kv_budget")
            return False
        return True

    def reject(self, reason: str) -> None:
        if self.state != RequestState.WAITING:
            raise RuntimeError("Only waiting requests can be rejected")
        self.error = reason
        self._finish(RequestState.REJECTED)

    def try_start(self, manager: KVCacheManager) -> bool:
        if not self.check_capacity(manager):
            return False
        if self.max_new_tokens == 0:
            self._finish(RequestState.COMPLETED)
            return True
        if not manager.reserve(self.request_id, self.positions):
            return False
        self._manager = manager
        self.started_at = perf_counter()
        self._state = RequestState.RUNNING
        return True

    def record_token(self, token_id: int) -> None:
        if self.state != RequestState.RUNNING:
            raise RuntimeError("Only running requests can produce tokens")
        if len(self.generated_ids) >= self.max_new_tokens:
            raise RuntimeError("Output limit reached")
        if self.first_token_at is None:
            self.first_token_at = perf_counter()
        self.generated_ids.append(token_id)

    def cancel(self) -> None:
        if self.state == RequestState.WAITING:
            self._finish(RequestState.CANCELLED)
        elif self.state == RequestState.RUNNING:
            # The worker must close the decoder before releasing its capacity.
            self.cancel_requested = True

    def complete(self) -> None:
        if self.state != RequestState.RUNNING:
            raise RuntimeError("Only running requests can complete")
        self._finish(RequestState.CANCELLED if self.cancel_requested else RequestState.COMPLETED)

    def fail(self, error: Exception) -> None:
        if self.state != RequestState.RUNNING:
            raise RuntimeError("Only running requests can fail")
        self.error = str(error)
        self._finish(RequestState.FAILED)

    def _finish(self, state: RequestState) -> None:
        if self._manager is not None:
            self._manager.release(self.request_id)
            self._manager = None
        self.finished_at = perf_counter()
        self._state = state
