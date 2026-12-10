"""Process-local admission scheduler for memory-heavy inference requests."""

from threading import BoundedSemaphore, Lock


class Reservation:
    def __init__(self, scheduler: "RequestScheduler"):
        self._scheduler = scheduler
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._scheduler._release()


class RequestScheduler:
    def __init__(self, max_concurrent_requests: int = 1):
        if max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be positive")
        self._slots = BoundedSemaphore(max_concurrent_requests)
        self._lock = Lock()
        self._active = 0

    @property
    def active_count(self) -> int:
        with self._lock:
            return self._active

    def try_reserve(self) -> Reservation | None:
        if not self._slots.acquire(blocking=False):
            return None
        with self._lock:
            self._active += 1
        return Reservation(self)

    def _release(self) -> None:
        with self._lock:
            if self._active < 1:
                raise RuntimeError("scheduler reservation underflow")
            self._active -= 1
        self._slots.release()
