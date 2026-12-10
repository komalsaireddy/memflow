"""Process-local admission scheduler for memory-heavy inference requests."""

from threading import BoundedSemaphore


class Reservation:
    def __init__(self, semaphore: BoundedSemaphore):
        self._semaphore = semaphore
        self._released = False

    def release(self) -> None:
        if not self._released:
            self._released = True
            self._semaphore.release()


class RequestScheduler:
    def __init__(self, max_concurrent_requests: int = 1):
        if max_concurrent_requests < 1:
            raise ValueError("max_concurrent_requests must be positive")
        self._slots = BoundedSemaphore(max_concurrent_requests)

    def try_reserve(self) -> Reservation | None:
        return Reservation(self._slots) if self._slots.acquire(blocking=False) else None
