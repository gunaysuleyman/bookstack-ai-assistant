"""Admission and cooperative deadlines for adaptive HTTP searches."""

import time
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import Optional

import anyio


class SearchQueueFull(RuntimeError):
    pass


class RequestDeadlineExceeded(TimeoutError):
    pass


_request_deadline: ContextVar[Optional[float]] = ContextVar("rag_request_deadline", default=None)


def current_deadline() -> Optional[float]:
    return _request_deadline.get()


def remaining_request_seconds(limit: Optional[float] = None) -> Optional[float]:
    deadline = current_deadline()
    if deadline is None:
        return limit
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RequestDeadlineExceeded("Search deadline exceeded")
    return remaining if limit is None else min(limit, remaining)


@contextmanager
def bind_request_deadline(deadline: float):
    token = _request_deadline.set(deadline)
    try:
        yield
    finally:
        _request_deadline.reset(token)


class SearchAdmission:
    def __init__(self, active: int, queued: int):
        self._active = anyio.Semaphore(active)
        self._admitted = anyio.Semaphore(active + queued)

    @asynccontextmanager
    async def slot(self):
        try:
            self._admitted.acquire_nowait()
        except anyio.WouldBlock:
            raise SearchQueueFull("Search queue is full") from None
        try:
            with anyio.move_on_after(remaining_request_seconds()) as wait:
                await self._active.acquire()
            if wait.cancelled_caught:
                raise RequestDeadlineExceeded("Search deadline exceeded in queue")
            try:
                yield
            finally:
                self._active.release()
        finally:
            self._admitted.release()
