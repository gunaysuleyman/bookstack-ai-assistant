"""Admission and cooperative deadlines for adaptive HTTP searches."""

import time
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Optional, Tuple

import anyio

from adaptive.progress import report_step


class SearchQueueFull(RuntimeError):
    pass


class RequestDeadlineExceeded(TimeoutError):
    pass


_request_deadline: ContextVar[Optional[float]] = ContextVar("rag_request_deadline", default=None)
_VECTOR_SEARCH_CAP_S = 3.0
_NON_VECTOR_RESERVE_S = 12.0


@dataclass
class _VectorBudget:
    latest: float
    remaining: float
    # Time spent inside vector searches on other work (see outside_vector_search); not charged to the cap.
    excluded: float = 0.0
    # The vector search in progress: the deadline outside it and its own (narrowed) deadline.
    active: Optional[Tuple[Optional[float], float]] = None


_vector_budget: ContextVar[Optional[_VectorBudget]] = ContextVar("rag_vector_budget", default=None)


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


@contextmanager
def bind_vector_search_budget(request_seconds: float):
    deadline = time.monotonic() + request_seconds
    outer_deadline = current_deadline()
    if outer_deadline is not None:
        deadline = min(deadline, outer_deadline)
    token = _vector_budget.set(_VectorBudget(deadline - _NON_VECTOR_RESERVE_S, _VECTOR_SEARCH_CAP_S))
    try:
        yield
    finally:
        _vector_budget.reset(token)


@contextmanager
def vector_search_budget():
    """Charge vector search time while preserving the overall deadline and reserve."""
    budget = _vector_budget.get()
    if budget is None:
        yield
        return
    started = time.monotonic()
    excluded = budget.excluded
    enclosing = budget.active
    narrowed = min(started + budget.remaining, budget.latest)
    budget.active = (_request_deadline.get(), narrowed)
    token = _request_deadline.set(narrowed)
    try:
        remaining_request_seconds()
        yield
        remaining_request_seconds()
    finally:
        _request_deadline.reset(token)
        budget.active = enclosing
        budget.remaining -= (time.monotonic() - started) - (budget.excluded - excluded)


@contextmanager
def outside_vector_search():
    """Run work that is not vector search but happens inside one (the egress guard's live BookStack checks before
    a query embedding) against the request deadline. Its time is not charged to the vector-search cap; the
    reserve for the rest of the request still applies. Outside a vector search this changes nothing."""
    budget = _vector_budget.get()
    if budget is None or budget.active is None:
        yield
        return
    outer, narrowed = budget.active
    started = time.monotonic()
    token = _request_deadline.set(outer)
    try:
        yield
    finally:
        _request_deadline.reset(token)
        spent = time.monotonic() - started
        budget.excluded += spent
        budget.active = (outer, min(narrowed + spent, budget.latest))
        _request_deadline.set(budget.active[1])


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
            if self._active.value == 0:
                report_step("waiting")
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
