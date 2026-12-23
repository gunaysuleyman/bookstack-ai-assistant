"""What the service is doing for a question that is still being answered, for the chat box to show.

Only the names of the steps and how many passages are read; never titles, text, users or questions. The steps live in
the memory of this process while the question runs. The browser asks for them with the random number it chose.
"""
import re
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Dict, Iterator, List, Optional

_REQUEST_ID = re.compile(r"[0-9a-f]{32}")
_MAX_STEPS = 30
_running: Dict[str, List[dict]] = {}
_steps: ContextVar[Optional[List[dict]]] = ContextVar("question_steps", default=None)


@contextmanager
def track_progress(request_id: Optional[str]) -> Iterator[None]:
    """Collect the steps of the current question, also those from its worker thread."""
    if not request_id or not _REQUEST_ID.fullmatch(request_id) or request_id in _running:
        yield
        return
    steps: List[dict] = []
    _running[request_id] = steps
    token = _steps.set(steps)
    try:
        yield
    finally:
        _steps.reset(token)
        _running.pop(request_id, None)


def report_step(name: str, passages: Optional[int] = None) -> None:
    steps = _steps.get()
    if steps is None or len(steps) >= _MAX_STEPS:
        return
    step = {"step": name}
    if passages is not None:
        step["passages"] = passages
    if not steps or steps[-1] != step:
        steps.append(step)


def steps_of(request_id: Optional[str]) -> List[dict]:
    return list(_running.get(request_id or "", ()))
