"""Records why a question failed: the warnings logged while it ran, and a log file that outlives the container."""
import contextvars
import logging
import os
import time
from contextlib import contextmanager
from logging.handlers import RotatingFileHandler
from typing import Iterator, List, Optional

LOG_FORMAT = "%(asctime)sZ %(levelname)s %(name)s: %(message)s"
# uvicorn's own loggers do not pass their lines on to the root logger.
FILE_LOGGERS = ("", "uvicorn", "uvicorn.access")
_MAX_NOTES = 10
_notes: contextvars.ContextVar[Optional[List[str]]] = contextvars.ContextVar("question_warnings", default=None)


class _NoteWarnings(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        notes = _notes.get()
        if notes is not None and len(notes) < _MAX_NOTES:
            notes.append(record.getMessage()[:200])


@contextmanager
def question_warnings() -> Iterator[List[str]]:
    """The warnings logged for the current question, also those from its worker thread."""
    notes: List[str] = []
    token = _notes.set(notes)
    try:
        yield notes
    finally:
        _notes.reset(token)


def note_warnings() -> None:
    root = logging.getLogger()
    if not any(isinstance(handler, _NoteWarnings) for handler in root.handlers):
        root.addHandler(_NoteWarnings(level=logging.WARNING))


def _formatter() -> logging.Formatter:
    formatter = logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%dT%H:%M:%S")
    formatter.converter = time.gmtime
    return formatter


def add_log_file(directory: str) -> logging.Handler:
    """Container output is lost with the container, so the same lines also go to files of limited size."""
    os.makedirs(directory, exist_ok=True)
    handler = RotatingFileHandler(
        os.path.join(directory, "rag_service.log"), maxBytes=10_000_000, backupCount=5, encoding="utf-8",
    )
    handler.setFormatter(_formatter())
    for name in FILE_LOGGERS:
        logging.getLogger(name).addHandler(handler)
    return handler
