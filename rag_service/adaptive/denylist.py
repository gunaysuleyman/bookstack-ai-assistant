"""Known restricted identifiers: the egress guard's denylist (defence in depth behind link removal).

Built from the egress policy plus BookStack's live catalog: every denied book, every chapter that is denied or
sits in a denied book, and every page that is denied or sits in a denied book or chapter, each with its id,
slug and name, plus the names of attachments uploaded to those pages. Names and slugs that also belong to an
allowed entity are left out (they identify nothing restricted).

An outbound body is refused when its normalised text holds:

* a restricted name, as whole words. Names that are too generic to match safely are skipped: fewer than
  ``GENERIC_NAME_MIN_WORDS`` (2) words AND shorter than ``GENERIC_NAME_MIN_CHARS`` (12) characters, e.g.
  "Archive" or "Notes". "Archive B" (two words) and "Questionnaires" (14 characters) are matched;
* a restricted slug as a path segment (``/rotation-schedule``), with the same threshold (a slug's words are its
  hyphen-separated parts);
* ``/link/<id>`` of a restricted page.

Names never appear in log lines or exception messages: only the category does.
"""
import html
import re
import threading
import time
import unicodedata
from dataclasses import dataclass, field
from typing import Iterable, Optional, Set
from urllib.parse import unquote

GENERIC_NAME_MIN_WORDS = 2
GENERIC_NAME_MIN_CHARS = 12

_INVISIBLE = re.compile("[­͏؜᠎​-‏‪-‮⁠-⁤﻿]")
_SPACE = re.compile(r"\s+")
_LINK_ID = re.compile(r"(?<![\w])link/(\d+)(?!\d)")


def _repeat(function, text: str, limit: int = 10) -> str:
    for _ in range(limit):
        changed = function(text)
        if changed == text:
            return text
        text = changed
    return text


def normalize_outbound(text) -> str:
    """html-unescape and percent-decode until stable, NFKC, drop invisibles, casefold, collapse whitespace."""
    value = _repeat(html.unescape, str(text or ""))
    value = _repeat(unquote, value)
    value = _INVISIBLE.sub("", unicodedata.normalize("NFKC", value)).casefold()
    return _SPACE.sub(" ", value).strip()


def _specific(value: str, separator: str = " ") -> bool:
    words = [word for word in value.split(separator) if word]
    return len(words) >= GENERIC_NAME_MIN_WORDS or len(value) >= GENERIC_NAME_MIN_CHARS


@dataclass
class RestrictedSet:
    names: Set[str] = field(default_factory=set)
    slugs: Set[str] = field(default_factory=set)
    page_ids: Set[int] = field(default_factory=set)
    allowed_names: Set[str] = field(default_factory=set)
    allowed_slugs: Set[str] = field(default_factory=set)


class RestrictedIdentifiers:
    def __init__(self):
        self._lock = threading.Lock()
        self.loaded = False
        # "not_loaded", "loaded" or "incomplete" (a denied id could not be resolved: nothing may leave).
        self.status = "not_loaded"
        self.loaded_at = 0.0
        # Set when a page newly found in a denied place may still have its name on the allowed list.
        self.needs_refresh = False
        self._names: Set[str] = set()
        self._slugs: Set[str] = set()
        self._page_ids: Set[int] = set()
        self._allowed_names: Set[str] = set()
        self._allowed_slugs: Set[str] = set()
        self._name_pattern: Optional[re.Pattern] = None
        self._slug_pattern: Optional[re.Pattern] = None

    # Updates ------------------------------------------------------------------------------------------------------

    def replace(self, restricted: RestrictedSet) -> None:
        with self._lock:
            self._names, self._slugs, self._page_ids = set(), set(), set()
            self._allowed_names = {normalize_outbound(name) for name in restricted.allowed_names}
            self._allowed_slugs = {normalize_outbound(slug) for slug in restricted.allowed_slugs}
            self._add(restricted.names, restricted.slugs, restricted.page_ids)
            self.loaded = True
            self.status = "loaded"
            self.loaded_at = time.time()
            self.needs_refresh = False

    def mark_incomplete(self) -> None:
        """A refresh could not resolve every denied id: fail closed until a complete refresh succeeds."""
        with self._lock:
            self.loaded = False
            self.status = "incomplete"

    def add(self, *, names: Iterable[str] = (), slugs: Iterable[str] = (), page_ids: Iterable[int] = ()) -> None:
        """A page found restricted while indexing (e.g. created in a denied book since the last full refresh)."""
        with self._lock:
            self._add(names, slugs, page_ids)

    def _add(self, names, slugs, page_ids) -> None:
        for name in names:
            value = normalize_outbound(name)
            if value and _specific(value) and value not in self._allowed_names:
                self._names.add(value)
        for slug in slugs:
            value = normalize_outbound(slug)
            if value and "/" not in value and _specific(value, "-") and value not in self._allowed_slugs:
                self._slugs.add(value)
        self._page_ids.update(int(page_id) for page_id in page_ids if int(page_id) > 0)
        self._name_pattern = self._compile(self._names, r"(?<![\w])(?:{})(?![\w])")
        self._slug_pattern = self._compile(self._slugs, r"/(?:{})(?![\w-])")

    @staticmethod
    def _compile(values: Set[str], template: str) -> Optional[re.Pattern]:
        if not values:
            return None
        ordered = sorted(values, key=len, reverse=True)
        return re.compile(template.format("|".join(re.escape(value) for value in ordered)))

    # Checks -------------------------------------------------------------------------------------------------------

    def has_page(self, page_id: int) -> bool:
        return int(page_id) in self._page_ids

    def find(self, normalized: str) -> Optional[str]:
        """The category of the first restricted identifier in already-normalised text, or None."""
        names, slugs, page_ids = self._name_pattern, self._slug_pattern, self._page_ids
        if names is not None and names.search(normalized):
            return "restricted_name"
        if slugs is not None and slugs.search(normalized):
            return "restricted_slug"
        if page_ids and any(int(match) in page_ids for match in _LINK_ID.findall(normalized)):
            return "restricted_link_id"
        return None

    def summary(self) -> dict:
        return {
            "loaded": self.loaded, "status": self.status, "restricted_names": len(self._names), "restricted_slugs": len(self._slugs),
            "restricted_page_ids": len(self._page_ids),
        }
