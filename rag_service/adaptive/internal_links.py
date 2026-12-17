"""Links into BookStack inside page text.

A link to another BookStack entity carries that entity's id or slug and usually its title. In egress policy mode
every internal link is rewritten before the text is stored, embedded or sent to a model:

* a link to a page that is allowed keeps its text and loses its URL; the page is recorded so the link text can be
  re-checked later;
* a link to a chapter, book, shelf or any other internal path keeps no text (``[link]``): container names can
  change policy status without the linking page changing;
* a link whose target is restricted or cannot be resolved becomes ``[link removed]``;
* a bare internal URL becomes ``[link]``.

The guard uses :func:`internal_link_refs` to refuse outbound text that still holds an internal link.
"""
import os
import re
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

from bs4 import BeautifulSoup

REMOVED = "[link removed]"
NEUTRAL = "[link]"

_PATH_KINDS = (
    ("page_id", re.compile(r"^/link/(\d+)(?:[/?#]|$)")),
    ("attachment", re.compile(r"^/attachments/(\d+)(?:[/?#]|$)")),
    ("page_slug", re.compile(r"^/books/([^/?#\s]+)/page/([^/?#\s]+)")),
    ("chapter_slug", re.compile(r"^/books/([^/?#\s]+)/chapter/([^/?#\s]+)")),
    ("book_slug", re.compile(r"^/books/([^/?#\s]+)")),
    ("shelf_slug", re.compile(r"^/shelves/([^/?#\s]+)")),
)
_INTERNAL_PREFIX = r"/(?:link|attachments|books|shelves)/[^\s)\]\"'<>]+"
_MARKDOWN_LINK = re.compile(r"(!?)\[([^\]\n]*)\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")


@dataclass(frozen=True)
class LinkTarget:
    kind: str  # page_id, attachment, page_slug, chapter_slug, book_slug, shelf_slug, other
    key: Tuple


def bookstack_origins(env=None) -> List[str]:
    env = os.environ if env is None else env
    origins = []
    for name, default in (("BOOKSTACK_URL", "http://bookstack:80"), ("BOOKSTACK_EXTERNAL_URL", "http://localhost:6875")):
        raw = str(env.get(name) or default).strip().rstrip("/")
        parsed = urlparse(raw)
        if parsed.scheme and parsed.hostname:
            origins.append(_origin(parsed))
    return sorted(set(origins))


def _origin(parsed) -> str:
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return f"{(parsed.hostname or '').lower()}:{port}"


def parse_internal(url: str, origins: Sequence[str]) -> Optional[LinkTarget]:
    """The BookStack entity a URL points to, ``other`` for another internal path, or None for an external URL."""
    raw = str(url or "").strip()
    if not raw or raw.startswith("#") or raw.startswith("mailto:") or raw.startswith("tel:"):
        return None
    if raw.startswith("//"):
        raw = "http:" + raw
    if raw.startswith("/"):
        path = raw
    else:
        parsed = urlparse(raw)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            return None
        if _origin(parsed) not in origins:
            return None
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
    for kind, pattern in _PATH_KINDS:
        match = pattern.match(path)
        if match:
            groups = match.groups()
            if kind in {"page_id", "attachment"}:
                return LinkTarget(kind, (int(groups[0]),))
            return LinkTarget(kind, tuple(groups))
    return LinkTarget("other", (path,))


def _absolute_url_pattern(origins: Sequence[str]) -> re.Pattern:
    hosts = []
    for origin in origins:
        host, _, port = origin.rpartition(":")
        default = port in {"80", "443"}
        hosts.append(re.escape(host) + (rf"(?::{port})?" if default else rf":{port}"))
    host_group = "|".join(hosts) or r"(?!)"
    return re.compile(rf"(?i)\bhttps?://(?:{host_group})(?:/[^\s)\]\"'<>]*)?")


def _relative_url_pattern() -> re.Pattern:
    # A relative internal path that is not part of another URL's path.
    return re.compile(rf"(?<![\w.:/-]){_INTERNAL_PREFIX}")


def internal_link_refs(text: str, origins: Optional[Sequence[str]] = None) -> List[LinkTarget]:
    """Every internal BookStack link in ``text`` (absolute on a BookStack origin, or a relative internal path)."""
    origins = bookstack_origins() if origins is None else origins
    found = []
    for match in _absolute_url_pattern(origins).finditer(text or ""):
        target = parse_internal(match.group(0), origins)
        if target is not None and (target.kind != "other" or target.key[0] not in {"/", ""}):
            found.append(target)
    for match in _relative_url_pattern().finditer(text or ""):
        target = parse_internal(match.group(0), origins)
        if target is not None:
            found.append(target)
    return found


# Rewriting ------------------------------------------------------------------------------------------------------

# decide(target) -> page id the link text may keep (allowed page), or None to drop the text.
Decider = Callable[[LinkTarget], Optional[int]]


class LinkRewriter:
    def __init__(self, decide: Decider, origins: Optional[Sequence[str]] = None):
        self.decide = decide
        self.origins = bookstack_origins() if origins is None else list(origins)
        self.kept_pages: List[int] = []
        self._decisions = {}

    @property
    def targets(self) -> dict:
        """Pages the decider verified, by id (the decider may record them as ``decide.targets``)."""
        return getattr(self.decide, "targets", {})

    def _keep(self, target: LinkTarget) -> Optional[int]:
        if target.kind not in {"page_id", "page_slug", "attachment"}:
            return None
        if target not in self._decisions:
            self._decisions[target] = self.decide(target)
        page_id = self._decisions[target]
        if page_id is not None and page_id not in self.kept_pages:
            self.kept_pages.append(page_id)
        return page_id

    def _replacement(self, target: LinkTarget, text: str) -> str:
        if target.kind in {"page_id", "page_slug", "attachment"}:
            return text if self._keep(target) is not None and text.strip() else (NEUTRAL if self._keep(target) is not None else REMOVED)
        return NEUTRAL if self._container_allowed(target) else REMOVED

    def _container_allowed(self, target: LinkTarget) -> bool:
        if target not in self._decisions:
            self._decisions[target] = self.decide(target)
        return self._decisions[target] is not None

    def html(self, html: str) -> str:
        if not html or "<a" not in html.lower():
            return html
        soup = BeautifulSoup(html, "html.parser")
        changed = False
        for anchor in soup.find_all("a"):
            target = parse_internal(anchor.get("href", ""), self.origins)
            if target is None:
                continue
            anchor.replace_with(self._replacement(target, anchor.get_text(" ", strip=True)))
            changed = True
        return str(soup) if changed else html

    def markdown(self, text: str) -> str:
        if not text:
            return text

        def link(match: re.Match) -> str:
            target = parse_internal(match.group(3), self.origins)
            if target is None:
                return match.group(0)
            if match.group(1):  # an image: its description is handled by the image pipeline
                return ""
            return self._replacement(target, match.group(2))

        text = _MARKDOWN_LINK.sub(link, text)
        return self.bare(text)

    def bare(self, text: str) -> str:
        if not text:
            return text
        text = re.sub(r"<(https?://[^>\s]+)>", lambda m: m.group(1) if parse_internal(m.group(1), self.origins) else m.group(0), text)
        text = _absolute_url_pattern(self.origins).sub(
            lambda m: NEUTRAL if parse_internal(m.group(0), self.origins) is not None else m.group(0), text,
        )
        return _relative_url_pattern().sub(NEUTRAL, text)


def page_ids_of(targets: Iterable[LinkTarget]) -> List[int]:
    return [target.key[0] for target in targets if target.kind == "page_id"]
