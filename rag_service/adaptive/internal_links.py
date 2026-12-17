"""Links into BookStack inside page text (egress policy mode).

Page text is built from BookStack's rendered HTML only. Every ``<a>`` is resolved the way a browser would resolve
it (entities, relative and ``../`` paths, schemeless ``//host``, percent-encoding, case, dot segments, any
BookStack host with or without scheme and port). The link text is allowlisted, the URL never is:

* the text stays when the link points to an external http(s) host (or is a ``mailto:``/``tel:``/in-page anchor),
  or when it resolves to a policy-allowed BookStack page; that page is recorded and checked live on each request;
* every other link (restricted or unresolvable page, chapter, book, shelf, attachment of a restricted page, any
  other BookStack path, ``javascript:`` and other schemes) becomes ``[link removed]``, text and URL both;
* no href is ever kept.

After conversion, any URL-like token left in plain text that points at a BookStack host, or is a path starting
with a BookStack route (``/link/``, ``/books/``, ``../attachments/`` ...), becomes ``[link]``. Image alt text and
image descriptions go through the same plain-text pass.

The guard uses :func:`internal_link_refs` on normalised outbound text as a second line of defence.
"""
import html
import os
import posixpath
import re
import unicodedata
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import unquote, urljoin, urlsplit

from bs4 import BeautifulSoup

REMOVED = "[link removed]"
NEUTRAL = "[link]"

# First path segments of BookStack routes. A path starting with one of them is treated as a BookStack link.
ROUTES = frozenset({
    "link", "books", "shelves", "attachments", "uploads", "search", "pages", "chapters", "images", "tags", "api",
})
_PAGE_KINDS = frozenset({"page_id", "page_slug", "attachment"})
_INVISIBLE = re.compile("[\x00-\x20\x7f­​-‏  ⁠-⁤﻿]")
_SCHEME = re.compile(r"^([a-z][a-z0-9+.\-]*):")
_TOKEN = re.compile(r"[^\s<>\"'`(){}\[\]|^]+")
_TRAILING = ".,;:!?*_~"

_PATH_KINDS = (
    ("page_id", re.compile(r"^/link/(\d+)(?:[/?#]|$)")),
    ("attachment", re.compile(r"^/attachments/(\d+)(?:[/?#]|$)")),
    ("page_slug", re.compile(r"^/books/([^/?#]+)/page/([^/?#]+)")),
    ("chapter_slug", re.compile(r"^/books/([^/?#]+)/chapter/([^/?#]+)")),
    ("book_slug", re.compile(r"^/books/([^/?#]+)")),
    ("shelf_slug", re.compile(r"^/shelves/([^/?#]+)")),
)


@dataclass(frozen=True)
class LinkTarget:
    kind: str  # page_id, attachment, page_slug, chapter_slug, book_slug, shelf_slug, other
    key: Tuple


# Normalisation ----------------------------------------------------------------------------------------------------


def _repeat(function: Callable[[str], str], text: str, limit: int = 10) -> str:
    for _ in range(limit):
        changed = function(text)
        if changed == text:
            return text
        text = changed
    return text


def normalize_link_text(raw: str) -> str:
    """Entities and percent-encoding decoded until stable, NFKC, invisibles dropped, backslashes as slashes,
    casefolded. Decoding is deliberately more eager than a browser: anything that could be a link is one."""
    text = _repeat(html.unescape, str(raw or ""))
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text).replace("\\", "/")
    text = _repeat(unquote, text)
    text = _INVISIBLE.sub("", unicodedata.normalize("NFKC", text))
    return text.casefold()


def remove_dot_segments(path: str) -> str:
    if not path:
        return "/"
    absolute = path.startswith("/")
    resolved = posixpath.normpath("/" + path.lstrip("/"))
    resolved = re.sub(r"/{2,}", "/", resolved)
    if path.endswith("/") and resolved != "/":
        resolved += "/"
    return resolved if absolute else resolved


def _host(hostname: Optional[str]) -> str:
    return (hostname or "").strip().rstrip(".").casefold()


def bookstack_hosts(env=None) -> frozenset:
    """Host names of BookStack (internal URL, external URL, APP_URL). Scheme and port are ignored on purpose."""
    env = os.environ if env is None else env
    hosts = set()
    for name, default in (
        ("BOOKSTACK_URL", "http://bookstack:80"), ("BOOKSTACK_EXTERNAL_URL", "http://localhost:6875"), ("APP_URL", ""),
    ):
        raw = str(env.get(name) or default).strip()
        if not raw:
            continue
        if "://" not in raw:
            raw = "http://" + raw
        try:
            host = _host(urlsplit(raw).hostname)
        except ValueError:
            continue
        if host:
            hosts.add(host)
    return frozenset(hosts)


def _split(url: str):
    try:
        return urlsplit(url)
    except ValueError:
        return None


def classify_href(raw: str, base: str, hosts: Iterable[str]) -> Tuple[str, Optional[str]]:
    """``("anchor"|"external"|"internal"|"other", internal path)`` for an href on a page whose URL is ``base``."""
    hosts = frozenset(hosts)
    href = normalize_link_text(raw)
    if not href or href.startswith("#"):
        return "anchor", None
    scheme = _SCHEME.match(href)
    if scheme and scheme.group(1) in {"mailto", "tel"}:
        return "external", None
    if scheme and scheme.group(1) not in {"http", "https"}:
        return "other", None
    try:
        joined = urljoin(base, href)
    except ValueError:
        return "other", None
    parts = _split(joined)
    if parts is None or parts.scheme not in {"http", "https"}:
        return "other", None
    try:
        host = _host(parts.hostname)
    except ValueError:
        return "other", None
    if not host:
        return "other", None
    if host not in hosts:
        return "external", None
    path = remove_dot_segments(parts.path or "/")
    return "internal", path + (f"?{parts.query}" if parts.query else "")


def parse_internal_path(path: str) -> LinkTarget:
    path, _, query = path.split("#", 1)[0].partition("?")
    path = remove_dot_segments(path) + (f"?{query}" if query else "")
    for kind, pattern in _PATH_KINDS:
        match = pattern.match(path)
        if match:
            groups = match.groups()
            if kind in {"page_id", "attachment"}:
                return LinkTarget(kind, (int(groups[0]),))
            return LinkTarget(kind, tuple(groups))
    return LinkTarget("other", (path,))


def _token_internal_path(token: str, hosts: frozenset) -> Optional[str]:
    """The BookStack path a plain-text token points to, or None if it is not a BookStack link."""
    text = normalize_link_text(token)
    if "/" not in text:
        return None
    scheme = _SCHEME.match(text)
    if scheme:
        if scheme.group(1) not in {"http", "https"}:
            return None
        parts = _split(text)
        try:
            host = _host(parts.hostname) if parts is not None else ""
        except ValueError:
            host = ""
        if parts is None or host not in hosts:
            return None
        return remove_dot_segments(parts.path or "/")
    if text.startswith("//"):
        parts = _split("http:" + text)
        try:
            host = _host(parts.hostname) if parts is not None else ""
        except ValueError:
            host = ""
        return remove_dot_segments(parts.path or "/") if parts is not None and host in hosts else None
    if text.startswith(("/", "./", "../")):
        # A relative path's base is unknown here: both "resolved from the root" and "leading dots dropped" count.
        path = text.split("?", 1)[0].split("#", 1)[0]
        resolved = remove_dot_segments(path)
        stripped = "/" + "/".join(part for part in path.split("/") if part not in {"", ".", ".."})
        for candidate in (resolved, stripped):
            segments = [part for part in candidate.split("/") if part]
            if segments and segments[0] in ROUTES:
                return candidate
        return None
    head, _, rest = text.partition("/")
    if _host(head.rsplit("@", 1)[-1].split(":", 1)[0]) in hosts:
        return remove_dot_segments("/" + rest)
    if head in ROUTES and rest:
        return remove_dot_segments("/" + text)
    return None


def _tokens(text: str):
    for match in _TOKEN.finditer(text or ""):
        token = match.group(0)
        trimmed = token.rstrip(_TRAILING)
        if trimmed:
            yield match.start(), match.start() + len(trimmed), trimmed


def internal_link_refs(text: str, hosts: Optional[Iterable[str]] = None) -> List[LinkTarget]:
    """Every BookStack link left in ``text`` (any host form, relative path or encoding)."""
    hosts = bookstack_hosts() if hosts is None else frozenset(hosts)
    found = []
    for _start, _end, token in _tokens(text):
        path = _token_internal_path(token, hosts)
        if path is not None:
            found.append(parse_internal_path(path))
    return found


def sanitize_text(text: str, hosts: Optional[Iterable[str]] = None) -> str:
    """Replace every URL-like token that points into BookStack with ``[link]``."""
    if not text:
        return text
    hosts = bookstack_hosts() if hosts is None else frozenset(hosts)
    pieces = []
    last = 0
    for start, end, token in _tokens(text):
        if _token_internal_path(token, hosts) is not None:
            pieces.append(text[last:start])
            pieces.append(NEUTRAL)
            last = end
    pieces.append(text[last:])
    return "".join(pieces)


# HTML -------------------------------------------------------------------------------------------------------------

# decide(target) -> the allowed page id a link may keep its text for, or None.
Decider = Callable[[LinkTarget], Optional[int]]


class LinkRewriter:
    def __init__(self, decide: Decider, base_url: str, hosts: Optional[Iterable[str]] = None):
        self.decide = decide
        self.base_url = base_url
        self.hosts = bookstack_hosts() if hosts is None else frozenset(hosts)
        self.kept_pages: List[int] = []
        self._decisions: Dict[LinkTarget, Optional[int]] = {}

    @property
    def targets(self) -> dict:
        """Pages the decider verified, by id (the decider records them as ``decide.targets``)."""
        return getattr(self.decide, "targets", {})

    def _allowed_page(self, target: LinkTarget) -> Optional[int]:
        if target.kind not in _PAGE_KINDS:
            return None
        if target not in self._decisions:
            self._decisions[target] = self.decide(target)
        page_id = self._decisions[target]
        if page_id is not None and page_id not in self.kept_pages:
            self.kept_pages.append(page_id)
        return page_id

    def keeps_text(self, href: str) -> bool:
        kind, path = classify_href(href, self.base_url, self.hosts)
        if kind in {"anchor", "external"}:
            return True
        if kind == "internal" and path is not None:
            return self._allowed_page(parse_internal_path(path)) is not None
        return False

    def html(self, content: str) -> str:
        """Anchors unwrapped (allowed) or replaced by ``[link removed]``; image alt/title sanitised."""
        if not content:
            return content
        soup = BeautifulSoup(content, "html.parser")
        # Innermost anchors first, so a removed outer anchor also removes whatever was nested in it.
        for anchor in reversed(soup.find_all("a")):
            if self.keeps_text(anchor.get("href", "") or ""):
                anchor.unwrap()
            else:
                # The link text goes; an image inside it stays (BookStack links an inserted image to its own file).
                # Its origin is verified on its own before the image or its alt text is used.
                images = [image.extract() for image in anchor.find_all("img")]
                anchor.replace_with(f" {REMOVED} ", *images)
        for image in soup.find_all("img"):
            for attribute in ("alt", "title"):
                if image.get(attribute):
                    image[attribute] = sanitize_text(image[attribute], self.hosts)
        for element in soup.find_all(True):
            # No href, action or other URL attribute survives except an image's src (fetched, never sent as text).
            for attribute in ("href", "action", "formaction", "cite", "longdesc", "data", "poster", "srcset"):
                if attribute in element.attrs:
                    del element.attrs[attribute]
            if element.name != "img" and "src" in element.attrs:
                del element.attrs["src"]
        return str(soup)


def page_ids_of(targets: Iterable[LinkTarget]) -> List[int]:
    return [target.key[0] for target in targets if target.kind == "page_id"]
