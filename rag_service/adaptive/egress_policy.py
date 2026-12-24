"""Central egress policy for every call to an external model provider.

Policy mode (``RAG_EGRESS_POLICY_FILE``) lets BookStack content reach external LLM, embedding and vision
providers unless it is restricted. A page is restricted when its page, chapter or book id is denied, when its
book cannot be resolved, or (``require_ai_tag``) when no ``AI: true`` tag on the page, its chapter or its book
lets it in. The words in a page never decide.

The provider clients call :func:`authorize_outbound` immediately before every HTTP request (including retries
and fallback models). The installed :class:`EgressGuard` checks the exact request body and the page ids the
caller declares against the pages bound for the current request or ingest step.
"""
import contextvars
import html
import json
import logging
import os
import re
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

from adaptive.contracts import PageDocument
from adaptive.denylist import RestrictedIdentifiers, normalize_outbound
from adaptive.internal_links import bookstack_hosts, internal_link_refs

logger = logging.getLogger("EgressPolicy")

_INVISIBLE = re.compile("[­͏؜᠎​-‏‪-‮⁠-⁤﻿]")
_JSON_START = re.compile(r"(?m)^[ \t]*[\[{]")
_PAGE_ID_FIELD = re.compile(r"page_id\\?[\"']?\s*[:=]\s*(-?\d+)")
_BOOK_ID_FIELD = re.compile(r"book_id\\?[\"']?\s*[:=]\s*(-?\d+)")
_CHAPTER_ID_FIELD = re.compile(r"chapter_id\\?[\"']?\s*[:=]\s*(-?\d+)")
# A vision image payload: a base64 data URI of an image type, and nothing else.
_IMAGE_DATA_URI = re.compile(r"data:image/(?:png|jpeg|jpg|gif|webp|bmp|tiff);base64,[A-Za-z0-9+/]+={0,2}", re.IGNORECASE)
_BASE64 = re.compile(r"[A-Za-z0-9+/]+={0,2}")
_IMAGE_MIME = re.compile(r"image/(?:png|jpeg|jpg|gif|webp|bmp|tiff)", re.IGNORECASE)
_CHUNK_ID = re.compile(r"[0-9a-f]{32}_p(-?\d+)s\d+")
_LOCAL_EMBEDDINGS = {"hash-bow", "all-MiniLM-L6-v2"}

# LLM purposes that always carry document content and therefore must name their pages.
DOCUMENT_PURPOSES = frozenset({"evidence_judge", "answer", "approved_answer", "catalog_answer", "clarify_evidence"})
# Purposes whose prompts hold the user's own text and instructions; any page content in them must be declared.
CONVERSATION_PURPOSES = frozenset({"tool_select", "tool_answer", "clarify_answer", "conversation"})
LLM_PURPOSES = DOCUMENT_PURPOSES | CONVERSATION_PURPOSES
# A query embedding of text a model wrote from evidence (e.g. the judge's follow-up query): it declares those pages.
DERIVED_QUERY_PURPOSE = "derived_query"
OUTBOUND_KINDS = frozenset({"llm", "embedding_document", "embedding_query", "vision"})


class EgressDenied(RuntimeError):
    """An outbound provider request was refused before it was sent.

    ``category`` is a short reason safe for logs; messages never carry restricted names.
    """

    def __init__(self, message: str = "", category: str = "refused"):
        super().__init__(message)
        self.category = category


class EgressConfigError(RuntimeError):
    """Provider access is not configured safely."""


def normalize_text(text: Any) -> str:
    return _INVISIBLE.sub("", unicodedata.normalize("NFKC", html.unescape(str(text or ""))))


def _id_set(raw: Any, field: str) -> frozenset:
    if raw is None:
        return frozenset()
    if not isinstance(raw, list) or any(
        isinstance(item, bool) or not isinstance(item, int) or not 1 <= item <= 2**63 - 1 for item in raw
    ):
        raise EgressConfigError(f"Egress policy field deny.{field} must be a list of positive integer ids")
    return frozenset(raw)


@dataclass(frozen=True)
class EgressPolicy:
    book_ids: frozenset
    chapter_ids: frozenset
    page_ids: frozenset
    source: str = ""
    require_ai_tag: bool = False

    @classmethod
    def load(cls, path: str) -> "EgressPolicy":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise EgressConfigError(f"Egress policy file cannot be read: {path}") from exc
        if not isinstance(data, dict) or data.get("version") != 1 or set(data) - {
            "version", "deny", "comment", "require_ai_tag",
        }:
            raise EgressConfigError("Egress policy must be an object with version 1 and a deny section")
        deny = data.get("deny")
        if not isinstance(deny, dict) or set(deny) - {"book_ids", "chapter_ids", "page_ids"}:
            raise EgressConfigError("Egress policy deny section accepts book_ids, chapter_ids and page_ids")
        require_ai_tag = data.get("require_ai_tag", False)
        if not isinstance(require_ai_tag, bool):
            raise EgressConfigError("Egress policy field require_ai_tag must be true or false")
        policy = cls(
            book_ids=_id_set(deny.get("book_ids"), "book_ids"),
            chapter_ids=_id_set(deny.get("chapter_ids"), "chapter_ids"),
            page_ids=_id_set(deny.get("page_ids"), "page_ids"),
            source=str(path),
            require_ai_tag=require_ai_tag,
        )
        if not (policy.book_ids or policy.chapter_ids or policy.page_ids):
            raise EgressConfigError("Egress policy must deny at least one book, chapter or page")
        return policy

    def location_restriction(self, page_id: int, book_id: int, chapter_id: int) -> Optional[str]:
        """Restriction from where a page lives: its own id, its book and its chapter."""
        if page_id <= 0:
            return "not_bookstack"
        if page_id in self.page_ids:
            return "denied_page"
        if book_id <= 0:
            return "unresolved_book"
        if book_id in self.book_ids:
            return "denied_book"
        if chapter_id in self.chapter_ids:
            return "denied_chapter"
        return None

    def restriction(self, page: PageDocument) -> Optional[str]:
        reason = self.location_restriction(page.page_id, page.book_id, page.chapter_id)
        if reason is not None:
            return reason
        if self.require_ai_tag and page.ai_allowed is not True:
            return "no_ai_tag"
        if any(
            self.location_restriction(origin.page_id, origin.book_id, origin.chapter_id) is not None
            for origin in page.image_origins
        ):
            return "denied_image_origin"
        if any(
            self.location_restriction(target.page_id, target.book_id, target.chapter_id) is not None
            for target in page.linked_pages
        ):
            return "denied_link_target"
        if any(
            self.location_restriction(target.page_id, target.book_id, target.chapter_id) is not None
            for target in page.included_pages
        ):
            return "denied_include"
        return None

    def allows(self, page: PageDocument) -> bool:
        return self.restriction(page) is None

    def summary(self) -> Dict[str, Any]:
        return {
            "mode": "policy",
            "denied_book_ids": len(self.book_ids),
            "denied_chapter_ids": len(self.chapter_ids),
            "denied_page_ids": len(self.page_ids),
            "require_ai_tag": self.require_ai_tag,
        }


@dataclass(frozen=True)
class BoundPage:
    """Where a verified page lives; the guard re-checks it against the policy on every request."""

    page_id: int
    book_id: int
    chapter_id: int = 0


def _bound_page(page: Any) -> BoundPage:
    if isinstance(page, BoundPage):
        return page
    if isinstance(page, PageDocument):
        return BoundPage(int(page.page_id), int(page.book_id), int(page.chapter_id))
    raise TypeError("A binding grants verified pages (PageDocument or BoundPage), not bare ids")


class EgressBinding:
    """Pages verified for the current request or ingest step.

    ``admit`` decides each page once (for a request: stored snapshot plus live BookStack metadata under the
    policy) and caches the result, so retries and later calls reuse the same decision. It returns the verified
    page (or None); the binding keeps the page's book and chapter for the guard.
    """

    def __init__(
        self,
        admit: Optional[Callable[[int], Any]] = None,
        *,
        recheck: Optional[Callable[[int], Any]] = None,
        recheck_catalog: Optional[Callable[[List[int]], Iterable[int]]] = None,
        preload: Optional[Callable[[List[int]], None]] = None,
    ):
        self._admit = admit
        # Reads the live pages of one verification together, so the page-by-page decisions do not wait in turn.
        self._preload = preload
        # Retries and fallback models re-verify every declared page live; nothing is reused from the cache.
        self._recheck = recheck or admit
        self._recheck_catalog = recheck_catalog
        self.bound: Dict[int, Optional[BoundPage]] = {}
        self.cache: Dict[str, Any] = {}
        # Catalog grants are separate: they cover only catalog_answer requests and never bind a page's content.
        self.catalog: Dict[int, BoundPage] = {}
        self.provider_failed = False
        self.denied = False
        self.verification_failed = False

    def grant(self, pages: Iterable[Any]) -> None:
        for page in pages:
            bound = _bound_page(page)
            self.bound[bound.page_id] = bound

    def grant_catalog(self, pages: Iterable[Any]) -> None:
        for page in pages:
            bound = _bound_page(page)
            self.catalog[bound.page_id] = bound

    @property
    def catalog_page_ids(self) -> set:
        return set(self.catalog)

    def catalog_page(self, page_id: int) -> Optional[BoundPage]:
        return self.catalog.get(int(page_id))

    def admit(self, page_ids: Iterable[int]) -> set:
        allowed = set()
        page_ids = list(dict.fromkeys(int(item) for item in page_ids))
        if self._preload is not None:
            self._preload([page_id for page_id in page_ids if page_id not in self.bound])
        for page_id in page_ids:
            if page_id not in self.bound:
                try:
                    verified = self._admit(page_id) if self._admit is not None else None
                except Exception:
                    self.bound[page_id] = None
                    raise
                self.bound[page_id] = (
                    _bound_page(verified) if verified is not None and verified is not False
                    and getattr(verified, "page_id", None) == page_id else None
                )
            if self.bound[page_id] is not None:
                allowed.add(page_id)
        return allowed

    @property
    def can_recheck(self) -> bool:
        return self._recheck is not None

    def reverify(self, page_ids: Iterable[int], *, catalog: bool = False) -> bool:
        """Re-run the live check, uncached, for every bound page among ``page_ids``. False denies the call.

        Called before every outbound document-bearing call: live reads are shared only within this one check.
        Pages that were never bound are left to the caller's binding check.
        """
        self.cache.pop("live", None)
        self.cache.pop("catalog", None)
        catalog_ids = []
        page_ids = list(dict.fromkeys(int(item) for item in page_ids))
        if self._preload is not None:
            self._preload([page_id for page_id in page_ids if self.bound.get(page_id) is not None])
        for page_id in page_ids:
            if self.bound.get(page_id) is not None:
                if self._recheck is None:
                    return False
                try:
                    verified = self._recheck(page_id)
                except Exception:
                    verified = None
                fresh = (
                    _bound_page(verified) if verified is not None and verified is not False
                    and getattr(verified, "page_id", None) == page_id else None
                )
                self.bound[page_id] = fresh
                if fresh is None:
                    return False
            elif catalog and page_id in self.catalog:
                catalog_ids.append(page_id)
        if catalog_ids:
            if self._recheck_catalog is None:
                return False
            try:
                still = {int(item) for item in self._recheck_catalog(catalog_ids)}
            except Exception:
                still = set()
            for page_id in catalog_ids:
                if page_id not in still:
                    self.catalog.pop(page_id, None)
            if set(catalog_ids) - still:
                return False
        return True

    def bound_page(self, page_id: int) -> Optional[BoundPage]:
        return self.bound.get(int(page_id))

    def is_bound(self, page_id: int) -> bool:
        return self.bound_page(page_id) is not None


_BINDING: contextvars.ContextVar[Optional[EgressBinding]] = contextvars.ContextVar("egress_binding", default=None)


@contextmanager
def bind_egress(binding: Optional[EgressBinding]):
    token = _BINDING.set(binding)
    try:
        yield binding
    finally:
        _BINDING.reset(token)


def current_binding() -> Optional[EgressBinding]:
    return _BINDING.get()


def _is_inline_image(value: Any) -> bool:
    if not isinstance(value, Mapping) or set(value) - {"mime_type", "mimeType", "data"}:
        return False
    mime = value.get("mime_type", value.get("mimeType"))
    data = value.get("data")
    return (
        isinstance(mime, str) and bool(_IMAGE_MIME.fullmatch(mime))
        and isinstance(data, str) and bool(_BASE64.fullmatch(data))
    )


def _strings(value: Any, images: bool = False) -> Iterator[str]:
    """Every text leaf of a request body. Only vision bodies may carry image bytes, which are not text."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if images and key == "image_url" and isinstance(item, str) and _IMAGE_DATA_URI.fullmatch(item):
                continue
            if images and key in {"inline_data", "inlineData"} and _is_inline_image(item):
                continue
            yield str(key)
            yield from _strings(item, images)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item, images)
    elif value is not None and not isinstance(value, (bool, int, float)):
        yield str(value)


def _referenced_ids(value: Any, texts: Sequence[str], field: str, pattern: re.Pattern) -> set:
    found = set()

    def walk(item: Any) -> None:
        if isinstance(item, Mapping):
            raw = item.get(field)
            if isinstance(raw, int) and not isinstance(raw, bool):
                found.add(raw)
            for child in item.values():
                walk(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                walk(child)

    walk(value)
    for text in texts:
        found.update(int(match) for match in pattern.findall(text))
    return found


def _referenced_page_ids(value: Any, texts: Sequence[str]) -> set:
    found = _referenced_ids(value, texts, "page_id", _PAGE_ID_FIELD)
    for text in texts:
        found.update(int(match) for match in _CHUNK_ID.findall(text))
    return found


class _Pairs(list):
    """The members of a JSON object; a repeated key keeps every value."""


_JSON = json.JSONDecoder(object_pairs_hook=_Pairs)


def _json_leaves(value: Any) -> Iterator[str]:
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            yield item
        elif isinstance(item, _Pairs):
            for key, child in item:
                stack.extend((key, child))
        elif isinstance(item, list):
            stack.extend(item)


def _split_json(text: str) -> Tuple[str, List[str]]:
    """The text outside the JSON values that start a line, and the decoded strings inside them. Text that is
    not valid JSON stays as it is."""
    plain, leaves, position = [], [], 0
    for match in _JSON_START.finditer(text):
        start = match.end() - 1
        if start < position:
            continue
        try:
            value, end = _JSON.raw_decode(text, start)
        except (ValueError, RecursionError):
            continue
        plain.append(text[position:start])
        leaves.extend(_json_leaves(value))
        position = end
    plain.append(text[position:])
    return "\n".join(plain), leaves


def _link_texts(text: str) -> Iterator[str]:
    """What a link check has to read. In JSON a line break is written as a backslash and an n, and a link check
    reads a backslash as a slash, so "pages" at the end of a line looked like the link pages/n. JSON is therefore
    decoded first. A decoded string is checked as it is, and once more decoded if it holds JSON itself."""
    plain, leaves = _split_json(text)
    yield plain
    for leaf in leaves:
        yield leaf
        inner_plain, inner = _split_json(leaf)
        if inner:
            yield inner_plain
            yield from inner


class EgressGuard:
    """Checks every outbound body. ``require_denylist`` (the service) refuses everything until the restricted
    identifiers were loaded from BookStack; unit tests may run without them."""

    def __init__(self, policy: EgressPolicy, *, require_denylist: bool = False):
        self.policy = policy
        self.require_denylist = require_denylist
        self.denylist = RestrictedIdentifiers()
        self.denylist._add((), (), policy.page_ids)

    def authorize(
        self, kind: str, purpose: str, body: Any, page_ids: Optional[Sequence[int]], *, attempt: int = 0,
    ) -> None:
        if kind not in OUTBOUND_KINDS:
            raise EgressDenied(f"unknown outbound kind {kind}", "kind")
        declared = {int(page_id) for page_id in (page_ids or [])}
        texts = list(_strings(body, images=kind == "vision"))
        normalized = [normalize_outbound(text) for text in texts]
        if self.require_denylist and not self.denylist.loaded:
            raise EgressDenied(f"{kind}/{purpose}: restricted identifiers are not loaded", "denylist_unavailable")
        for text in normalized:
            category = self.denylist.find(text)
            if category is not None:
                raise EgressDenied(f"{kind}/{purpose}: {category} in outbound request", category)
        hosts = bookstack_hosts()
        links = [
            target for text in texts for part in _link_texts(text)
            for target in internal_link_refs(normalize_outbound(part), hosts)
        ]
        if any(target.kind != "page_id" or target.key[0] not in declared for target in links):
            # Stored text never keeps internal links; one here is unresolved or points at an undeclared page.
            raise EgressDenied(
                f"{kind}/{purpose}: internal link to an undeclared or unresolved BookStack entity", "internal_link",
            )
        if kind == "embedding_query":
            if not declared:
                return
            if purpose != DERIVED_QUERY_PURPOSE:
                raise EgressDenied("query embeddings must not carry page ids", "query_page_ids")
        if kind == "llm" and purpose not in LLM_PURPOSES:
            raise EgressDenied(f"llm purpose {purpose!r} is not allowed in policy mode", "purpose")
        if not declared and (kind != "llm" or purpose in DOCUMENT_PURPOSES):
            raise EgressDenied(f"{kind}/{purpose}: document content without page ids", "undeclared")
        if any(page_id <= 0 or page_id in self.policy.page_ids for page_id in declared):
            raise EgressDenied(f"{kind}/{purpose}: restricted page id", "restricted_page")
        binding = current_binding()
        if declared and (binding is not None and binding.can_recheck or attempt > 0):
            # Every document-bearing call re-verifies its pages live: nothing is reused from an earlier call.
            catalog = kind == "llm" and purpose == "catalog_answer"
            if binding is None or not binding.can_recheck or not binding.reverify(declared, catalog=catalog):
                raise EgressDenied(f"{kind}/{purpose}: live re-verification failed", "reverify")
        if kind == "llm":
            referenced = _referenced_page_ids(body, texts)
            if referenced - declared:
                raise EgressDenied(f"{kind}/{purpose}: undeclared page content")
            if purpose == "catalog_answer" and (
                binding is None or not all(binding.is_bound(page_id) for page_id in referenced)
            ):
                # A catalog grant vouches for book names and counts, never for a page's own content.
                raise EgressDenied(f"{kind}/{purpose}: page content not bound to a current policy-allowed revision")
        if not declared:
            if kind == "llm" and (
                _referenced_ids(body, texts, "book_id", _BOOK_ID_FIELD)
                or _referenced_ids(body, texts, "chapter_id", _CHAPTER_ID_FIELD)
            ):
                raise EgressDenied(f"{kind}/{purpose}: undeclared book or chapter content")
            return
        def resolve(page_id: int) -> Optional[BoundPage]:
            if binding is None:
                return None
            page = binding.bound_page(page_id)
            if page is None and kind == "llm" and purpose == "catalog_answer":
                page = binding.catalog_page(page_id)
            return page

        bound = [resolve(page_id) for page_id in declared]
        if any(page is None for page in bound):
            raise EgressDenied(f"{kind}/{purpose}: page not bound to a current policy-allowed revision")
        for page in bound:
            if self.policy.location_restriction(page.page_id, page.book_id, page.chapter_id) is not None:
                raise EgressDenied(f"{kind}/{purpose}: restricted book or chapter")
        if kind == "llm":
            books = {page.book_id for page in bound}
            chapters = {page.chapter_id for page in bound} | {0}
            if (
                _referenced_ids(body, texts, "book_id", _BOOK_ID_FIELD) - books
                or _referenced_ids(body, texts, "chapter_id", _CHAPTER_ID_FIELD) - chapters
            ):
                raise EgressDenied(f"{kind}/{purpose}: undeclared book or chapter content")


_GUARD: Optional[EgressGuard] = None
# "policy" or "revision_manifest" once configure_egress chose a protection mode; anything else refuses egress.
_MODE: Optional[str] = None
# Test-only escape hatch for unit tests of provider clients that do not exercise egress. Never set in production.
_UNGUARDED_FOR_TESTS = False


def install_guard(guard: Optional[EgressGuard]) -> None:
    global _GUARD, _MODE
    _GUARD = guard
    _MODE = "policy" if guard is not None else None


def allow_unguarded_egress_for_tests(enabled: bool = True) -> None:
    """Only the test suite calls this; the service and CLI always go through configure_egress."""
    global _UNGUARDED_FOR_TESTS
    _UNGUARDED_FOR_TESTS = bool(enabled)


def active_guard() -> Optional[EgressGuard]:
    return _GUARD


_DERIVED_FROM: contextvars.ContextVar[Optional[tuple]] = contextvars.ContextVar("egress_derived_from", default=None)


@contextmanager
def derived_from(page_ids: Iterable[int]):
    """Query embeddings made inside this block embed text a model wrote after seeing these pages (adds to any
    enclosing block: a follow-up written from evidence while a page is open declares both)."""
    outer = set(_DERIVED_FROM.get() or ())
    token = _DERIVED_FROM.set(tuple(sorted(outer | {int(page_id) for page_id in page_ids})))
    try:
        yield
    finally:
        _DERIVED_FROM.reset(token)


def authorize_outbound(
    kind: str, purpose: str, body: Any, page_ids: Optional[Sequence[int]] = None, *, attempt: int = 0,
) -> None:
    """Called by every provider client right before it sends a request.

    ``attempt`` counts earlier attempts of the same call (HTTP retry, larger-cap retry, fallback model). With a
    live binding every call re-verifies its declared pages; without one, only a first attempt may go out.
    """
    derived = _DERIVED_FROM.get()
    if kind == "embedding_query" and not page_ids and derived:
        purpose, page_ids = DERIVED_QUERY_PURPOSE, list(derived)
    guard = _GUARD
    if guard is None:
        if _MODE == "revision_manifest" or _UNGUARDED_FOR_TESTS:
            return
        logger.warning("Outbound provider request refused: egress protection is not configured")
        raise EgressDenied("egress protection is not configured; external providers are disabled")
    try:
        guard.authorize(kind, purpose, body, page_ids, attempt=attempt)
    except EgressDenied as exc:
        logger.warning("Outbound provider request refused: %s", exc)
        raise


@dataclass
class EgressSetup:
    settings: Any
    approvals: Any = None
    policy: Optional[EgressPolicy] = None

    @property
    def mode(self) -> str:
        if self.policy is not None:
            return "policy"
        return "revision_manifest" if self.approvals is not None else "none"


def external_provider_configured(settings: Any, env: Mapping[str, str]) -> bool:
    keys = any(str(env.get(name) or "").strip() for name in ("GEMINI_API_KEY", "OPENAI_API_KEY"))
    return keys or settings.embedding_model_id not in _LOCAL_EMBEDDINGS


def configure_egress(settings: Any, env: Optional[Mapping[str, str]] = None) -> EgressSetup:
    """Select exactly one protection mode and install the matching outbound guard."""
    global _MODE
    env = os.environ if env is None else env
    policy_path = str(env.get("RAG_EGRESS_POLICY_FILE") or "").strip()
    manifest_path = str(env.get("RAG_APPROVED_REVISIONS_FILE") or "").strip()
    if policy_path and manifest_path:
        raise EgressConfigError("Set RAG_EGRESS_POLICY_FILE or RAG_APPROVED_REVISIONS_FILE, not both")
    if manifest_path:
        from adaptive.revision_approval import configure_approvals

        install_guard(None)
        configured, approvals = configure_approvals(settings, manifest_path)
        _MODE = "revision_manifest"
        return EgressSetup(configured, approvals=approvals)
    if policy_path:
        if settings.mode != "on":
            raise EgressConfigError("The egress policy requires ADAPTIVE_RAG=1; legacy and shadow modes are disabled")
        policy = EgressPolicy.load(policy_path)
        configured = replace(
            settings,
            state_dir=os.path.join(settings.state_dir, "egress-policy-v1"),
            chroma_dir=os.path.join(settings.chroma_dir, "egress-policy-v1"),
            adaptive_collection=f"{settings.adaptive_collection}_egress_v1",
            tools_enabled=True,
        )
        install_guard(EgressGuard(policy, require_denylist=True))
        return EgressSetup(configured, policy=policy)
    install_guard(None)
    if external_provider_configured(settings, env):
        raise EgressConfigError(
            "An external AI provider is configured without protection. Set RAG_EGRESS_POLICY_FILE "
            "(or the legacy RAG_APPROVED_REVISIONS_FILE) before starting the service."
        )
    return EgressSetup(settings)
