"""Central egress policy for every call to an external model provider.

Policy mode (``RAG_EGRESS_POLICY_FILE``) lets BookStack content reach external LLM, embedding and vision
providers unless it is restricted. A page is restricted when its page, chapter or book id is denied, when its
book cannot be resolved, or when any of its texts carries a restricted marker.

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
from typing import Any, Callable, Dict, Iterable, Iterator, Mapping, Optional, Sequence

from adaptive.contracts import PageDocument

logger = logging.getLogger("EgressPolicy")

MARKER = re.compile(
    r"(?<!\d)2029(?!\d)|(?<![a-z])fr[\s_-]*zz(?![a-z])|pisa[\s_-]*2029",
    re.IGNORECASE,
)
_INVISIBLE = re.compile("[­͏؜᠎​-‏‪-‮⁠-⁤﻿]")
_PAGE_ID_FIELD = re.compile(r"page_id\\?[\"']?\s*[:=]\s*(-?\d+)")
_CHUNK_ID = re.compile(r"[0-9a-f]{32}_p(-?\d+)s\d+")
_LOCAL_EMBEDDINGS = {"hash-bow", "all-MiniLM-L6-v2"}

# LLM purposes that always carry document content and therefore must name their pages.
DOCUMENT_PURPOSES = frozenset({"evidence_judge", "answer", "approved_answer"})
# Purposes whose prompts hold the user's own text and instructions; any page content in them must be declared.
CONVERSATION_PURPOSES = frozenset({"tool_select", "tool_answer", "clarify_answer", "conversation"})
LLM_PURPOSES = DOCUMENT_PURPOSES | CONVERSATION_PURPOSES
OUTBOUND_KINDS = frozenset({"llm", "embedding_document", "embedding_query", "vision"})


class EgressDenied(RuntimeError):
    """An outbound provider request was refused before it was sent."""


class EgressConfigError(RuntimeError):
    """Provider access is not configured safely."""


def normalize_text(text: Any) -> str:
    return _INVISIBLE.sub("", unicodedata.normalize("NFKC", html.unescape(str(text or ""))))


def has_marker(text: Any) -> bool:
    return bool(MARKER.search(normalize_text(text)))


def _page_texts(page: PageDocument) -> Iterator[str]:
    yield page.name
    yield page.markdown
    if page.text_markdown:
        yield page.text_markdown
    for visual in page.visuals:
        yield visual.label
        yield visual.description
    yield page.book_name
    yield page.chapter_name
    yield from page.shelf_names
    yield page.tags_str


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

    @classmethod
    def load(cls, path: str) -> "EgressPolicy":
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise EgressConfigError(f"Egress policy file cannot be read: {path}") from exc
        if not isinstance(data, dict) or data.get("version") != 1 or set(data) - {"version", "deny", "comment"}:
            raise EgressConfigError("Egress policy must be an object with version 1 and a deny section")
        deny = data.get("deny")
        if not isinstance(deny, dict) or set(deny) - {"book_ids", "chapter_ids", "page_ids"}:
            raise EgressConfigError("Egress policy deny section accepts book_ids, chapter_ids and page_ids")
        policy = cls(
            book_ids=_id_set(deny.get("book_ids"), "book_ids"),
            chapter_ids=_id_set(deny.get("chapter_ids"), "chapter_ids"),
            page_ids=_id_set(deny.get("page_ids"), "page_ids"),
            source=str(path),
        )
        if not (policy.book_ids or policy.chapter_ids or policy.page_ids):
            raise EgressConfigError("Egress policy must deny at least one book, chapter or page")
        return policy

    def restriction(self, page: PageDocument) -> Optional[str]:
        if page.page_id <= 0:
            return "not_bookstack"
        if page.page_id in self.page_ids:
            return "denied_page"
        if page.book_id <= 0:
            return "unresolved_book"
        if page.book_id in self.book_ids:
            return "denied_book"
        if page.chapter_id in self.chapter_ids:
            return "denied_chapter"
        if any(origin in self.page_ids for origin in page.image_origin_page_ids):
            return "denied_image_origin"
        if any(has_marker(text) for text in _page_texts(page)):
            return "marker"
        return None

    def allows(self, page: PageDocument) -> bool:
        return self.restriction(page) is None

    def summary(self) -> Dict[str, Any]:
        return {
            "mode": "policy",
            "denied_book_ids": len(self.book_ids),
            "denied_chapter_ids": len(self.chapter_ids),
            "denied_page_ids": len(self.page_ids),
        }


class EgressBinding:
    """Pages verified for the current request or ingest step.

    ``admit`` decides each page once (for a request: stored snapshot plus live BookStack metadata under the
    policy) and caches the result, so retries and later calls reuse the same decision.
    """

    def __init__(self, admit: Optional[Callable[[int], bool]] = None):
        self._admit = admit
        self.bound: Dict[int, bool] = {}
        self.provider_failed = False
        self.denied = False
        self.verification_failed = False

    def grant(self, page_ids: Iterable[int]) -> None:
        for page_id in page_ids:
            self.bound[int(page_id)] = True

    def admit(self, page_ids: Iterable[int]) -> set:
        allowed = set()
        for page_id in dict.fromkeys(int(item) for item in page_ids):
            if page_id not in self.bound:
                try:
                    self.bound[page_id] = bool(self._admit(page_id)) if self._admit is not None else False
                except Exception:
                    self.bound[page_id] = False
                    raise
            if self.bound[page_id]:
                allowed.add(page_id)
        return allowed

    def is_bound(self, page_id: int) -> bool:
        return self.bound.get(int(page_id), False)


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


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        # Image bytes are not text; a base64 payload can contain any digit sequence.
        if not value.startswith("data:"):
            yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if key in {"inline_data", "inlineData"}:
                continue
            yield str(key)
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)
    elif value is not None and not isinstance(value, (bool, int, float)):
        yield str(value)


def _referenced_page_ids(value: Any, texts: Sequence[str]) -> set:
    found = set()

    def walk(item: Any) -> None:
        if isinstance(item, Mapping):
            raw = item.get("page_id")
            if isinstance(raw, int) and not isinstance(raw, bool):
                found.add(raw)
            for child in item.values():
                walk(child)
        elif isinstance(item, (list, tuple)):
            for child in item:
                walk(child)

    walk(value)
    for text in texts:
        found.update(int(match) for match in _PAGE_ID_FIELD.findall(text))
        found.update(int(match) for match in _CHUNK_ID.findall(text))
    return found


class EgressGuard:
    def __init__(self, policy: EgressPolicy):
        self.policy = policy

    def authorize(self, kind: str, purpose: str, body: Any, page_ids: Optional[Sequence[int]]) -> None:
        if kind not in OUTBOUND_KINDS:
            raise EgressDenied(f"unknown outbound kind {kind}")
        declared = {int(page_id) for page_id in (page_ids or [])}
        texts = list(_strings(body))
        if any(has_marker(text) for text in texts):
            raise EgressDenied(f"{kind}/{purpose}: restricted marker in outbound request")
        if kind == "embedding_query":
            if declared:
                raise EgressDenied("query embeddings must not carry page ids")
            return
        if kind == "llm" and purpose not in LLM_PURPOSES:
            raise EgressDenied(f"llm purpose {purpose!r} is not allowed in policy mode")
        if not declared and (kind != "llm" or purpose in DOCUMENT_PURPOSES):
            raise EgressDenied(f"{kind}/{purpose}: document content without page ids")
        if any(page_id <= 0 or page_id in self.policy.page_ids for page_id in declared):
            raise EgressDenied(f"{kind}/{purpose}: restricted page id")
        if kind == "llm":
            undeclared = _referenced_page_ids(body, texts) - declared
            if undeclared:
                raise EgressDenied(f"{kind}/{purpose}: undeclared page content")
        if declared:
            binding = current_binding()
            if binding is None or not all(binding.is_bound(page_id) for page_id in declared):
                raise EgressDenied(f"{kind}/{purpose}: page not bound to a current policy-allowed revision")


_GUARD: Optional[EgressGuard] = None


def install_guard(guard: Optional[EgressGuard]) -> None:
    global _GUARD
    _GUARD = guard


def active_guard() -> Optional[EgressGuard]:
    return _GUARD


def authorize_outbound(kind: str, purpose: str, body: Any, page_ids: Optional[Sequence[int]] = None) -> None:
    """Called by every provider client right before it sends a request."""
    guard = _GUARD
    if guard is None:
        return
    try:
        guard.authorize(kind, purpose, body, page_ids)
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
    env = os.environ if env is None else env
    policy_path = str(env.get("RAG_EGRESS_POLICY_FILE") or "").strip()
    manifest_path = str(env.get("RAG_APPROVED_REVISIONS_FILE") or "").strip()
    if policy_path and manifest_path:
        raise EgressConfigError("Set RAG_EGRESS_POLICY_FILE or RAG_APPROVED_REVISIONS_FILE, not both")
    if manifest_path:
        from adaptive.revision_approval import configure_approvals

        install_guard(None)
        configured, approvals = configure_approvals(settings, manifest_path)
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
        install_guard(EgressGuard(policy))
        return EgressSetup(configured, policy=policy)
    install_guard(None)
    if external_provider_configured(settings, env):
        raise EgressConfigError(
            "An external AI provider is configured without protection. Set RAG_EGRESS_POLICY_FILE "
            "(or the legacy RAG_APPROVED_REVISIONS_FILE) before starting the service."
        )
    return EgressSetup(settings)
