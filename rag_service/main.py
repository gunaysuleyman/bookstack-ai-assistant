import hashlib
import hmac
import json
import logging
import os
import re
import threading
import time
import uuid
from typing import Annotated, Any, Dict, List, Optional
from urllib.parse import urlparse

import httpx
from anyio import to_thread
from fastapi import FastAPI, Header, HTTPException, Path, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from adaptive.auth import AuthFailure, assert_fresh, scope_from_payload, service_token_ok, verify_signed_payload
from adaptive.config import load_settings, manifest
from adaptive.contracts import AuthorizationScope
from adaptive.egress_policy import LLM_PURPOSES, active_guard, configure_egress, external_provider_configured
from adaptive.embeddings import build_embedding
from adaptive.engine import AdaptiveEngine, ApprovedAnswerUnavailable
from adaptive.failure_log import add_log_file, note_warnings, question_warnings
from adaptive.hybrid import VectorSearchUnavailable
from adaptive.language import fixed_text
from adaptive.indexer import Indexer
from adaptive.jobs import apply_page_job
from adaptive.policy_cleanup import cleanup_unpublished, image_origin_pages, requeue_stale_dependents
from adaptive.progress import steps_of, track_progress
from adaptive.request_limits import (
    RequestDeadlineExceeded, SearchAdmission, SearchQueueFull, bind_request_deadline, remaining_request_seconds,
)
from adaptive.revision_approval import has_restricted_marker
from adaptive.sources import DocumentId, SourceAdapter, SourceDocument, SourceGrant
from adaptive.store import StateStore
from adaptive.vector_index import VectorIndex
from adaptive.worker import IndexWorker
from adaptive.provider import collect_turn_usages, complete_llm, summarize_turn
from rag_engine import RAGEngine
from sync import BookStackSync, DenylistIncomplete

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("RAGService")


class _MaskUrlToken(logging.Filter):
    """BookStack can only send the webhook token in the URL; uvicorn would write that URL to the access log."""

    _TOKEN = re.compile(r"([?&]token=)[^&\s]*", re.IGNORECASE)

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.args, tuple):
            record.args = tuple(
                self._TOKEN.sub(r"\1***", item) if isinstance(item, str) else item for item in record.args
            )
        return True


class _SkipProgressRequests(logging.Filter):
    """The chat box asks for the current step more than once a second; those lines would bury the others."""

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        return not (
            isinstance(args, tuple) and len(args) == 5
            and args[1] == "GET" and str(args[2]).endswith("/api/ai-search") and args[4] == 200
        )


logging.getLogger("uvicorn.access").addFilter(_MaskUrlToken())
logging.getLogger("uvicorn.access").addFilter(_SkipProgressRequests())
note_warnings()
if os.getenv("RAG_LOG_DIR", "").strip():
    add_log_file(os.environ["RAG_LOG_DIR"].strip())

# Exactly one protection mode: the egress policy, the legacy revision manifest, or no external provider at all.
egress_setup = configure_egress(load_settings())
settings, approvals, egress_policy = egress_setup.settings, egress_setup.approvals, egress_setup.policy
if egress_policy is not None:
    # httpx logs every request URL at INFO; slug lookups would put restricted slugs into the service log.
    logging.getLogger("httpx").setLevel(logging.WARNING)
guarded = approvals is not None or egress_policy is not None
search_admission = (
    SearchAdmission(settings.max_active_searches, settings.max_queued_searches)
    if settings.mode == "on" and settings.max_active_searches else None
)
app = FastAPI(
    title="BookStack AI / RAG Service",
    version="1.1.0",
    description="Permission-bounded RAG for BookStack",
)


rag_engine = (
    # Guarded modes never answer from the legacy collection; it gets a local embedding so it cannot call out.
    RAGEngine(embedding_fn=build_embedding("hash-bow"), chroma_dir=settings.chroma_dir)
    if guarded else RAGEngine()
)
def _build_sync(engine, active_settings, active_approvals, policy) -> BookStackSync:
    # Policy mode describes images only when the visual index is on; the manifest mode never sends images.
    text_only = policy is not None and not active_settings.visual_index
    return BookStackSync(engine, active_approvals, text_only=text_only, policy=policy)


sync_engine = _build_sync(rag_engine, settings, approvals, egress_policy)
state_store = StateStore(os.path.join(settings.state_dir, "rag_state.sqlite"))
adaptive_engine: Optional[AdaptiveEngine] = None
adaptive_indexer: Optional[Indexer] = None
index_worker: Optional[IndexWorker] = None


def _build_adaptive() -> None:
    global adaptive_engine, adaptive_indexer
    if settings.mode == "off" and not settings.adaptive_indexing:
        return
    embedding = build_embedding(settings.embedding_model_id)
    vectors = VectorIndex(settings.chroma_dir, settings.adaptive_collection, embedding)
    adaptive_indexer = Indexer(
        state_store, vectors, settings, approvals, policy=egress_policy,
        live_loader=_live_page_metadata if egress_policy is not None else None,
    )
    page_loader = sync_engine.load_page if egress_policy is None else _live_page_metadata
    adaptive_engine = AdaptiveEngine(
        state_store, vectors, settings, llm=_adaptive_llm, approvals=approvals, page_loader=page_loader,
        policy=egress_policy, catalog_loader=_live_catalog if egress_policy is not None else None,
    )


def _live_catalog():
    return sync_engine.live_catalog(remaining_request_seconds(10.0))


def _live_page_metadata(page_id: int, timeout: float = 3.0, shared_reads: Optional[dict] = None):
    # Live binding reads text and parents only; it never fetches or describes images.
    return sync_engine.load_page(page_id, timeout, with_images=False, shared_reads=shared_reads)


_REASONING_EFFORTS = {"none", "minimal", "low", "medium", "high", "xhigh"}


def parse_step_reasoning(raw: str) -> Dict[str, str]:
    """``evidence_judge=low,tool_select=low``: reasoning effort for single model steps; the others keep the global one."""
    steps: Dict[str, str] = {}
    for item in (raw or "").split(","):
        if not item.strip():
            continue
        purpose, _, effort = (part.strip() for part in item.partition("="))
        if purpose not in LLM_PURPOSES or effort.lower() not in _REASONING_EFFORTS:
            raise ValueError(f"REASONING_OPENAI_STEPS has an unknown step or effort: {item.strip()!r}")
        steps[purpose] = effort.lower()
    return steps


STEP_REASONING = parse_step_reasoning(os.getenv("REASONING_OPENAI_STEPS", ""))


def _adaptive_llm(system_instruction: str, user_prompt: str, purpose: str, **kwargs):
    if approvals is not None and (
        purpose != "approved_answer" or kwargs.get("contents") or has_restricted_marker(user_prompt)
    ):
        raise RuntimeError("Model request is outside the revision approval path")
    if settings.answer_mode == "extractive" and purpose in {"answer", "tool_select", "tool_answer", "catalog_answer"}:
        raise RuntimeError("extractive mode")
    if rag_engine.provider not in {"gemini", "openai"}:
        raise ValueError(f"Unsupported AI_PROVIDER: {rag_engine.provider}")
    result = complete_llm(
        provider=rag_engine.provider,
        model=rag_engine.gemini_model,
        fallbacks=[] if purpose == "approved_answer" else rag_engine.gemini_fallbacks,
        api_key=rag_engine.gemini_key,
        openai_model=rag_engine.openai_model,
        openai_key=rag_engine.openai_key,
        reasoning_effort=STEP_REASONING.get(purpose, rag_engine.openai_reasoning),
        system_instruction=system_instruction,
        user_prompt=user_prompt,
        purpose=purpose,
        timeout_s=float(os.getenv("LLM_TIMEOUT_SECONDS", "90" if rag_engine.openai_reasoning else "30")),
        max_retries=0 if purpose in {"tool_select", "tool_answer", "approved_answer"} else 2,
        contents=kwargs.get("contents"),
        tools=kwargs.get("tools"),
        tool_config=kwargs.get("tool_config"),
        max_output_tokens=settings.output_reserve_tokens,
        egress_page_ids=kwargs.get("page_ids"),
    )
    rag_engine.last_usage = result.usage
    return result


class ChatMessage(BaseModel):
    role: str = Field(max_length=20)
    content: str = Field(max_length=4000)


class SearchQuery(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: Optional[int] = Field(default=None, ge=1, le=50)
    current_page: Optional[Dict[str, Any]] = None
    user_token: Optional[Dict[str, Any]] = None
    history: Optional[List[ChatMessage]] = Field(default=None, max_length=12)
    total_session_turns: Optional[int] = Field(default=None, ge=0, le=100)


class ScopeRegistration(BaseModel):
    user_id: int | str
    is_admin: bool
    can_use_ai: bool
    roles: List[str] = Field(default_factory=list)
    allowed_page_ids: Optional[List[Annotated[int, Field(strict=True, gt=0, le=2**63 - 1)]]] = None
    ts: int


def _require_service(token: Optional[str]) -> None:
    if not service_token_ok(token, settings.service_secret):
        raise HTTPException(status_code=401, detail="Invalid or missing service token")


def _source_adapter(source: str, presented: Optional[str]) -> SourceAdapter:
    if egress_policy is not None:
        raise HTTPException(status_code=403, detail="External sources are disabled by the egress policy")
    if approvals is not None:
        raise HTTPException(status_code=403, detail="Only approved BookStack revisions are supported")
    try:
        configured = json.loads(os.getenv("RAG_SOURCE_TOKENS") or "{}")
    except ValueError as exc:
        raise HTTPException(status_code=503, detail="Invalid source token configuration") from exc
    if not isinstance(configured, dict) or any(
        not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", name)
        or name == "bookstack" or not isinstance(token, str) or not token
        or token in {settings.service_secret, settings.webhook_secret}
        for name, token in configured.items()
    ) or len(set(configured.values())) != len(configured):
        raise HTTPException(status_code=503, detail="Invalid source token configuration")
    if not service_token_ok(presented, configured.get(source, "")):
        raise HTTPException(status_code=401, detail="Invalid or missing source token")
    return SourceAdapter(state_store, source)


def _require_source_indexing() -> None:
    if settings.mode != "on" or not settings.adaptive_indexing or adaptive_indexer is None:
        raise HTTPException(status_code=409, detail="Source writes require adaptive search and indexing")


def _bookstack_scope(scope: AuthorizationScope) -> AuthorizationScope:
    ids = scope.allowed_page_ids
    if ids is not None and any(page_id <= 0 for page_id in ids):
        raise AuthFailure(403, "Invalid BookStack page scope")
    return scope.model_copy(update={"source_namespace": "bookstack"})


def resolve_scope(user_token: Optional[Dict[str, Any]]) -> AuthorizationScope:
    if not user_token:
        raise AuthFailure(401, "Missing user security token")
    scope_ref = user_token.get("scope_ref")
    if isinstance(scope_ref, str) and scope_ref:
        scope = state_store.get_scope(scope_ref)
        if scope is None:
            raise AuthFailure(403, "Security token expired")
        if not scope.can_use_ai:
            raise AuthFailure(403, "AI Assistant is not enabled for your user role.")
        if scope.source_namespace not in (None, "bookstack"):
            if settings.mode != "on" or adaptive_engine is None:
                raise AuthFailure(403, "Source scopes require adaptive search")
            return scope
        return _bookstack_scope(scope)
    return _bookstack_scope(verify_signed_payload(
        user_token,
        settings.service_secret,
        settings.token_ttl_seconds,
        skew_seconds=settings.clock_skew_seconds,
    ))


def _current_page_for_request(current_page: Optional[dict], scope: AuthorizationScope) -> Optional[dict]:
    if not current_page:
        return None
    if scope.source_namespace == "bookstack":
        value = current_page.get("page_id")
        if isinstance(value, bool) or not isinstance(value, (int, str)) or not str(value).isascii() or not str(value).isdecimal():
            return None
        try:
            page_id = int(value)
        except ValueError:
            return None
        if not 1 <= page_id <= 2**63 - 1 or not scope.allows(page_id):
            return None
        state = state_store.get_page_state(page_id)
        if state is None or state["status"] != "published":
            return None
        # Title and URL come from the index; client-supplied values are ignored.
        return {"page_id": page_id, "title": state["title"] or "", "url": state["url"] or "", "is_page": True}
    document_id = current_page.get("document_id")
    if not isinstance(document_id, str) or not scope.source_namespace:
        return None
    page_id = state_store.source_page_id(scope.source_namespace, document_id)
    if not scope.allows(page_id):
        return None
    page = state_store.get_page_state(page_id)
    if page is None or page["status"] != "published":
        return None
    return {"page_id": page_id, "title": page["title"], "url": page["url"], "is_page": True}


def _context_usage(payload: SearchQuery, history_dicts: List[dict], answer: str, extra: Optional[dict] = None) -> dict:
    client_turns = payload.total_session_turns or 0
    history_turns = (len(history_dicts) // 2) + 1
    turn_count = max(client_turns, history_turns)
    history_chars = sum(len(item["content"]) for item in history_dicts)
    est_tokens = (len(payload.query) + history_chars + len(answer)) // 4
    max_turns = int(os.getenv("MAX_RECOMMENDED_TURNS", "5"))
    usage = {
        "turn_count": turn_count,
        "estimated_tokens": est_tokens,
        "actual_tokens": None,
        "max_recommended_turns": max_turns,
        "suggest_new_chat": bool(turn_count >= max_turns or est_tokens >= 3500),
    }
    if extra:
        if extra.get("estimated_tokens") is not None:
            usage["estimated_tokens"] = extra["estimated_tokens"]
        usage["actual_tokens"] = extra.get("actual_tokens")
        usage["extra_rounds"] = extra.get("extra_rounds", 0)
        usage["stop_reason"] = extra.get("stop_reason")
    return usage


def _public_result(result: dict, payload: SearchQuery, history_dicts: List[dict]) -> dict:
    extra = result.get("context_meta") or {
        "estimated_tokens": result.get("estimated_tokens"),
        "actual_tokens": result.get("actual_tokens"),
        "extra_rounds": result.get("extra_rounds", 0),
        "stop_reason": result.get("stop_reason"),
    }
    body = {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", []),
        "context_usage": _context_usage(payload, history_dicts, result.get("answer", ""), extra),
    }
    return body


def _handle_job(job) -> None:
    if egress_policy is not None:
        _handle_policy_job(job)
        return
    if approvals is not None:
        if adaptive_indexer is None or not settings.adaptive_indexing:
            raise RuntimeError("Revision approval jobs require adaptive indexing")
        if job.page_id < 0:
            raise RuntimeError("Revision approvals accept only BookStack pages")
        if job.event in {"page_upsert", "page_delete"}:
            apply_page_job(job, adaptive_indexer, sync_engine.load_page, trust_payload=False)
        elif job.event in {"full_reconcile", "book_refresh"}:
            sync_engine.reconcile(state_store, adaptive_indexer)
        return
    if job.page_id < 0:
        if not settings.adaptive_indexing or adaptive_indexer is None:
            raise RuntimeError("Source jobs require adaptive indexing")
        if job.event not in {"page_upsert", "page_delete"} or state_store.source_document(job.page_id) is None:
            raise RuntimeError("Invalid source job")
        apply_page_job(job, adaptive_indexer, lambda _: None)
        return
    if settings.adaptive_indexing and adaptive_indexer is not None and job.event in {"page_upsert", "page_delete", "full_reconcile", "book_refresh"}:
        if job.event in {"page_upsert", "page_delete"}:
            apply_page_job(job, adaptive_indexer, sync_engine.load_page, legacy=sync_engine)
            return
        if job.event == "full_reconcile":
            sync_engine.reconcile(state_store, adaptive_indexer)
            return
        book_id = job.payload.get("book_id")
        if book_id:
            _refresh_book(int(book_id))
        return
    if job.event == "page_delete":
        sync_engine.delete_page(job.page_id)
    elif job.event == "page_upsert":
        sync_engine.sync_single_page(job.page_id)
    elif job.event == "full_reconcile":
        sync_engine.sync_all_pages()
    elif job.event == "book_refresh":
        book_id = job.payload.get("book_id")
        if book_id:
            _refresh_book(int(book_id))


DENYLIST_MAX_AGE_S = float(os.getenv("RAG_DENYLIST_REFRESH_S", "900"))
_DENYLIST_TICK_S = 60.0
_denylist_refresher: Optional[threading.Thread] = None


def _refresh_restricted_identifiers(force: bool = False) -> None:
    """Load the guard's denylist from the policy and BookStack's live catalog (counts only are ever logged).

    Refreshes when forced, not loaded, or flagged by a page newly found in a denied place. A refresh that cannot
    resolve every denied id unloads the denylist (no egress) and raises."""
    guard = active_guard()
    if guard is None or egress_policy is None:
        return
    if guard.denylist.loaded and not force and not guard.denylist.needs_refresh:
        return
    try:
        restricted = sync_engine.restricted_identifiers()
    except DenylistIncomplete:
        guard.denylist.mark_incomplete()
        logger.error("Egress denylist incomplete: a denied id is not visible to the BookStack token; egress is off")
        raise
    guard.denylist.replace(restricted)
    logger.info("Egress denylist refreshed: %s", guard.denylist.summary())


def _denylist_refresh_tick() -> None:
    """Periodic refresh: when not loaded, flagged, or older than DENYLIST_MAX_AGE_S. Errors are logged only."""
    guard = active_guard()
    if guard is None or egress_policy is None:
        return
    aged = time.time() - guard.denylist.loaded_at > DENYLIST_MAX_AGE_S
    try:
        _refresh_restricted_identifiers(force=aged)
    except Exception as exc:
        logger.warning("Egress denylist refresh failed: %s", type(exc).__name__)


def _policy_startup(start_refresher: bool = True) -> None:
    """Load the denylist at startup (a restarted service with a populated index is ready without a request) and
    keep it fresh in the background."""
    global _denylist_refresher
    _denylist_refresh_tick()
    if not start_refresher or (_denylist_refresher is not None and _denylist_refresher.is_alive()):
        return

    def loop():
        while True:
            time.sleep(_DENYLIST_TICK_S)
            _denylist_refresh_tick()

    _denylist_refresher = threading.Thread(target=loop, name="egress-denylist", daemon=True)
    _denylist_refresher.start()


def _handle_policy_job(job) -> None:
    if adaptive_indexer is None or not settings.adaptive_indexing:
        raise RuntimeError("Egress policy jobs require adaptive indexing")
    if job.page_id < 0:
        raise RuntimeError("The egress policy accepts only BookStack pages")
    # A full reconcile and container changes rebuild the denylist; other jobs only make sure it is loaded.
    # A page that was restricted may have moved out: its name must leave the denylist before it is indexed.
    guard = active_guard()
    formerly_restricted = guard is not None and job.page_id > 0 and guard.denylist.has_page(job.page_id)
    _refresh_restricted_identifiers(
        force=job.event in {"full_reconcile", "book_refresh", "chapter_refresh"} or formerly_restricted,
    )
    if job.event in {"page_upsert", "page_delete"}:
        apply_page_job(job, adaptive_indexer, sync_engine.load_page, trust_payload=False)
        _after_policy_page_job(job.page_id)
    elif job.event == "full_reconcile":
        sync_engine.reconcile(state_store, adaptive_indexer)
        _enforce_policy_with_cleanup()
        # /ready waits for this: before the first complete reconcile the policy index is partial.
        state_store.set_flag(POLICY_RECONCILE_FLAG, str(time.time()))
    elif job.event in {"book_refresh", "chapter_refresh"}:
        _refresh_policy_container(job.payload)
    # A page found newly restricted in this job may still have its name on the allowed list.
    _refresh_restricted_identifiers()


POLICY_RECONCILE_FLAG = "policy_full_reconcile_completed"


def _enforce_policy_with_cleanup() -> None:
    removed = adaptive_indexer.enforce_policy()
    processor = sync_engine.image_processor
    cleanup_unpublished(state_store, processor, [*removed, *image_origin_pages(processor)])
    requeue_stale_dependents(state_store)


def _after_policy_page_job(page_id: int) -> None:
    """When a page leaves the index, its image descriptions go too and pages showing its images are redone."""
    cleanup_unpublished(state_store, sync_engine.image_processor, [page_id])
    requeue_stale_dependents(state_store, changed_after_indexing=True)


def _refresh_policy_container(payload: dict) -> None:
    """Re-evaluate every page of a changed book or chapter under the policy."""
    book_id = int(payload.get("book_id") or 0)
    chapter_id = int(payload.get("chapter_id") or 0)
    if not book_id and not chapter_id:
        return
    known = state_store.container_page_ids(book_id=book_id or None, chapter_id=chapter_id or None)
    for page_id in known:
        state_store.enqueue(page_id, "page_upsert", {"page_id": page_id})
    live = sync_engine.list_container_page_ids(book_id=book_id or None, chapter_id=chapter_id or None)
    for page_id in live:
        if page_id not in known:
            state_store.enqueue(page_id, "page_upsert", {"page_id": page_id})


def _refresh_book(book_id: int) -> None:
    sync_engine._require_credentials()
    url = f"{sync_engine.bookstack_url}/api/books/{book_id}"
    with httpx.Client(timeout=30.0) as client:
        response = client.get(url, headers=sync_engine._get_headers())
        response.raise_for_status()
        data = response.json()
    info = {
        "book_name": data.get("name") or f"Book #{book_id}",
        "shelf_names": [shelf.get("name") for shelf in (data.get("shelves") or []) if isinstance(shelf, dict) and shelf.get("name")],
    }
    shelf_name = " | ".join(info["shelf_names"]) if info["shelf_names"] else "General Shelf"
    rag_engine.update_book_metadata(book_id, info["book_name"], shelf_name)
    if adaptive_indexer is not None:
        state_store.relabel_book(book_id, info["book_name"], info["shelf_names"])


@app.get("/health")
def health_check():
    return {"status": "healthy", "provider": rag_engine.provider, "chroma_dir": rag_engine.chroma_dir}


@app.get("/ready")
def ready():
    info = manifest(settings)
    info["revision_approval_required"] = approvals is not None
    info["egress_policy"] = _egress_report()
    if approvals is not None and adaptive_engine is not None:
        info["approved_active_pages"] = len(adaptive_engine._approved_snapshots(approvals.digests))
    worker_required = settings.adaptive_indexing and os.getenv("ENABLE_INDEX_WORKER", "1") == "1"
    worker_alive = bool(index_worker and index_worker._thread and index_worker._thread.is_alive())
    webhook_ready = not settings.adaptive_indexing or bool(settings.webhook_secret)
    service_secret_ready = bool(settings.service_secret) and settings.service_secret != "my_super_secret_local_token_123"
    index_ready = settings.mode != "on" or adaptive_engine is not None
    if index_ready and settings.mode == "on":
        try:
            published = bool(state_store.active_revision_map())
            index_ready = not published or adaptive_engine.vectors.collection.count() > 0
        except Exception:
            index_ready = False
    info["worker"] = worker_alive
    policy_checks = {}
    if egress_policy is not None:
        policy_checks = {
            "egress_reconcile": info["egress_policy"].get("reconcile_completed", False),
            "egress_denylist": info["egress_policy"].get("denylist", {}).get("loaded", False),
            "egress_index_populated": _policy_index_populated(),
        }
    info["checks"] = {
        "egress_policy": info["egress_policy"].get("restricted_indexed_pages", 0) == 0,
        **policy_checks,
        "worker": not worker_required or worker_alive,
        "webhook_configured": webhook_ready,
        "service_secret_configured": service_secret_ready,
        "index_available": index_ready,
    }
    info["ready"] = all(info["checks"].values())
    return JSONResponse(status_code=200 if info["ready"] else 503, content=info)


def _egress_report() -> dict:
    if egress_policy is None:
        return {"mode": egress_setup.mode}
    report = egress_policy.summary()
    report["vision"] = sync_engine.image_processor is not None
    try:
        report["restricted_indexed_pages"] = (
            len(adaptive_indexer.restricted_published_pages()) if adaptive_indexer is not None else 0
        )
    except Exception:
        report["restricted_indexed_pages"] = -1
    try:
        report["reconcile_completed"] = state_store.get_flag(POLICY_RECONCILE_FLAG) is not None
    except Exception:
        report["reconcile_completed"] = False
    guard = active_guard()
    report["denylist"] = guard.denylist.summary() if guard is not None else {"loaded": False}
    return report


def _policy_index_populated() -> bool:
    """An empty policy index is ready only when BookStack has no published page the policy allows."""
    try:
        if state_store.active_revision_map():
            return True
        pages = sync_engine.live_catalog(10.0).get("pages") or {}
    except Exception:
        return False
    return not any(
        egress_policy.location_restriction(page_id, row.get("book_id", 0), row.get("chapter_id", 0)) is None
        for page_id, row in pages.items()
    )


@app.get("/api/jobs/status")
def job_status(x_rag_token: Optional[str] = Header(None)):
    _require_service(x_rag_token)
    return state_store.job_counts()


@app.post("/api/scope")
def register_scope(body: ScopeRegistration, x_rag_token: Optional[str] = Header(None)):
    _require_service(x_rag_token)
    try:
        scope = _bookstack_scope(scope_from_payload(body.model_dump(), settings.token_ttl_seconds))
        assert_fresh(scope, skew_seconds=settings.clock_skew_seconds)
    except AuthFailure as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    return _save_scope(scope)


@app.put("/api/sources/{source}/documents/{document_id}", status_code=202)
def upsert_source_document(
    source: str, document_id: Annotated[DocumentId, Path()], body: SourceDocument,
    x_rag_source_token: Optional[str] = Header(None),
):
    adapter = _source_adapter(source, x_rag_source_token)
    _require_source_indexing()
    return {"job_id": adapter.queue_upsert(document_id, body)}


@app.delete("/api/sources/{source}/documents/{document_id}", status_code=202)
def delete_source_document(
    source: str, document_id: Annotated[DocumentId, Path()], x_rag_source_token: Optional[str] = Header(None),
):
    adapter = _source_adapter(source, x_rag_source_token)
    _require_source_indexing()
    job_id = adapter.queue_delete(document_id)
    if job_id is None:
        raise HTTPException(status_code=404, detail="Unknown source document")
    return {"job_id": job_id}


@app.post("/api/sources/{source}/scope")
def register_source_scope(source: str, body: SourceGrant, x_rag_source_token: Optional[str] = Header(None)):
    adapter = _source_adapter(source, x_rag_source_token)
    if settings.mode != "on" or adaptive_engine is None:
        raise HTTPException(status_code=409, detail="Source scopes require adaptive search")
    try:
        scope = adapter.scope(body, int(time.time()), settings.token_ttl_seconds)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Unknown source document") from exc
    return _save_scope(scope)


def _save_scope(scope: AuthorizationScope):
    scope_ref = hashlib.sha256(os.urandom(32)).hexdigest()
    state_store.save_scope(scope_ref, scope)
    return {"scope_ref": scope_ref, "expires_at": scope.expires_at}


@app.middleware("http")
async def limit_adaptive_search(request: Request, call_next):
    if search_admission is None or request.method != "POST":
        return await call_next(request)
    path = request.scope["path"]
    root_path = request.scope.get("root_path", "").rstrip("/")
    if root_path and path.startswith(root_path + "/"):
        path = path[len(root_path):]
    if path != "/api/ai-search":
        return await call_next(request)
    entered = time.monotonic()
    queue_ms = None
    with bind_request_deadline(entered + settings.request_deadline_s):
        try:
            async with search_admission.slot():
                queue_ms = (time.monotonic() - entered) * 1000
                remaining_request_seconds()
                response = await call_next(request)
                remaining_request_seconds()
        except SearchQueueFull:
            request.state.search_busy = True
            return JSONResponse(
                # ``busy``: the only reason is traffic, so the widget may say so.
                {"detail": "Search is busy. Please retry shortly.", "busy": True},
                status_code=503, headers={"Retry-After": "30"},
            )
        except RequestDeadlineExceeded:
            body = {"detail": "Search deadline exceeded. Please retry."}
            if queue_ms is None:  # never got a turn
                queue_ms = (time.monotonic() - entered) * 1000
                body["busy"] = True
                request.state.search_busy = True
            response = JSONResponse(body, status_code=504)
    if queue_ms is not None:
        response.headers["X-RAG-Queue-Ms"] = f"{queue_ms:.1f}"
    return response


_FAILURE_REASONS = {401: "auth", 403: "auth", 422: "invalid", 503: "unavailable", 504: "timeout"}


def _record_failure(code: str, status: int, busy: bool, raw_body: bytes, notes: List[str], seconds: float) -> None:
    reason = "busy" if busy else _FAILURE_REASONS.get(status, "error")
    user_id = query = ""
    try:
        payload = json.loads(raw_body)
        user_id = str(resolve_scope(payload.get("user_token")).principal)
        query = str(payload.get("query") or "")[:2000]  # only kept for a user we could verify
    except Exception:
        user_id = query = ""
    logger.warning("Question failed: code=%s status=%s reason=%s user=%s after %.1fs", code, status, reason, user_id or "-", seconds)
    if status == 401:
        return  # no token at all: scanners, not users
    try:
        state_store.log_failed_question(
            code=code, user_id=user_id, query=query, status=status, reason=reason, detail=" | ".join(notes), seconds=seconds,
        )
    except Exception as exc:
        logger.warning("Failed question %s could not be stored: %s", code, type(exc).__name__)


@app.middleware("http")
async def record_failed_questions(request: Request, call_next):
    """Give every failed question a code, show it to the user, and store what happened under it.

    Outermost, so the steps it tracks for the chat box include waiting for a turn.
    """
    if request.method != "POST" or not request.scope["path"].endswith("/api/ai-search"):
        return await call_next(request)
    started = time.monotonic()
    raw_body = await request.body()
    with track_progress(request.headers.get("X-Progress-Id")), question_warnings() as notes:
        try:
            response = await call_next(request)
        except Exception as exc:
            logger.exception("Unexpected error while answering a question")
            notes.append(type(exc).__name__)
            response = JSONResponse({"detail": "Internal error. Please retry."}, status_code=500)
    if response.status_code >= 400:
        code = uuid.uuid4().hex[:8]
        response.headers["X-Error-Code"] = code
        busy = getattr(request.state, "search_busy", False)
        await to_thread.run_sync(
            _record_failure, code, response.status_code, busy, raw_body, notes, time.monotonic() - started,
        )
    return response


def _cors_origins() -> List[str]:
    parsed = urlparse(os.getenv("BOOKSTACK_EXTERNAL_URL", "http://localhost:6875").strip())
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return []
    return [f"{parsed.scheme}://{parsed.netloc}"]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=["X-Error-Code"],
)


@app.exception_handler(RequestDeadlineExceeded)
async def search_deadline_handler(_request: Request, _exc: RequestDeadlineExceeded):
    return JSONResponse({"detail": "Search deadline exceeded. Please retry."}, status_code=504)


@app.exception_handler(VectorSearchUnavailable)
async def vector_search_unavailable_handler(_request: Request, _exc: VectorSearchUnavailable):
    return JSONResponse({"detail": "AI search is temporarily unavailable. Please retry."}, status_code=503)


@app.exception_handler(ApprovedAnswerUnavailable)
async def approved_answer_unavailable_handler(_request: Request, exc: ApprovedAnswerUnavailable):
    body = {"detail": "AI answer is temporarily unavailable. Please retry."}
    if getattr(exc, "answer", ""):
        body["answer"] = exc.answer  # the same message in the user's language, for the widget to show
    return JSONResponse(body, status_code=503)


def _legacy_answer(payload: "SearchQuery", current_page, allowed, history_dicts) -> dict:
    try:
        return rag_engine.search_and_answer(
            query=payload.query,
            top_k=settings.legacy_result_limit,
            current_page=current_page,
            allowed_page_ids=allowed,
            history=history_dicts,
        )
    except (RequestDeadlineExceeded, VectorSearchUnavailable):
        raise
    except Exception as exc:
        logger.warning("Legacy answer failed: %s", type(exc).__name__)
        raise ApprovedAnswerUnavailable(fixed_text("unavailable", payload.query)) from exc


def _with_answer_text(result: dict, query: str) -> dict:
    """Never an HTTP 200 with an empty or whitespace-only answer, whichever engine answered."""
    result = dict(result or {})
    if not str(result.get("answer") or "").strip():
        result["answer"] = fixed_text("missing", query)
        result["sources"] = []
    return result


@app.get("/api/ai-search")
async def search_progress(x_progress_id: Optional[str] = Header(None)):
    """The steps so far of a question that is still being answered; empty when there is none under this number."""
    return JSONResponse({"steps": steps_of(x_progress_id)}, headers={"Cache-Control": "no-store"})


@app.post("/api/ai-search")
def ai_search(payload: SearchQuery, x_rag_token: Optional[str] = Header(None)):
    try:
        scope = resolve_scope(payload.user_token)
    except AuthFailure as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    if approvals is not None and (scope.source_namespace != "bookstack" or adaptive_engine is None):
        raise HTTPException(status_code=403, detail="Only approved BookStack revisions are supported")
    if egress_policy is not None and (scope.source_namespace != "bookstack" or adaptive_engine is None):
        raise HTTPException(status_code=403, detail="Only BookStack pages are supported")
    allowed = None if scope.allows_all() else list(scope.allowed_page_ids or [])
    current_page = _current_page_for_request(payload.current_page, scope)
    history_dicts = [{"role": item.role, "content": item.content} for item in payload.history] if payload.history else []
    diagnostics = service_token_ok(x_rag_token, settings.service_secret)
    with collect_turn_usages() as usages:
        if egress_policy is not None:
            try:
                _refresh_restricted_identifiers()
            except Exception as exc:  # the guard refuses all egress until the denylist loads
                logger.warning("Egress denylist could not be loaded: %s", type(exc).__name__)
        if settings.mode == "on" and adaptive_engine is not None:
            # Policy mode also sees the open page as the client named it, to keep a restricted title from leaving.
            policy_extra = {"client_page": payload.current_page} if egress_policy is not None else {}
            result = adaptive_engine.answer(
                payload.query,
                scope,
                current_page=current_page,
                history=history_dicts,
                diagnostics=diagnostics,
                **policy_extra,
            )
        else:
            result = _legacy_answer(payload, current_page, allowed, history_dicts)
            if rag_engine.last_usage is not None:
                state_store.log_usage(rag_engine.last_usage)
            if settings.mode == "shadow" and adaptive_engine is not None:
                _record_shadow(payload.query, scope, result)
        result = _with_answer_text(result, payload.query)
        _log_assistant_turn(scope, payload.query, result, usages)
    body = _public_result(result, payload, history_dicts)
    if diagnostics and "assessments" in result:
        body["diagnostics"] = {
            "intent": result.get("intent"),
            "stop_reason": result.get("stop_reason"),
            "extra_rounds": result.get("extra_rounds"),
            "reranker": result.get("reranker"),
            "evidence_page_ids": result.get("evidence_page_ids", []),
            "assessments": [
                {"sub_question": item.get("sub_question"), "status": item.get("status"), "page_ids": item.get("page_ids")}
                for item in result.get("assessments", [])
            ],
        }
    return body


def _log_assistant_turn(scope: AuthorizationScope, query: str, result: dict, usages: list) -> None:
    summary = summarize_turn(usages)
    effort = ""
    if not summary["provider"]:
        summary["provider"] = rag_engine.provider
        summary["model"] = rag_engine.openai_model if rag_engine.provider == "openai" else rag_engine.gemini_model
    if summary["provider"] == "openai":
        effort = rag_engine.openai_reasoning
    try:
        evidence = (result or {}).get("evidence_trace")
        state_store.log_assistant_turn(
            user_id=str(scope.principal),
            query=query,
            answer=str((result or {}).get("answer") or ""),
            reasoning_effort=effort,
            provider=summary["provider"],
            model=summary["model"],
            input_tokens=summary["input_tokens"],
            output_tokens=summary["output_tokens"],
            input_usd_per_mtok=summary["input_usd_per_mtok"],
            output_usd_per_mtok=summary["output_usd_per_mtok"],
            cost_usd=summary["cost_usd"],
            evidence_json=json.dumps(evidence, ensure_ascii=False) if evidence else "",
        )
    except Exception:
        logger.warning("Assistant turn log failed")


def _record_shadow(query: str, scope: AuthorizationScope, legacy_result: dict) -> None:
    if adaptive_engine is None:
        return
    started = time.perf_counter()
    try:
        pages = adaptive_engine.retrieve_pages(query, scope)
    except Exception as exc:
        logger.info("Shadow retrieval failed: %s", exc)
        return
    legacy_pages = [item.get("page_id") for item in legacy_result.get("sources", []) if item.get("page_id") is not None]
    elapsed = (time.perf_counter() - started) * 1000
    state_store.log_shadow(hashlib.sha256(query.encode("utf-8")).hexdigest(), legacy_pages, pages, elapsed)


@app.post("/api/sync")
def trigger_sync(x_rag_token: Optional[str] = Header(None)):
    _require_service(x_rag_token)
    if settings.mode == "on" and not settings.adaptive_indexing:
        raise HTTPException(status_code=409, detail="Synchronization requires adaptive indexing while adaptive answering is enabled.")
    job_id = state_store.enqueue(0, "full_reconcile", {})
    return {"message": "Reconciliation queued.", "job_id": job_id}


def _webhook_authorized(presented: Optional[str]) -> bool:
    secret = settings.webhook_secret
    if not secret or not isinstance(presented, str) or len(presented) != len(secret):
        return False
    return hmac.compare_digest(presented, secret)


_PAGE_EVENTS = {"page_create", "page_update", "page_move", "page_restore", "page_delete"}
_CONTAINER_EVENTS = {"book_update", "book_sort", "book_delete", "chapter_create", "chapter_update", "chapter_move", "chapter_delete"}


@app.post("/api/webhook")
async def handle_webhook(request: Request, x_webhook_token: Optional[str] = Header(None), token: Optional[str] = None):
    if not _webhook_authorized(x_webhook_token or token):
        raise HTTPException(status_code=401, detail="Invalid webhook token")
    try:
        data = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid webhook payload") from exc
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail="Invalid webhook payload")
    event = data.get("event")
    related = data.get("related_item") or {}
    if not isinstance(related, dict):
        raise HTTPException(status_code=400, detail="Invalid BookStack related item")
    page_id = related.get("id")
    if event in _PAGE_EVENTS | _CONTAINER_EVENTS:
        if type(page_id) is not int or not 1 <= page_id <= 2**63 - 1:
            raise HTTPException(status_code=400, detail="Invalid BookStack item ID")
        if settings.mode == "on" and not settings.adaptive_indexing:
            raise HTTPException(status_code=409, detail="Webhook writes require adaptive indexing while adaptive answering is enabled.")
    if egress_policy is not None and event in _CONTAINER_EVENTS:
        # Hide every indexed page of the container now; the refresh job re-reads them under the policy.
        kind = "chapter" if event.startswith("chapter_") else "book"
        key = f"{kind}_id"
        known = state_store.container_page_ids(**{key: page_id})
        for known_id in known:
            state_store.enqueue(known_id, "page_upsert", {"page_id": known_id})
        job_id = state_store.enqueue(page_id, f"{kind}_refresh", {key: page_id})
        return {"status": "accepted", "job_id": job_id, "pages": len(known)}
    if egress_policy is not None and event == "bookshelf_update":
        job_id = state_store.enqueue(0, "full_reconcile", {})
        return {"status": "accepted", "job_id": job_id}
    if event in {"page_create", "page_update", "page_move", "page_restore"} and page_id:
        job_id = state_store.enqueue(int(page_id), "page_upsert", {"page_id": int(page_id)})
        return {"status": "accepted", "job_id": job_id}
    if event == "page_delete" and page_id:
        job_id = state_store.enqueue(int(page_id), "page_delete", {"page_id": int(page_id)})
        return {"status": "accepted", "job_id": job_id}
    if event == "book_update" and page_id:
        job_id = state_store.enqueue(int(page_id), "book_refresh", {"book_id": int(page_id)})
        return {"status": "accepted", "job_id": job_id}
    if event == "bookshelf_update":
        return {"status": "ignored", "reason": "Shelf membership is applied on book_update or full reconciliation"}
    return {"status": "ignored", "reason": "Unhandled event"}


@app.on_event("startup")
def startup_event():
    global index_worker
    if not settings.service_secret or settings.service_secret == "my_super_secret_local_token_123":
        raise RuntimeError("RAG_SECRET_TOKEN must be a unique non-default secret")
    if settings.adaptive_indexing and not settings.webhook_secret:
        raise RuntimeError("WEBHOOK_SECRET is required when ADAPTIVE_INDEXING is enabled")
    if approvals is None and egress_policy is None and external_provider_configured(settings, os.environ):
        raise RuntimeError("An external AI provider requires RAG_EGRESS_POLICY_FILE or RAG_APPROVED_REVISIONS_FILE")
    if egress_policy is not None and not settings.adaptive_indexing:
        raise RuntimeError("The egress policy requires ADAPTIVE_INDEXING=1")
    logger.info("RAG service starting. Startup full sync is disabled.")
    _build_adaptive()
    if adaptive_indexer is not None:
        if settings.adaptive_indexing:
            adaptive_indexer.recover()
        if egress_policy is not None:
            _policy_startup()
            _enforce_policy_with_cleanup()
            if not state_store.conn.execute("SELECT 1 FROM page_state LIMIT 1").fetchone() and not any(
                state_store.job_counts().get(status, 0) for status in ("queued", "leased")
            ):
                # A fresh policy index: one full verify_all reconciliation builds it from live BookStack data.
                state_store.enqueue(0, "full_reconcile", {})
        if search_admission is not None:
            adaptive_indexer.vectors.warm_search()
    if os.getenv("ENABLE_INDEX_WORKER", "1") == "1":
        index_worker = IndexWorker(state_store, settings, _handle_job)
        index_worker.start()
