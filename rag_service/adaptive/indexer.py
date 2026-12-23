import hashlib
import json
import logging
import uuid
from typing import Callable, List, Optional, Sequence

from adaptive.chunking import chunk_document
from adaptive.config import Settings
from adaptive.contracts import PageDocument
from adaptive.egress_policy import EgressBinding, EgressConfigError, EgressDenied, EgressPolicy, active_guard, bind_egress
from adaptive.revision_approval import RevisionApprovals
from adaptive.store import StateStore
from adaptive.vector_index import VectorIndex

logger = logging.getLogger("AdaptiveIndex")


def content_hash(markdown: str) -> str:
    return hashlib.sha256(markdown.encode("utf-8")).hexdigest()


def metadata_hash(page: PageDocument) -> str:
    payload = {
        "name": page.name,
        "book_id": page.book_id,
        "book_name": page.book_name,
        "chapter_id": page.chapter_id,
        "chapter_name": page.chapter_name,
        "shelf_names": list(page.shelf_names),
        "tags_str": page.tags_str,
        "url": page.url,
    }
    if page.ai_allowed is not None:
        payload["ai_allowed"] = page.ai_allowed
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class Indexer:
    def __init__(
        self,
        store: StateStore,
        vectors: VectorIndex,
        settings: Settings,
        approvals: Optional[RevisionApprovals] = None,
        policy: Optional[EgressPolicy] = None,
        *,
        live_loader: Optional[Callable[[int], Optional[PageDocument]]] = None,
    ):
        if approvals is not None and policy is not None:
            raise ValueError("Use either revision approvals or the egress policy")
        if policy is None and active_guard() is not None:
            raise EgressConfigError("The egress policy is active; the indexer must evaluate it")
        self.store = store
        self.vectors = vectors
        self.settings = settings
        self.approvals = approvals
        self.policy = policy
        # Policy mode: reads a page live from BookStack, so every embedding call re-verifies the page first.
        self.live_loader = live_loader
        self.fail_fts = False
        self.stop_after: Optional[str] = None

    def upsert(self, page: PageDocument, generation: Optional[int] = None) -> str:
        generation = page.generation if generation is None else generation
        if self.policy is None and active_guard() is not None:
            raise EgressDenied("The egress policy is active; this indexer does not evaluate it")
        if self.approvals is not None and not self.approvals.allows(page):
            return self.delete(page.page_id, generation)
        if self.policy is not None and not self.policy.allows(page):
            # Evaluated before chunking and embedding: restricted pages lose every chunk, vector and catalog row.
            logger.info("Page %s is restricted by the egress policy; tombstoning", page.page_id)
            return self.delete(page.page_id, generation)
        if self.policy is not None and self.live_loader is None:
            raise EgressConfigError("Policy indexing needs a live BookStack loader to re-verify pages before embedding")
        state = self.store.get_page_state(page.page_id)
        if state and int(state["generation"]) > generation:
            return "stale"
        if state and state["status"] == "tombstone" and int(state["generation"]) >= generation:
            return "tombstoned"
        if self.settings.visual_index and page.text_markdown is not None:
            searchable = page.model_dump_json(include={"text_markdown", "visuals"})
        else:
            searchable = page.markdown
        # The embedded text starts with the page/book/chapter breadcrumb. A renamed page is re-embedded (its title
        # is the strongest match signal), while a move or a book/chapter rename stays a metadata-only update: the
        # hierarchy search channel reads current names, and the vectors catch up at the next content change.
        body_hash = content_hash(f"{page.name}\n{searchable}")
        meta_hash = metadata_hash(page)
        unchanged = (
            state
            and state["status"] == "published"
            and state["content_hash"] == body_hash
            and state["metadata_hash"] == meta_hash
            and state["chunk_schema_version"] == self.settings.chunk_schema_version
            and state["embedding_model_id"] == self.settings.embedding_model_id
        )
        if unchanged and self.approvals is None:
            advanced = self.store.advance_unchanged(page, state["active_revision"], generation)
            return "unchanged" if advanced else "stale"
        metadata_only = (
            state
            and state["status"] == "published"
            and state["content_hash"] == body_hash
            and state["chunk_schema_version"] == self.settings.chunk_schema_version
            and state["embedding_model_id"] == self.settings.embedding_model_id
        )
        if metadata_only and self.approvals is None:
            self.store.update_metadata_only(page, meta_hash, generation)
            return "metadata_only"

        revision_id = uuid.uuid4().hex
        parents, children = chunk_document(
            page,
            child_tokens=self.settings.child_tokens,
            embed_max_tokens=self.settings.embed_max_tokens,
            visual_index=self.settings.visual_index,
        )
        for parent in parents:
            parent.parent_id = f"{revision_id}_{parent.parent_id}"
        for child in children:
            child.parent_id = f"{revision_id}_{child.parent_id}"
            child.chunk_id = f"{revision_id}_{child.chunk_id}"
        self.store.stage_revision(
            revision_id=revision_id,
            page=page,
            parents=parents,
            children=children,
            content_hash=body_hash,
            metadata_hash=meta_hash,
            generation=generation,
            schema_version=self.settings.chunk_schema_version,
            model_id=self.settings.embedding_model_id,
        )
        metadatas = []
        for child in children:
            metadatas.append(
                {
                    "page_id": int(page.page_id),
                    "revision_id": revision_id,
                    "parent_id": child.parent_id,
                    "name": page.name,
                    "url": page.url,
                    "book_name": page.book_name,
                    "shelf_name": page.shelf_label(),
                    "heading": child.heading,
                    "index_version": self.settings.index_version,
                }
            )
        ingest = EgressBinding(recheck=self._live_recheck(page)) if self.policy is not None else EgressBinding()
        ingest.grant([page])
        try:
            with bind_egress(ingest):
                self.vectors.add(
                    [child.chunk_id for child in children],
                    [child.embed_text for child in children],
                    metadatas,
                )
        except EgressDenied as exc:
            ids = self.store.discard_revision(revision_id)
            self.vectors.delete(ids)
            return self.hold_back(page.page_id, generation, exc)
        if self.stop_after == "vectors":
            return "stopped_after_vectors"
        try:
            if self.fail_fts:
                raise RuntimeError("lexical write failed")
            self.store.write_fts(revision_id)
        except Exception:
            ids = self.store.discard_revision(revision_id)
            self.vectors.delete(ids)
            logger.warning("Lexical write failed for page %s; active revision kept", page.page_id)
            raise
        self.store.mark_revision(revision_id, "indexed")
        if self.stop_after == "indexed":
            return "stopped_after_indexed"
        old_ids = self.store.publish(
            page,
            revision_id,
            body_hash,
            meta_hash,
            generation,
            self.settings.chunk_schema_version,
            self.settings.embedding_model_id,
        )
        if old_ids is None:
            ids = self.store.discard_revision(revision_id)
            self.vectors.delete(ids)
            return "stale"
        self.vectors.delete(old_ids)
        self.store.clear_gc(old_ids)
        return "published"

    def _live_recheck(self, page: PageDocument):
        """Before each embedding call: the page must still be live, allowed and at the revision being indexed, and
        so must every page its text depends on: image owners and included pages (same revision), link targets
        (still allowed)."""

        def current(page_id: int, updated_at: Optional[str]) -> bool:
            live = self.live_loader(page_id)
            if live is None or live.page_id != page_id or not self.policy.allows(live):
                return False
            return updated_at is None or live.updated_at == updated_at

        def recheck(page_id: int) -> Optional[PageDocument]:
            if page_id != page.page_id:
                return None
            live = self.live_loader(page_id)
            if live is None or not self.policy.allows(live):
                return None
            if (live.book_id, live.chapter_id, live.updated_at) != (page.book_id, page.chapter_id, page.updated_at):
                return None
            dependencies = [
                *((ref.page_id, ref.updated_at) for ref in page.image_origins),
                *((ref.page_id, ref.updated_at) for ref in page.included_pages),
                *((ref.page_id, None) for ref in page.linked_pages),
            ]
            for dependency_id, updated_at in dependencies:
                if dependency_id != page.page_id and not current(dependency_id, updated_at):
                    return None
            return live

        return recheck

    def hold_back(self, page_id: int, generation: int, exc: Optional[EgressDenied] = None) -> str:
        """A step for this page was refused by the egress guard: nothing of it is embedded or published."""
        category = getattr(exc, "category", "refused") if exc is not None else "refused"
        logger.warning("Page %s held back: an outbound request for it was refused (%s)", page_id, category)
        self.delete(page_id, generation)
        return "held_back"

    def delete(self, page_id: int, generation: int) -> str:
        ids = self.store.tombstone(page_id, generation)
        if not ids and self.store.get_page_state(page_id) and int(self.store.get_page_state(page_id)["generation"]) > generation:
            return "stale"
        self.vectors.delete(ids)
        self.store.clear_gc(ids)
        return "tombstone"

    def recover(self) -> List[str]:
        actions = []
        for revision in self.store.incomplete_revisions():
            revision_id = revision["revision_id"]
            same_schema = revision["chunk_schema_version"] == self.settings.chunk_schema_version
            same_model = revision["embedding_model_id"] == self.settings.embedding_model_id
            staged = PageDocument.model_validate_json(revision["page_json"])
            approved = (self.approvals is None or self.approvals.allows(staged)) and (
                self.policy is None or self.policy.allows(staged)
            )
            if revision["state"] == "prepared" or not (same_schema and same_model and approved):
                ids = self.store.discard_revision(revision_id)
                self.vectors.delete(ids)
                actions.append(f"discarded:{revision_id}")
            elif revision["state"] == "indexed":
                page = PageDocument.model_validate_json(revision["page_json"])
                old_ids = self.store.publish(
                    page,
                    revision_id,
                    revision["content_hash"],
                    revision["metadata_hash"],
                    int(revision["generation"]),
                    self.settings.chunk_schema_version,
                    self.settings.embedding_model_id,
                    recovering=True,
                )
                if old_ids is None:
                    ids = self.store.discard_revision(revision_id)
                    self.vectors.delete(ids)
                    actions.append(f"discarded:{revision_id}")
                else:
                    self.vectors.delete(old_ids)
                    self.store.clear_gc(old_ids)
                    actions.append(f"published:{revision_id}")
        gc_ids = self.store.gc_ids()
        if gc_ids:
            self.vectors.delete(gc_ids)
            self.store.clear_gc(gc_ids)
            actions.append(f"gc:{len(gc_ids)}")
        return actions

    def restricted_published_pages(self) -> List[int]:
        """Published pages whose stored revision fails the egress policy (must stay empty)."""
        if self.policy is None:
            return []
        ids = [int(row["page_id"]) for row in self.store.conn.execute(
            "SELECT page_id FROM page_state WHERE status = 'published'"
        ).fetchall()]
        snapshots = self.store.published_snapshots(ids, include_pending=True)
        restricted = [page_id for page_id in ids if page_id not in snapshots]
        for page_id, row in snapshots.items():
            if not self.policy.allows(PageDocument.model_validate_json(row["page_json"])):
                restricted.append(page_id)
        return sorted(restricted)

    def enforce_policy(self) -> List[int]:
        """Tombstone every published page whose stored revision the current policy denies."""
        removed = []
        for page_id in self.restricted_published_pages():
            state = self.store.get_page_state(page_id)
            generation = (int(state["generation"]) if state else 0) + 1
            self.delete(page_id, generation)
            removed.append(page_id)
        if removed:
            logger.warning("Egress policy tombstoned %s stored pages", len(removed))
        return removed

    def active_text(self, page_id: int) -> str:
        state = self.store.get_page_state(page_id)
        if state is None or not state["active_revision"]:
            return ""
        rows = self.store.page_chunks(page_id, state["active_revision"])
        return "\n".join(row["body"] for row in rows)


def plan_reconciliation(
    local_ids: Sequence[int],
    remote_pages: Sequence[dict],
    scan_complete: bool,
    read_errors: int,
) -> dict:
    remote_ids = []
    changed = []
    for page in remote_pages:
        remote_ids.append(int(page["id"]))
        if page.get("changed"):
            changed.append(int(page["id"]))
    deletes = []
    if scan_complete and read_errors == 0:
        remote_set = set(remote_ids)
        deletes = [page_id for page_id in local_ids if page_id not in remote_set]
    return {"upserts": changed, "deletes": deletes, "scan_complete": scan_complete and read_errors == 0}
