"""Policy-mode cleanup shared by the service and the CLI.

When a page leaves the index, image descriptions derived from images uploaded to it are purged and the pages
that showed those images are queued for re-indexing (their stored text still contains the old descriptions).
"""
import json
import logging
from typing import Iterable, List

from adaptive.contracts import PageDocument
from adaptive.store import StateStore

logger = logging.getLogger("PolicyCleanup")


def image_origin_pages(processor) -> List[int]:
    """Every page that uploaded an image with a cached description."""
    if processor is None:
        return []
    with processor._get_connection() as conn:
        rows = conn.execute("SELECT origin_page_ids FROM page_image_cache").fetchall()
    origins = set()
    for (raw,) in rows:
        try:
            origins.update(int(item) for item in json.loads(raw or "[]"))
        except (TypeError, ValueError):
            continue
    return sorted(origins)


def cleanup_unpublished(store: StateStore, processor, page_ids: Iterable[int]) -> List[int]:
    """Purge image descriptions of pages that are not published and requeue the pages that used them."""
    cleaned = []
    if processor is None:
        return cleaned
    for page_id in dict.fromkeys(int(item) for item in page_ids):
        state = store.get_page_state(page_id)
        if state is not None and state["status"] == "published":
            continue
        dependents = [item for item in processor.dependent_pages(page_id) if item != page_id]
        processor.purge_page(page_id)
        for dependent in dependents:
            store.enqueue(dependent, "page_upsert", {"page_id": dependent})
        if dependents:
            logger.info("Purged image descriptions from page %s; requeued %s pages", page_id, len(dependents))
        cleaned.append(page_id)
    return cleaned


def requeue_stale_dependents(store: StateStore, *, changed_after_indexing: bool = False) -> List[int]:
    """Queue pages whose image origins or link targets no longer match the published pages they refer to.

    A page stores where each image owner and link target lived, and its revision, when it was indexed. When one of
    them moves, changes or leaves the index, the referring page is re-indexed so its stored text is rebuilt (image
    descriptions re-checked, link text removed when the target became restricted). Live binding holds the page
    back from answers until then.

    ``changed_after_indexing`` (after every page job): only a target whose state changed after the referring page
    was last processed counts. A target that is allowed but not indexed (empty, held back) stays unpublished when
    the referring page is redone, and without this the two would requeue each other forever.
    """
    touched = {
        int(row["page_id"]): float(row["updated_at"] or 0.0)
        for row in store.conn.execute("SELECT page_id, updated_at FROM page_state").fetchall()
    }
    rows = store.conn.execute(
        """
        SELECT p.page_id, r.page_json FROM page_state p
        JOIN revisions r ON r.revision_id = p.active_revision AND r.page_id = p.page_id
        WHERE p.status = 'published'
        """
    ).fetchall()
    current = {}
    referring = []
    for row in rows:
        try:
            page = PageDocument.model_validate_json(row["page_json"])
        except ValueError:
            continue
        current[page.page_id] = page
        if page.image_origins or page.linked_pages or page.included_pages:
            referring.append(page)
    queued = []
    for page in referring:
        for ref in [*page.image_origins, *page.linked_pages, *page.included_pages]:
            if ref.page_id == page.page_id:
                continue
            if changed_after_indexing and touched.get(ref.page_id, 0.0) < touched.get(page.page_id, 0.0):
                continue
            target = current.get(ref.page_id)
            if target is None or (target.book_id, target.chapter_id, target.updated_at) != (
                ref.book_id, ref.chapter_id, ref.updated_at,
            ):
                store.enqueue(page.page_id, "page_upsert", {"page_id": page.page_id})
                queued.append(page.page_id)
                break
    if queued:
        logger.info("Requeued %s pages whose image owners or link targets changed", len(queued))
    return queued
