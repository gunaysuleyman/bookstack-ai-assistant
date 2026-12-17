"""Policy-mode cleanup shared by the service and the CLI.

When a page leaves the index, image descriptions derived from images uploaded to it are purged and the pages
that showed those images are queued for re-indexing (their stored text still contains the old descriptions).
"""
import json
import logging
from typing import Iterable, List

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
