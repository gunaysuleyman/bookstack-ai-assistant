import argparse
import json

from adaptive.config import load_settings, manifest
from adaptive.embeddings import build_embedding
from adaptive.indexer import Indexer
from adaptive.egress_policy import configure_egress
from adaptive.policy_cleanup import cleanup_unpublished, image_origin_pages, requeue_stale_dependents
from adaptive.store import StateStore
from adaptive.vector_index import VectorIndex


def index_audit(store: StateStore, vectors: VectorIndex, settings) -> dict:
    pages = store.conn.execute(
        """
        SELECT page_id, chunk_schema_version, embedding_model_id FROM page_state
        WHERE status = 'published' AND active_revision IS NOT NULL
        """
    ).fetchall()
    active_ids = {
        row["chunk_id"] for row in store.conn.execute(
            """
            SELECT c.chunk_id FROM chunk_records c JOIN page_state p
            ON c.page_id = p.page_id AND c.revision_id = p.active_revision
            WHERE p.status = 'published'
            """
        ).fetchall()
    }
    mismatched_pages = sum(
        row["chunk_schema_version"] != settings.chunk_schema_version
        or row["embedding_model_id"] != settings.embedding_model_id
        for row in pages
    )
    vector_count = vectors.collection.count()
    vector_ids = set()
    for offset in range(0, vector_count, 1000):
        vector_ids.update(vectors.collection.get(limit=1000, offset=offset, include=[])["ids"])
    jobs = store.job_counts()
    report = {
        "published_pages": len(pages),
        "active_chunks": len(active_ids),
        "vectors": vector_count,
        "missing_vectors": len(active_ids - vector_ids),
        "extra_vectors": len(vector_ids - active_ids),
        "mismatched_pages": mismatched_pages,
        "pending_jobs": sum(jobs.get(state, 0) for state in ("queued", "leased", "dead")),
    }
    report["ok"] = bool(active_ids) and len(vector_ids) == vector_count and not any(
        report[field] for field in ("missing_vectors", "extra_vectors", "mismatched_pages", "pending_jobs")
    )
    return report


def _open_store(settings) -> StateStore:
    return StateStore(f"{settings.state_dir}/rag_state.sqlite")


def _build_vectors(settings) -> VectorIndex:
    return VectorIndex(settings.chroma_dir, settings.adaptive_collection, build_embedding(settings.embedding_model_id))


def _image_processor(settings):
    """The service's image description cache (policy mode keeps it next to the policy index)."""
    from image_processor import ImageProcessor

    return ImageProcessor(db_dir=settings.chroma_dir)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="BookStack RAG index operations")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status")
    sub.add_parser("manifest")
    sub.add_parser("audit")
    sub.add_parser("recover")
    retry = sub.add_parser("retry-dead")
    retry.add_argument("job_id", type=int)
    args = parser.parse_args(argv)
    # Same protection mode as the service: the egress policy or the legacy manifest, never neither with a provider.
    setup = configure_egress(load_settings())
    settings, approvals, policy = setup.settings, setup.approvals, setup.policy
    store = _open_store(settings)
    try:
        if args.command == "status":
            print(json.dumps(store.job_counts(), ensure_ascii=False))
            return 0
        if args.command == "manifest":
            info = manifest(settings)
            info["egress_policy"] = policy.summary() if policy is not None else {"mode": setup.mode}
            print(json.dumps(info, ensure_ascii=False, indent=2))
            return 0
        if args.command == "retry-dead":
            ok = store.retry_dead(args.job_id)
            print(json.dumps({"retried": ok, "job_id": args.job_id}))
            return 0 if ok else 1
        vectors = _build_vectors(settings)
        if args.command == "audit":
            report = index_audit(store, vectors, settings)
            if policy is not None:
                restricted = Indexer(store, vectors, settings, policy=policy).restricted_published_pages()
                report["restricted_indexed_pages"] = len(restricted)
                report["ok"] = report["ok"] and not restricted
            print(json.dumps(report, ensure_ascii=False))
            return 0 if report["ok"] else 1
        indexer = Indexer(store, vectors, settings, approvals, policy=policy)
        actions = indexer.recover()
        if policy is not None:
            removed = indexer.enforce_policy()
            actions += [f"policy_tombstone:{page_id}" for page_id in removed]
            processor = _image_processor(settings) if settings.visual_index else None
            cleaned = cleanup_unpublished(store, processor, [*removed, *image_origin_pages(processor)])
            actions += [f"image_cleanup:{page_id}" for page_id in cleaned]
            # Pages whose image owners or link targets changed are indexed again (as the service does).
            actions += [f"requeued:{page_id}" for page_id in requeue_stale_dependents(store)]
        print(json.dumps({"actions": actions}, ensure_ascii=False))
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
