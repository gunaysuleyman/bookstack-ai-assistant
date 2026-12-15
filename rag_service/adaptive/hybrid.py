import logging
import re
from typing import Dict, Iterable, List, Optional, Sequence

from adaptive.contracts import AuthorizationScope, RetrievalCandidate
from adaptive.request_limits import RequestDeadlineExceeded, remaining_request_seconds, vector_search_budget
from adaptive.router import fold
from adaptive.store import StateStore
from adaptive.vector_index import VectorIndex


_FTS_TOKEN = re.compile(r"[\w]+", re.UNICODE)
logger = logging.getLogger("AdaptiveHybrid")


class VectorSearchUnavailable(RuntimeError):
    pass


def fts_match(text: str) -> str:
    tokens = []
    for token in _FTS_TOKEN.findall(text):
        if len(token) < 2:
            continue
        if token not in tokens:
            tokens.append(token)
    if not tokens:
        return ""
    return " OR ".join(f'"{token}"' for token in tokens[:24])


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for index, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + index)
    return scores


class HybridSearcher:
    def __init__(
        self, store: StateStore, vectors: VectorIndex, acl_batch: int = 200, *, hierarchy_search: bool = False,
    ):
        self.store = store
        self.vectors = vectors
        self.acl_batch = acl_batch
        self.hierarchy_search = hierarchy_search

    def search(
        self,
        query: str,
        scope: AuthorizationScope,
        limit: int,
        active: Optional[Dict[int, str]] = None,
    ) -> List[RetrievalCandidate]:
        if not scope.can_use_ai:
            return []
        if scope.allowed_page_ids is not None and len(scope.allowed_page_ids) == 0:
            return []
        active_map = active if active is not None else self.store.active_revision_map()
        allowed = None if scope.allows_all() else set(scope.allowed_page_ids or [])
        bookstack_only = scope.source_namespace == "bookstack"
        with vector_search_budget():
            try:
                vector_ids = self._vector_ranks(query, allowed, limit, bookstack_only=bookstack_only)
            except RequestDeadlineExceeded:
                raise
            except Exception as exc:
                remaining_request_seconds()
                logger.warning("Vector search unavailable")
                raise VectorSearchUnavailable("Vector search unavailable") from exc
        remaining_request_seconds()
        lexical_ids = self._lexical_ranks(query, allowed, active_map, limit, bookstack_only=bookstack_only)
        hierarchy_ids = self._hierarchy_ranks(query, limit, allowed, active_map, bookstack_only=bookstack_only) if self.hierarchy_search else []
        fused = reciprocal_rank_fusion([vector_ids, lexical_ids, hierarchy_ids])
        if not fused:
            return []
        ordered = sorted(fused, key=lambda chunk_id: fused[chunk_id], reverse=True)
        records = self.store.get_chunks(ordered)
        vector_rank = {chunk_id: index for index, chunk_id in enumerate(vector_ids, start=1)}
        lexical_rank = {chunk_id: index for index, chunk_id in enumerate(lexical_ids, start=1)}
        candidates = []
        page_states = self.store.get_page_states(
            int(row["page_id"]) for row in records.values()
            if scope.allows(int(row["page_id"]))
        )
        for chunk_id in ordered:
            row = records.get(chunk_id)
            if row is None:
                continue
            page_id = int(row["page_id"])
            revision_id = str(row["revision_id"])
            if active_map.get(page_id) != revision_id:
                continue
            if (allowed is not None and page_id not in allowed) or (scope.source_namespace == "bookstack" and page_id <= 0):
                continue
            state = page_states.get(page_id)
            if state is None or state["status"] != "published" or state["active_revision"] != revision_id:
                continue
            candidates.append(
                RetrievalCandidate(
                    page_id=page_id,
                    chunk_id=chunk_id,
                    parent_id=str(row["parent_id"] or ""),
                    revision_id=revision_id,
                    heading=str(row["heading"] or ""),
                    text=str(row["body"] or ""),
                    title=str(state["title"] or ""),
                    url=str(state["url"] or ""),
                    vector_rank=vector_rank.get(chunk_id),
                    lexical_rank=lexical_rank.get(chunk_id),
                    fusion_score=fused[chunk_id],
                    channel="hierarchy" if chunk_id in hierarchy_ids and chunk_id not in vector_rank and chunk_id not in lexical_rank else "hybrid",
                )
            )
            if len(candidates) >= limit:
                break
        return candidates

    def _hierarchy_ranks(self, query, limit, allowed, active_map, *, bookstack_only):
        match = fts_match(query)
        page_ids = self.store.metadata_page_ids(
            match, min(limit, 6), sorted(allowed) if allowed is not None else None, bookstack_only=bookstack_only,
        )
        if not page_ids:
            return []
        matched = {}
        for row in self.store.lexical_search(match, limit, page_ids=page_ids):
            page_id = int(row["page_id"])
            if active_map.get(page_id) == row["revision_id"]:
                matched.setdefault(page_id, str(row["chunk_id"]))
        chunks = []
        for page_id in page_ids:
            revision_id = active_map.get(page_id)
            if revision_id:
                chunk_id = matched.get(page_id) or self.store.first_chunk_id(page_id, revision_id)
                if chunk_id:
                    chunks.append(chunk_id)
        return chunks

    def _vector_ranks(self, query: str, allowed: Optional[set], limit: int, *, bookstack_only: bool = False) -> List[str]:
        fetch = max(limit, 1)
        if allowed is None:
            rows = self.vectors.query(query, fetch, where={"page_id": {"$gt": 0}}) if bookstack_only else self.vectors.query(query, fetch)
            return [row["chunk_id"] for row in rows]
        ids: List[str] = []
        ranked = []
        allowed_list = sorted(allowed)
        batch_size = max(1, self.acl_batch)
        query_options = {"embedding": self.vectors.embed_query(query)} if len(allowed_list) > batch_size else {}
        for start in range(0, len(allowed_list), batch_size):
            remaining_request_seconds()
            batch = allowed_list[start : start + batch_size]
            rows = self.vectors.query(query, fetch, where={"page_id": {"$in": batch}}, **query_options)
            ranked.extend(rows)
        ranked.sort(key=lambda row: row.get("distance") if row.get("distance") is not None else 999)
        for row in ranked:
            chunk_id = row["chunk_id"]
            if chunk_id not in ids:
                ids.append(chunk_id)
            if len(ids) >= fetch:
                break
        return ids

    def _lexical_ranks(self, query: str, allowed: Optional[set], active_map: Dict[int, str], limit: int, *, bookstack_only: bool = False) -> List[str]:
        page_ids = None if allowed is None else list(allowed)
        if bookstack_only and page_ids is None:
            rows = self.store.lexical_search(fts_match(query), limit, bookstack_only=True)
        else:
            rows = self.store.lexical_search(fts_match(query), limit, page_ids=page_ids)
        ids = []
        for row in rows:
            try:
                page_id = int(row["page_id"])
            except (TypeError, ValueError):
                continue
            if active_map.get(page_id) != str(row["revision_id"]):
                continue
            chunk_id = str(row["chunk_id"])
            if chunk_id not in ids:
                ids.append(chunk_id)
            if len(ids) >= limit:
                break
        return ids


def rank_candidates(
    query: str, candidates: Sequence[RetrievalCandidate], scorer=None,
) -> List[RetrievalCandidate]:
    query_terms = set(_FTS_TOKEN.findall(query.casefold()))
    scored = []
    for candidate in candidates:
        if scorer is None:
            searchable = f"{candidate.title} {candidate.heading} {candidate.text}".casefold()
            terms = set(_FTS_TOKEN.findall(searchable))
            score = len(query_terms & terms) / max(1, len(query_terms))
        else:
            score = float(scorer(query, candidate.text))
        scored.append(candidate.model_copy(update={"rerank_score": score, "channel": "reranker"}))
    return sorted(scored, key=lambda item: item.rerank_score or 0.0, reverse=True)


def dedupe_candidates(candidates: Sequence[RetrievalCandidate]) -> List[RetrievalCandidate]:
    kept: List[RetrievalCandidate] = []
    for candidate in candidates:
        tokens = set(fold(candidate.text).split())
        duplicate = False
        for existing in kept:
            if existing.page_id == candidate.page_id and existing.heading == candidate.heading:
                other = set(fold(existing.text).split())
                if tokens and other:
                    overlap = len(tokens & other) / len(tokens | other)
                    if overlap >= 0.8:
                        duplicate = True
                        break
        if not duplicate:
            kept.append(candidate)
    return kept
