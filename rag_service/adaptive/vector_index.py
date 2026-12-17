import os
from typing import List, Optional, Sequence

import chromadb
from chromadb.config import Settings as ChromaSettings

from adaptive.embeddings import collection_embedding_id


class VectorIndex:
    def __init__(self, path: str, collection_name: str, embedding_function):
        os.makedirs(path, exist_ok=True)
        self.path = path
        self.collection_name = collection_name
        self.embedding_function = embedding_function
        self.embedding_model_id = collection_embedding_id(embedding_function)
        self.embed_calls = 0
        self.client = chromadb.PersistentClient(
            path=path,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self._open_collection()

    def _open_collection(self):
        metadata = {"hnsw:space": "cosine", "embedding_model": self.embedding_model_id}
        try:
            existing = self.client.get_collection(name=self.collection_name)
        except Exception:
            existing = None
        if existing is not None and (existing.metadata or {}).get("embedding_model") != self.embedding_model_id:
            raise RuntimeError(
                f"Embedding model mismatch for collection {self.collection_name!r}: "
                f"stored={(existing.metadata or {}).get('embedding_model')!r}, configured={self.embedding_model_id!r}. "
                "The existing index was preserved. Build a new versioned collection and reconcile it before switching."
            )
        return self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_function,
            metadata=metadata,
        )

    def warm_search(self) -> None:
        # Exercise the stored graph before the first admitted search. A stored
        # vector avoids a provider call and no document content leaves Chroma.
        sample = self.collection.get(limit=1, include=["embeddings"]).get("embeddings")
        if sample is not None and len(sample):
            embedding = [float(value) for value in sample[0]]
            self.collection.query(query_embeddings=[embedding], n_results=1, include=[])

    def add(self, ids: Sequence[str], documents: Sequence[str], metadatas: Sequence[dict]) -> None:
        if not ids:
            return
        self.embed_calls += 1
        embed_documents = getattr(type(self.embedding_function), "embed_documents", None)
        if callable(embed_documents):
            # Provider embeddings carry the page id of every chunk so the egress guard can check it.
            page_ids = [int(metadata["page_id"]) for metadata in metadatas]
            embeddings = self.embedding_function.embed_documents(list(documents), page_ids)
            self.collection.upsert(
                ids=list(ids), documents=list(documents), metadatas=list(metadatas), embeddings=embeddings,
            )
            return
        self.collection.upsert(ids=list(ids), documents=list(documents), metadatas=list(metadatas))

    def delete(self, ids: Sequence[str]) -> None:
        if not ids:
            return
        self.collection.delete(ids=list(ids))

    def embed_query(self, text: str) -> Sequence[float]:
        if "embed_query" in type(self.embedding_function).__dict__:
            return self.embedding_function.embed_query(text)
        return self.embedding_function([text])[0]

    def query(
        self, text: str, n_results: int, where: Optional[dict] = None, *, embedding: Optional[Sequence[float]] = None,
    ) -> List[dict]:
        if n_results <= 0:
            return []
        try:
            available = self.collection.count()
        except Exception:
            available = n_results
        if available <= 0:
            return []
        n_results = min(n_results, available)
        kwargs = {
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        if embedding is not None:
            kwargs["query_embeddings"] = [[float(value) for value in embedding]]
        elif "embed_query" in type(self.embedding_function).__dict__:
            kwargs["query_embeddings"] = [self.embedding_function.embed_query(text)]
        else:
            kwargs["query_texts"] = [text]
        result = self.collection.query(**kwargs)
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]
        ids = (result.get("ids") or [[]])[0]
        rows = []
        for chunk_id, doc, meta, distance in zip(ids, docs, metas, distances):
            rows.append(
                {
                    "chunk_id": chunk_id,
                    "document": doc,
                    "metadata": meta or {},
                    "distance": distance,
                }
            )
        return rows
