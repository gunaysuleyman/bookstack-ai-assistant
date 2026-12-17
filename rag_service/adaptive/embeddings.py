import atexit
import hashlib
import math
import os
import re
from contextlib import nullcontext
from threading import Lock
from typing import Dict, List, Optional, Sequence

import httpx

from adaptive.request_limits import remaining_request_seconds
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.utils import embedding_functions

from adaptive.egress_policy import authorize_outbound
from adaptive.provider import redact_secrets


_TOKEN = re.compile(r"\w+", re.UNICODE)
OPENAI_EMBEDDING_MODELS = {"text-embedding-3-small", "text-embedding-3-large"}
_openai_client_lock = Lock()
_openai_client: httpx.Client | None = None


def _shared_openai_client() -> httpx.Client:
    global _openai_client
    with _openai_client_lock:
        if _openai_client is None:
            _openai_client = httpx.Client()
            atexit.register(_openai_client.close)
        return _openai_client


class HashEmbeddingFunction(EmbeddingFunction[Documents]):
    """Deterministic bag-of-words vectors for offline tests.

    This is not all-MiniLM-L6-v2 and must not be reported as semantic quality.
    """

    def __init__(self, dim: int = 64):
        self.dim = dim

    def __call__(self, input: Documents) -> Embeddings:
        return [self._embed(text or "") for text in input]

    @staticmethod
    def name() -> str:
        return "hash-bow"

    def get_config(self) -> Dict[str, int]:
        return {"dim": self.dim}

    @staticmethod
    def build_from_config(config: Dict[str, int]) -> "HashEmbeddingFunction":
        return HashEmbeddingFunction(dim=int(config.get("dim", 64)))

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> List[str]:
        return ["cosine", "l2", "ip"]

    def max_tokens(self) -> int:
        return 256

    def _embed(self, text: str) -> List[float]:
        vector = [0.0] * self.dim
        for token in _TOKEN.findall(text.lower()):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]


class GeminiEmbeddingFunction(EmbeddingFunction[Documents]):
    """Gemini embedding model for indexing and query vectors.

    The API key is sent in a header. Vectors are L2-normalized so a reduced
    output dimension remains usable for cosine search.
    """

    def __init__(
        self,
        model_id: str = "gemini-embedding-001",
        api_key: str = "",
        output_dimensionality: int = 768,
        task_type: str = "RETRIEVAL_DOCUMENT",
        timeout_s: float = 60.0,
        batch_size: int = 32,
        transport: object = None,
    ):
        self.model_id = model_id
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.output_dimensionality = output_dimensionality
        self.task_type = task_type
        self.timeout_s = timeout_s
        self.batch_size = batch_size
        self.transport = transport

    def __call__(self, input: Documents) -> Embeddings:
        # Chroma's own path carries no page ids; the egress guard refuses it in policy mode.
        return self._embed(list(input), self.task_type)

    def embed_documents(self, texts: Sequence[str], page_ids: Sequence[int]) -> Embeddings:
        return self._embed(list(texts), self.task_type, page_ids=_one_page_per_text(texts, page_ids))

    def embed_query(self, text: str) -> List[float]:
        return self._embed([text], "RETRIEVAL_QUERY", kind="embedding_query")[0]

    @staticmethod
    def name() -> str:
        return "gemini-embedding-001"

    def get_config(self) -> Dict[str, str]:
        return {"model_id": self.model_id, "output_dimensionality": str(self.output_dimensionality)}

    @staticmethod
    def build_from_config(config: Dict[str, str]) -> "GeminiEmbeddingFunction":
        return GeminiEmbeddingFunction(
            model_id=str(config.get("model_id") or "gemini-embedding-001"),
            output_dimensionality=int(config.get("output_dimensionality") or 768),
        )

    def default_space(self) -> str:
        return "cosine"

    def supported_spaces(self) -> List[str]:
        return ["cosine", "l2", "ip"]

    def max_tokens(self) -> int:
        return 2048

    def _embed(
        self, texts: List[str], task_type: str, *, page_ids: Optional[List[int]] = None,
        kind: str = "embedding_document",
    ) -> Embeddings:
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY is required for Gemini embeddings")
        vectors: Embeddings = []
        for start in range(0, len(texts), self.batch_size):
            batch = [text if text else " " for text in texts[start : start + self.batch_size]]
            batch_ids = None if page_ids is None else page_ids[start : start + self.batch_size]
            vectors.extend(self._embed_batch(batch, task_type, page_ids=batch_ids, kind=kind))
        return vectors

    def _embed_batch(
        self, texts: List[str], task_type: str, *, page_ids: Optional[List[int]] = None,
        kind: str = "embedding_document",
    ) -> Embeddings:
        model = self.model_id
        if not model.startswith("models/"):
            model = f"models/{model}"
        url = f"https://generativelanguage.googleapis.com/v1beta/{model}:batchEmbedContents"
        payload = {
            "requests": [
                {
                    "model": model,
                    "content": {"parts": [{"text": text}]},
                    "taskType": task_type,
                    "outputDimensionality": self.output_dimensionality,
                }
                for text in texts
            ]
        }
        authorize_outbound(kind, "query_embedding" if kind == "embedding_query" else "document_embedding", payload, page_ids)
        try:
            with httpx.Client(timeout=remaining_request_seconds(self.timeout_s), transport=self.transport) as client:
                response = client.post(
                    url,
                    headers={"x-goog-api-key": self.api_key},
                    json=payload,
                )
            response.raise_for_status()
            data = response.json()
        except Exception as exc:
            cleaned = redact_secrets(str(exc), [self.api_key])
            raise RuntimeError(f"Gemini embedding failed: {cleaned}") from None
        rows = data.get("embeddings") or []
        if len(rows) != len(texts):
            raise RuntimeError("Gemini embedding failed: incomplete batch")
        return [_normalize(list(row.get("values") or [])) for row in rows]


def _one_page_per_text(texts: Sequence[str], page_ids: Sequence[int]) -> List[int]:
    """Each document text declares exactly one page; batches slice both lists together."""
    ids = [int(page_id) for page_id in page_ids]
    if len(ids) != len(texts):
        raise ValueError("embed_documents needs exactly one page id per text")
    return ids


def _normalize(vector: List[float]) -> List[float]:
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


class OpenAIEmbeddingFunction(EmbeddingFunction[Documents]):
    def __init__(
        self,
        model_id: str = "text-embedding-3-small",
        api_key: str = "",
        transport: httpx.BaseTransport | None = None,
    ):
        self.model_id = model_id
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.transport = transport
        if self.api_key and self.transport is None:
            _shared_openai_client()

    @staticmethod
    def name() -> str:
        return "openai-embeddings"

    def get_config(self) -> Dict[str, str]:
        return {"model_id": self.model_id}

    @staticmethod
    def build_from_config(config: Dict[str, str]) -> "OpenAIEmbeddingFunction":
        return OpenAIEmbeddingFunction(model_id=config["model_id"])

    def default_space(self) -> str:
        return "cosine"

    def __call__(self, input: Documents) -> Embeddings:
        # Chroma's own path carries no page ids; the egress guard refuses it in policy mode.
        return self._embed(list(input))

    def embed_documents(self, texts: Sequence[str], page_ids: Sequence[int]) -> Embeddings:
        return self._embed(list(texts), page_ids=_one_page_per_text(texts, page_ids))

    def embed_query(self, text: str) -> List[float]:
        return self._embed([text], kind="embedding_query")[0]

    def _embed(
        self, input: List[str], *, page_ids: Optional[List[int]] = None, kind: str = "embedding_document",
    ) -> Embeddings:
        if not input:
            return []
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAI embeddings")

        vectors = []
        client_context = (
            nullcontext(_shared_openai_client()) if self.transport is None
            else httpx.Client(transport=self.transport)
        )
        with client_context as client:
            for start in range(0, len(input), 32):
                batch = [text if text and text.strip() else " " for text in input[start:start + 32]]
                body = {"model": self.model_id, "input": batch, "encoding_format": "float"}
                authorize_outbound(
                    kind, "query_embedding" if kind == "embedding_query" else "document_embedding", body,
                    None if page_ids is None else page_ids[start:start + 32],
                )
                try:
                    response = client.post(
                        "https://api.openai.com/v1/embeddings",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json=body,
                        timeout=remaining_request_seconds(60.0),
                    )
                    response.raise_for_status()
                    rows = sorted(response.json()["data"], key=lambda row: row["index"])
                    if [row["index"] for row in rows] != list(range(len(batch))):
                        raise ValueError("Incomplete embedding batch")
                    vectors.extend(row["embedding"] for row in rows)
                except (httpx.HTTPError, AttributeError, KeyError, TypeError, ValueError) as exc:
                    cleaned = redact_secrets(str(exc), [self.api_key])
                    raise RuntimeError(f"OpenAI embedding failed: {cleaned}") from None
        return vectors


def collection_embedding_id(embedding_function, default: str = "") -> str:
    if isinstance(embedding_function, OpenAIEmbeddingFunction):
        return embedding_function.model_id
    name = getattr(embedding_function, "name", None)
    if callable(name):
        try:
            return str(name())
        except TypeError:
            return str(name)
    return str(name or default)


def build_embedding(model_id: str = ""):
    chosen = model_id or os.getenv("EMBEDDING_MODEL_ID", "gemini-embedding-001")
    if chosen == "hash-bow":
        return HashEmbeddingFunction()
    if chosen == "all-MiniLM-L6-v2":
        return embedding_functions.DefaultEmbeddingFunction()
    if chosen in OPENAI_EMBEDDING_MODELS:
        return OpenAIEmbeddingFunction(model_id=chosen)
    if chosen.removeprefix("models/").startswith("gemini-"):
        return GeminiEmbeddingFunction(model_id=chosen)
    raise ValueError(f"Unsupported EMBEDDING_MODEL_ID: {chosen}")
