from typing import Annotated, Optional

from pydantic import BaseModel, Field, StringConstraints

from adaptive.auth import acl_version_for, fingerprint_for
from adaptive.contracts import AuthorizationScope, PageDocument
from adaptive.store import StateStore


DocumentId = Annotated[str, StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=255)]


class SourceDocument(BaseModel):
    title: str = Field(min_length=1, max_length=500)
    markdown: str = Field(max_length=1_000_000)
    url: str = Field(default="", max_length=2048, pattern=r"^(?:https?://[^\s]+)?$")
    updated_at: str = Field(default="", max_length=100)


class SourceGrant(BaseModel):
    user_id: str = Field(min_length=1, max_length=255)
    document_ids: list[DocumentId] = Field(max_length=10000)


class SourceAdapter:
    """Map source identifiers to stable internal IDs, separate from BookStack's positive IDs."""

    def __init__(self, store: StateStore, source: str):
        self.store = store
        self.source = source

    def queue_upsert(self, document_id: str, document: SourceDocument) -> int:
        page_id = self.store.allocate_source_id(self.source, document_id)
        book_id = self.store.allocate_source_id(self.source, "")
        page = PageDocument(
            page_id=page_id,
            name=document.title,
            markdown=document.markdown,
            url=document.url,
            updated_at=document.updated_at,
            book_id=book_id,
            book_name=self.source,
        )
        return self.store.enqueue(page_id, "page_upsert", page.model_dump())

    def queue_delete(self, document_id: str) -> Optional[int]:
        page_id = self.store.source_page_id(self.source, document_id)
        if page_id is None:
            return None
        return self.store.enqueue(page_id, "page_delete")

    def scope(self, grant: SourceGrant, now: int, ttl: int) -> AuthorizationScope:
        ids = []
        for document_id in dict.fromkeys(grant.document_ids):
            page_id = self.store.source_page_id(self.source, document_id)
            if page_id is None:
                raise KeyError(document_id)
            ids.append(page_id)
        principal = f"source:{self.source}:{grant.user_id}"
        version = acl_version_for(ids)
        return AuthorizationScope(
            principal=principal,
            is_admin=False,
            can_use_ai=True,
            allowed_page_ids=ids,
            fingerprint=fingerprint_for(principal, ids, version),
            acl_version=version,
            issued_at=now,
            expires_at=now + ttl,
            source_namespace=self.source,
        )
