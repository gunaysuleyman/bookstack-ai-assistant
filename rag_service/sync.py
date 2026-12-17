import os
import logging
import httpx
from typing import Dict, Any, List, Optional
from adaptive.contracts import PageDocument, SyncError
from adaptive.revision_approval import RevisionApprovals, has_restricted_marker
from html_cleaner import HTMLCleaner
from rag_engine import RAGEngine
from image_processor import ImageProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("BookStackSync")

class BookStackSync:
    def __init__(self, rag_engine: Optional[RAGEngine], approvals: Optional[RevisionApprovals] = None, *, text_only: bool = False):
        self.bookstack_url = os.getenv("BOOKSTACK_URL", "http://bookstack:80").rstrip("/")
        self.external_url = os.getenv("BOOKSTACK_EXTERNAL_URL", "http://localhost:6875").rstrip("/")
        self.token_id = os.getenv("BOOKSTACK_TOKEN_ID", "")
        self.token_secret = os.getenv("BOOKSTACK_TOKEN_SECRET", "")
        self.cleaner = HTMLCleaner()
        self.rag_engine = rag_engine
        self.approvals = approvals
        self.require_fresh_parents = approvals is not None or text_only
        self.image_processor = None if approvals is not None or text_only else ImageProcessor(db_dir=self.rag_engine.chroma_dir)
        
        self.book_cache: Dict[int, Dict[str, Any]] = {}
        self.chapter_cache: Dict[int, str] = {}

    def _get_headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Token {self.token_id}:{self.token_secret}",
            "Content-Type": "application/json"
        }

    def _require_credentials(self) -> None:
        if not self.token_id or not self.token_secret:
            raise SyncError("BookStack token id or secret is missing")

    def _get_book_details(self, book_id: int, client: httpx.Client) -> Dict[str, Any]:
        """Fetches parent book title and associated shelf names with caching."""
        if not book_id:
            return {"book_name": "General Library", "shelf_name": "General Shelf", "shelf_names": []}
        if not self.require_fresh_parents and book_id in self.book_cache:
            return self.book_cache[book_id]
        try:
            url = f"{self.bookstack_url}/api/books/{book_id}"
            res = client.get(url, headers=self._get_headers())
            if res.status_code == 200:
                data = res.json()
                bname = data.get("name", f"Book #{book_id}")
                
                # Fetch parent shelf if exists
                shelves = data.get("shelves", []) or []
                names = []
                if isinstance(shelves, list):
                    for shelf in shelves:
                        if isinstance(shelf, dict) and shelf.get("name"):
                            names.append(str(shelf["name"]))
                sname = " | ".join(names) if names else "General Shelf"
                res_dict = {"book_name": bname, "shelf_name": sname, "shelf_names": names}
                if not self.require_fresh_parents:
                    self.book_cache[book_id] = res_dict
                return res_dict
        except Exception as e:
            logger.warning(f"Could not fetch book {book_id}: {e}")
        
        if self.require_fresh_parents:
            raise SyncError(f"Could not verify BookStack book {book_id}")
        res_dict = {"book_name": f"Book #{book_id}", "shelf_name": "General Shelf", "shelf_names": []}
        self.book_cache[book_id] = res_dict
        return res_dict

    def _get_chapter_name(self, chapter_id: int, client: httpx.Client) -> str:
        """Fetches chapter title by chapter_id with caching."""
        if not chapter_id:
            return "General Chapter"
        if not self.require_fresh_parents and chapter_id in self.chapter_cache:
            return self.chapter_cache[chapter_id]
        try:
            url = f"{self.bookstack_url}/api/chapters/{chapter_id}"
            res = client.get(url, headers=self._get_headers())
            if res.status_code == 200:
                name = res.json().get("name", f"Chapter #{chapter_id}")
                if not self.require_fresh_parents:
                    self.chapter_cache[chapter_id] = name
                return name
        except Exception as e:
            logger.warning(f"Could not fetch chapter {chapter_id}: {e}")
        if self.require_fresh_parents:
            raise SyncError(f"Could not verify BookStack chapter {chapter_id}")
        return f"Chapter #{chapter_id}"

    def load_page(self, page_id: int, timeout: float = 30.0) -> Optional[PageDocument]:
        """Read one page. 404 returns None. Credential, HTTP, and network failures raise SyncError."""
        if self.approvals is not None and page_id not in self.approvals.digests:
            return None
        self._require_credentials()
        url = f"{self.bookstack_url}/api/pages/{page_id}"
        try:
            with httpx.Client(timeout=timeout) as client:
                res = client.get(url, headers=self._get_headers())
                if res.status_code == 404:
                    logger.info(f"Page {page_id} not found in BookStack.")
                    return None
                if res.status_code >= 400:
                    raise SyncError(f"BookStack page {page_id} failed with HTTP {res.status_code}")
                page_data = res.json()

                book_id = page_data.get("book_id")
                book_info = self._get_book_details(book_id, client) if book_id else {"book_name": "General Library", "shelf_name": "General Shelf", "shelf_names": []}
                page_data["book_name"] = book_info["book_name"]
                page_data["shelf_name"] = book_info["shelf_name"]
                page_data["shelf_names"] = book_info.get("shelf_names") or []

                chapter_id = page_data.get("chapter_id")
                page_data["chapter_name"] = self._get_chapter_name(chapter_id, client) if chapter_id else "General Chapter"

                raw_tags = page_data.get("tags", [])
                tag_parts = []
                if raw_tags and isinstance(raw_tags, list):
                    for tag in raw_tags:
                        tag_name = tag.get("name", "").strip()
                        tag_value = tag.get("value", "").strip()
                        if tag_name and tag_value:
                            tag_parts.append(f"{tag_name}: {tag_value}")
                        elif tag_name:
                            tag_parts.append(tag_name)
                page_data["tags_str"] = ", ".join(tag_parts)

            page_data["url"] = f"{self.external_url}/link/{page_id}"
            html_content = page_data.get("html", "")
            image_descriptions = {}
            if self.image_processor is None and any(
                has_restricted_marker(str(page_data.get(field) or ""))
                for field in ("name", "markdown", "html", "book_name", "chapter_name", "shelf_names", "tags_str")
            ):
                return None
            if html_content and self.image_processor is not None:
                try:
                    image_descriptions = self.image_processor.process_page_images(
                        page_id=page_id,
                        html_content=html_content,
                        auth_headers=self._get_headers()
                    )
                    if image_descriptions:
                        logger.info(f"Page ID {page_id}: Processed {len(image_descriptions)} images with visual descriptions.")
                except Exception as img_err:
                    logger.warning(f"Image processing failed for page {page_id}: {img_err}")

            raw_markdown = page_data.get("markdown", "")
            if raw_markdown and isinstance(raw_markdown, str) and raw_markdown.strip() and not image_descriptions:
                markdown = raw_markdown.strip()
                logger.info(f"Page ID {page_id}: Used direct Markdown from BookStack API.")
            else:
                markdown = self.cleaner.clean_to_markdown(html_content, image_descriptions=image_descriptions)
                logger.info(f"Page ID {page_id}: Converted HTML content to Markdown with visual context.")

            visuals = self.cleaner.visual_passages(html_content, image_descriptions) if self.image_processor is not None else []
            text_markdown = self.cleaner.clean_to_markdown(html_content) if visuals else None
            page = PageDocument(
                page_id=int(page_id),
                name=str(page_data.get("name") or ""),
                markdown=markdown,
                text_markdown=text_markdown,
                visuals=visuals,
                book_id=int(page_data.get("book_id") or 0),
                book_name=str(page_data.get("book_name") or "General Library"),
                chapter_id=int(page_data.get("chapter_id") or 0),
                chapter_name=str(page_data.get("chapter_name") or "General Chapter"),
                shelf_names=list(page_data.get("shelf_names") or []),
                tags_str=str(page_data.get("tags_str") or ""),
                url=str(page_data.get("url") or ""),
                updated_at=str(page_data.get("updated_at") or ""),
            )
            return page if self.approvals is None or self.approvals.allows(page) else None
        except SyncError:
            raise
        except Exception as exc:
            logger.error(f"Error syncing page ID {page_id}: {exc}")
            raise SyncError(f"Error syncing page ID {page_id}: {exc}") from exc

    def index_loaded_page(self, page: PageDocument) -> None:
        page_data = {
            "id": page.page_id,
            "name": page.name,
            "book_id": page.book_id,
            "book_name": page.book_name,
            "chapter_id": page.chapter_id,
            "chapter_name": page.chapter_name,
            "shelf_name": page.shelf_label(),
            "shelf_names": list(page.shelf_names),
            "tags_str": page.tags_str,
            "url": page.url,
            "updated_at": page.updated_at,
        }
        chunks = self.cleaner.chunk_markdown(page.markdown, page_data)
        self.rag_engine.add_page_chunks(page.page_id, chunks)

    def sync_single_page(self, page_id: int) -> None:
        """Syncs a single page by ID with full 4-tier hierarchy metadata."""
        page = self.load_page(page_id)
        if page is None:
            logger.info(f"Page {page_id} not found in BookStack. Removing from vector index.")
            self.rag_engine.delete_page(page_id)
            return
        self.index_loaded_page(page)
        logger.info(
            f"Synced page ID {page_id}: '{page.name}' "
            f"under Shelf: '{page.shelf_label()}' > "
            f"Book: '{page.book_name}' > "
            f"Chapter: '{page.chapter_name}'"
        )

    def reconcile(self, store, indexer) -> dict:
        from adaptive.jobs import apply_reconcile

        return apply_reconcile(
            store, indexer, self.load_page, self.list_page_stubs,
            legacy=self if self.approvals is None else None, verify_all=self.approvals is not None,
            local_page_ids=store.list_page_ids(bookstack_only=True),
        )

    def list_page_stubs(self) -> List[dict]:
        """List id and updated_at for every page. HTTP and network failures raise SyncError."""
        self._require_credentials()
        url = f"{self.bookstack_url}/api/pages"
        pages: List[dict] = []
        seen_ids = set()
        expected_total = None
        count = 100
        try:
            with httpx.Client(timeout=30.0) as client:
                while True:
                    offset = len(pages)
                    res = client.get(f"{url}?count={count}&offset={offset}", headers=self._get_headers())
                    if res.status_code >= 400:
                        raise SyncError(f"BookStack page list failed with HTTP {res.status_code}")
                    data = res.json()
                    batch = data.get("data")
                    total = data.get("total")
                    if not isinstance(batch, list) or type(total) is not int or total < 0:
                        raise SyncError("BookStack page list returned invalid pagination")
                    if expected_total is not None and total != expected_total:
                        raise SyncError("BookStack page list total changed during pagination")
                    expected_total = total
                    if offset + len(batch) > total or (not batch and offset < total):
                        raise SyncError("BookStack page list returned an incomplete or inconsistent scan")
                    for page in batch:
                        page_id = int(page["id"])
                        if not 1 <= page_id <= 2**63 - 1:
                            raise SyncError("BookStack page list returned an invalid page ID")
                        if page_id in seen_ids:
                            raise SyncError("BookStack page list returned a duplicate page ID")
                        seen_ids.add(page_id)
                        pages.append({"id": page_id, "updated_at": str(page.get("updated_at") or "")})
                    if len(pages) == total:
                        break
        except SyncError:
            raise
        except Exception as exc:
            logger.error(f"Failed to list BookStack pages: {exc}")
            raise SyncError(f"Failed to list BookStack pages: {exc}") from exc
        return pages

    def delete_page(self, page_id: int):
        """Deletes page chunks from vector store."""
        self.rag_engine.delete_page(page_id)

    def sync_all_pages(self) -> int:
        """Syncs all pages from BookStack REST API. A failed page fails the run."""
        stubs = self.list_page_stubs()
        for stub in stubs:
            self.sync_single_page(int(stub["id"]))
        logger.info(f"Full synchronization finished. Total pages synced: {len(stubs)}")
        return len(stubs)
