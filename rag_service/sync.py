import html as html_module
import os
import re
import logging
import threading
import httpx
from contextlib import nullcontext
from typing import Dict, Any, List, Optional
from urllib.parse import urlparse
from adaptive.ai_tag import ai_allowed, without_ai_tag
from adaptive.contracts import ImageOrigin, PageDocument, SyncError
from adaptive.internal_links import LinkRewriter, LinkTarget, bookstack_hosts, sanitize_text
from adaptive.denylist import RestrictedSet
from adaptive.egress_policy import EgressBinding, EgressDenied, EgressPolicy, active_guard, bind_egress, current_binding
from adaptive.revision_approval import RevisionApprovals, has_restricted_marker
from html_cleaner import HTMLCleaner
from rag_engine import RAGEngine
from image_processor import ImageProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("BookStackSync")
_INCLUDE_TAG = re.compile(r"\{\{@\s*(\d+)")
_MAX_INCLUDE_DEPTH = 5
_IMAGE_VARIANT = re.compile(r"/(?:scaled-\d+-\d*|thumbs-\d+-\d+)/")


class DenylistIncomplete(SyncError):
    """A denied book, chapter or page id is not visible to the BookStack token."""


def _int(value) -> int:
    return value if type(value) is int else 0


class BookStackSync:
    def __init__(
        self,
        rag_engine: Optional[RAGEngine],
        approvals: Optional[RevisionApprovals] = None,
        *,
        text_only: bool = False,
        policy: Optional[EgressPolicy] = None,
    ):
        self.bookstack_url = os.getenv("BOOKSTACK_URL", "http://bookstack:80").rstrip("/")
        self.external_url = os.getenv("BOOKSTACK_EXTERNAL_URL", "http://localhost:6875").rstrip("/")
        self.token_id = os.getenv("BOOKSTACK_TOKEN_ID", "")
        self.token_secret = os.getenv("BOOKSTACK_TOKEN_SECRET", "")
        # Policy mode never emits a link target into page text.
        self.cleaner = HTMLCleaner(ignore_links=policy is not None)
        self.hosts = bookstack_hosts()
        self.rag_engine = rag_engine
        self.approvals = approvals
        self.policy = policy
        self.require_fresh_parents = approvals is not None or policy is not None or text_only
        if approvals is not None or text_only:
            self.image_processor = None
        elif policy is not None:
            db_dir = self.rag_engine.chroma_dir if self.rag_engine is not None else None
            self.image_processor = ImageProcessor(db_dir=db_dir, origin_resolver=self._image_origin)
        else:
            self.image_processor = ImageProcessor(db_dir=self.rag_engine.chroma_dir)
        
        self.book_cache: Dict[int, Dict[str, Any]] = {}
        self.chapter_cache: Dict[int, Dict[str, Any]] = {}

    def _get_headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Token {self.token_id}:{self.token_secret}",
            "Content-Type": "application/json"
        }

    def _require_credentials(self) -> None:
        if not self.token_id or not self.token_secret:
            raise SyncError("BookStack token id or secret is missing")

    @staticmethod
    def _one_read(shared_reads: Optional[dict], key: tuple):
        """Pages checked side by side wait for each other's read of the same book or chapter instead of repeating it."""
        return nullcontext() if shared_reads is None else shared_reads.setdefault(("lock", *key), threading.Lock())

    def _get_book_details(self, book_id: int, client: httpx.Client, shared_reads: Optional[dict] = None) -> Dict[str, Any]:
        with self._one_read(shared_reads, ("book", book_id)):
            return self._read_book_details(book_id, client, shared_reads)

    def _get_chapter_details(
        self, chapter_id: int, client: httpx.Client, shared_reads: Optional[dict] = None,
    ) -> Dict[str, Any]:
        with self._one_read(shared_reads, ("chapter", chapter_id)):
            return self._read_chapter_details(chapter_id, client, shared_reads)

    def _read_book_details(
        self, book_id: int, client: httpx.Client, shared_reads: Optional[dict] = None,
    ) -> Dict[str, Any]:
        """Fetches parent book title and associated shelf names with caching.

        ``shared_reads`` holds the reads of one live verification: a book is read once per verification."""
        if not book_id:
            return {"book_name": "General Library", "shelf_name": "General Shelf", "shelf_names": []}
        if not self.require_fresh_parents and book_id in self.book_cache:
            return self.book_cache[book_id]
        if shared_reads is not None and ("book", book_id) in shared_reads:
            return dict(shared_reads[("book", book_id)])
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
                res_dict = {"book_name": bname, "shelf_name": sname, "shelf_names": names, "tags": data.get("tags")}
                if not self.require_fresh_parents:
                    self.book_cache[book_id] = res_dict
                if shared_reads is not None:
                    shared_reads[("book", book_id)] = dict(res_dict, shelf_names=list(names))
                return res_dict
        except Exception as e:
            logger.warning(f"Could not fetch book {book_id}: {e}")
        
        if self.require_fresh_parents:
            raise SyncError(f"Could not verify BookStack book {book_id}")
        res_dict = {"book_name": f"Book #{book_id}", "shelf_name": "General Shelf", "shelf_names": []}
        self.book_cache[book_id] = res_dict
        return res_dict

    def _read_chapter_details(
        self, chapter_id: int, client: httpx.Client, shared_reads: Optional[dict] = None,
    ) -> Dict[str, Any]:
        """Fetches chapter title and tags by chapter_id with caching (``shared_reads``: as for books)."""
        if not chapter_id:
            return {"name": "General Chapter", "tags": []}
        if not self.require_fresh_parents and chapter_id in self.chapter_cache:
            return self.chapter_cache[chapter_id]
        if shared_reads is not None and ("chapter", chapter_id) in shared_reads:
            return shared_reads[("chapter", chapter_id)]
        try:
            url = f"{self.bookstack_url}/api/chapters/{chapter_id}"
            res = client.get(url, headers=self._get_headers())
            if res.status_code == 200:
                data = res.json()
                details = {"name": data.get("name", f"Chapter #{chapter_id}"), "tags": data.get("tags")}
                if not self.require_fresh_parents:
                    self.chapter_cache[chapter_id] = details
                if shared_reads is not None:
                    shared_reads[("chapter", chapter_id)] = details
                return details
        except Exception as e:
            logger.warning(f"Could not fetch chapter {chapter_id}: {e}")
        if self.require_fresh_parents:
            raise SyncError(f"Could not verify BookStack chapter {chapter_id}")
        return {"name": f"Chapter #{chapter_id}", "tags": None}

    def load_page(
        self, page_id: int, timeout: float = 30.0, *, with_images: bool = True, resolve_links: Optional[bool] = None,
        shared_reads: Optional[dict] = None,
    ) -> Optional[PageDocument]:
        """Read one page. 404 returns None. Credential, HTTP, and network failures raise SyncError.

        In policy mode a restricted page also returns None, before any image is fetched or described.
        ``with_images=False`` reads text and parent metadata only (used for live binding checks). Internal links are
        resolved and rewritten (policy mode) only for a page that is being indexed: ``resolve_links`` defaults to
        ``with_images``. ``shared_reads``: book and chapter reads shared within one live verification.
        """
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
                book_info = self._get_book_details(book_id, client, shared_reads) if book_id else {"book_name": "General Library", "shelf_name": "General Shelf", "shelf_names": []}
                page_data["book_name"] = book_info["book_name"]
                page_data["shelf_name"] = book_info["shelf_name"]
                page_data["shelf_names"] = book_info.get("shelf_names") or []

                chapter_id = page_data.get("chapter_id")
                chapter = (
                    self._get_chapter_details(chapter_id, client, shared_reads) if chapter_id
                    else {"name": "General Chapter", "tags": []}
                )
                page_data["chapter_name"] = chapter["name"]
                page_data["ai_allowed"] = ai_allowed(page_data.get("tags"), chapter["tags"], book_info.get("tags"))

                tag_parts = []
                for tag in without_ai_tag(page_data.get("tags")):
                    tag_name = (tag.get("name") or "").strip()
                    tag_value = (tag.get("value") or "").strip()
                    if tag_name and tag_value:
                        tag_parts.append(f"{tag_name}: {tag_value}")
                    elif tag_name:
                        tag_parts.append(tag_name)
                page_data["tags_str"] = ", ".join(tag_parts)

            page_data["url"] = f"{self.external_url}/link/{page_id}"
            html_content = page_data.get("html", "")
            image_descriptions = {}
            if self.policy is not None:
                return self._load_policy_page(
                    page_id, page_data, html_content, with_images,
                    with_images if resolve_links is None else resolve_links,
                )
            if self.image_processor is None and any(
                has_restricted_marker(str(page_data.get(field) or ""))
                for field in ("name", "markdown", "html", "book_name", "chapter_name", "shelf_names", "tags_str")
            ):
                return None
            if html_content and self.image_processor is not None and with_images:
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
        except (SyncError, EgressDenied):
            raise
        except Exception as exc:
            logger.error(f"Error syncing page ID {page_id}: {exc}")
            raise SyncError(f"Error syncing page ID {page_id}: {exc}") from exc

    def _policy_document(self, page_id: int, page_data: Dict[str, Any], markdown: str, **extra) -> PageDocument:
        return PageDocument(
            page_id=int(page_id),
            name=str(page_data.get("name") or ""),
            markdown=markdown,
            book_id=int(page_data.get("book_id") or 0),
            book_name=str(page_data.get("book_name") or "General Library"),
            chapter_id=int(page_data.get("chapter_id") or 0),
            chapter_name=str(page_data.get("chapter_name") or "General Chapter"),
            shelf_names=list(page_data.get("shelf_names") or []),
            tags_str=str(page_data.get("tags_str") or ""),
            ai_allowed=page_data.get("ai_allowed") is True,
            url=str(page_data.get("url") or ""),
            updated_at=str(page_data.get("updated_at") or ""),
            **extra,
        )

    def _load_policy_page(
        self, page_id: int, page_data: Dict[str, Any], html_content: str, with_images: bool,
        resolve_links: bool = False,
    ) -> Optional[PageDocument]:
        """Policy mode builds page text from BookStack's rendered HTML only, never from raw markdown.

        For a page that is being indexed (``resolve_links``) every link is resolved and its text allowlisted,
        image alt text and descriptions are sanitised, and any refusal by the egress guard propagates.
        """
        # Location first: a page in a denied place must join the denylist even when its text also has a marker.
        located = self.policy.location_restriction(
            int(page_id), int(page_data.get("book_id") or 0), int(page_data.get("chapter_id") or 0),
        )
        if located is not None:
            self._note_restricted(page_id, page_data)
            logger.info("Page %s is restricted by the egress policy (%s); it will not be indexed", page_id, located)
            return None
        if self.policy.require_ai_tag and page_data.get("ai_allowed") is not True:
            logger.info("Page %s has no AI: true tag (own, chapter or book); it stays out of the assistant", page_id)
            return None
        raw_markdown = page_data.get("markdown", "")
        if has_restricted_marker(str(html_content or "")) or (
            isinstance(raw_markdown, str) and has_restricted_marker(raw_markdown)
        ):
            logger.info("Page %s is restricted by the egress policy (marker); it will not be indexed", page_id)
            return None
        # BookStack renders {{@id}} includes into `html` with the API token's permissions. The unrendered source is
        # read only to find them; every included page must be allowed, or the whole page is held back.
        include_ids = self._include_ids(page_id, page_data)
        included: List[ImageOrigin] = []
        if resolve_links or with_images:
            resolved = self._resolve_includes(page_id, include_ids)
            if resolved is None:
                logger.info("Page %s includes a restricted, missing or unreadable page; it will not be indexed", page_id)
                return None
            included = resolved
        dependencies = {"included_pages": included, "include_ids": include_ids}
        rewriter = None
        if resolve_links or with_images:
            # Links into BookStack lose their URL; any link not to an external host or an allowed page loses its text.
            rewriter = LinkRewriter(self._link_decider(page_id), self._page_base_url(page_id, page_data), self.hosts)
            html_content = rewriter.html(html_content)
            page_data = {**page_data, "tags_str": sanitize_text(str(page_data.get("tags_str") or ""), self.hosts)}

        def clean(markdown: str) -> str:
            return sanitize_text(markdown, self.hosts) if rewriter is not None else markdown

        text_markdown = clean(self.cleaner.clean_to_markdown(html_content))
        linked = self._linked_refs(rewriter, page_id)
        if linked is None:
            return None
        text_page = self._policy_document(page_id, page_data, text_markdown, linked_pages=linked, **dependencies)
        reason = self.policy.restriction(text_page)
        if reason is not None:
            logger.info("Page %s is restricted by the egress policy (%s); it will not be indexed", page_id, reason)
            return None
        if not with_images or self.image_processor is None or not html_content:
            return text_page
        binding = EgressBinding(recheck=self._ingest_rechecker(text_page))
        binding.grant([text_page])
        origins_by_src: Dict[str, List[int]] = {}
        with bind_egress(binding):
            # EgressDenied is not caught: a refused vision call holds the whole page back.
            descriptions = self.image_processor.process_page_images(
                page_id=page_id, html_content=html_content, auth_headers=self._get_headers(),
                origins_out=origins_by_src,
            )
        if not descriptions:
            return text_page
        origin_ids = sorted({
            origin for src in descriptions for origin in origins_by_src.get(src, []) if origin != int(page_id)
        })
        origins = []
        owners = binding.cache.get("owners", {})
        for origin_id in origin_ids:
            owner = owners.get(origin_id)
            if owner is None or binding.bound_page(origin_id) is None:
                logger.warning("Page %s image origin %s was not verified; indexing text only", page_id, origin_id)
                return text_page
            origins.append(ImageOrigin(
                page_id=owner.page_id, book_id=owner.book_id, chapter_id=owner.chapter_id, updated_at=owner.updated_at,
            ))
        visuals = [
            visual.model_copy(update={"label": clean(visual.label), "description": clean(visual.description)})
            for visual in self.cleaner.visual_passages(html_content, descriptions)
        ]
        page = self._policy_document(
            page_id, page_data,
            clean(self.cleaner.clean_to_markdown(html_content, image_descriptions=descriptions)),
            text_markdown=text_markdown if visuals else None,
            visuals=visuals,
            image_origins=origins,
            linked_pages=linked,
            **dependencies,
        )
        if not self.policy.allows(page):
            logger.warning("Page %s image descriptions failed the egress policy; indexing text only", page_id)
            return text_page
        return page

    @staticmethod
    def _include_ids(page_id: int, page_data: Dict[str, Any]) -> List[int]:
        """Page ids named by {{@id}} / {{@id#section}} include tags in the unrendered source (raw_html, markdown)."""
        raw = page_data.get("raw_html")
        if not isinstance(raw, str):
            # Without the source, includes in the rendered html cannot be told apart from the page's own text.
            raise SyncError(f"BookStack page {page_id} returned no raw_html; includes cannot be checked")
        markdown = page_data.get("markdown")
        source = raw + "\n" + (markdown if isinstance(markdown, str) else "")
        for _ in range(5):
            decoded = html_module.unescape(source)
            if decoded == source:
                break
            source = decoded
        return sorted({int(match) for match in _INCLUDE_TAG.findall(source)} - {int(page_id)})

    def _resolve_includes(self, page_id: int, include_ids: List[int]) -> Optional[List[ImageOrigin]]:
        """Every page rendered into this one, nested includes too, each live and policy-allowed; None otherwise."""
        seen = {int(page_id)}
        resolved: List[ImageOrigin] = []
        frontier = list(include_ids)
        for _depth in range(_MAX_INCLUDE_DEPTH):
            if not frontier:
                return resolved
            following = []
            for included_id in frontier:
                if included_id in seen:
                    continue
                seen.add(included_id)
                try:
                    source = self.load_page(included_id, 10.0, with_images=False)
                except SyncError:
                    return None
                if source is None or source.page_id != included_id or not self.policy.allows(source):
                    return None
                resolved.append(ImageOrigin(
                    page_id=source.page_id, book_id=source.book_id, chapter_id=source.chapter_id,
                    updated_at=source.updated_at,
                ))
                following.extend(source.include_ids)
            frontier = following
        return None if [item for item in frontier if item not in seen] else resolved

    def _page_base_url(self, page_id: int, page_data: Dict[str, Any]) -> str:
        """The page's own URL in BookStack: relative links on it resolve against this."""
        slug, book_slug = str(page_data.get("slug") or ""), str(page_data.get("book_slug") or "")
        if slug and book_slug:
            return f"{self.external_url}/books/{book_slug}/page/{slug}"
        return f"{self.external_url}/link/{int(page_id)}"

    def _note_restricted(self, page_id: int, page_data: Dict[str, Any]) -> None:
        """A page found in a denied place joins the guard's denylist at once (before the next full refresh)."""
        guard = active_guard()
        if guard is None:
            return
        newly = not guard.denylist.has_page(int(page_id))
        guard.denylist.add(
            names=[str(page_data.get("name") or "")], slugs=[str(page_data.get("slug") or "")], page_ids=[int(page_id)],
        )
        if newly:
            # Its name may still be on the allowed list (it was allowed until now): a full refresh re-sorts it.
            guard.denylist.needs_refresh = True

    def _ingest_rechecker(self, text_page: PageDocument):
        """Live re-check before each vision call: the page (and image owners) must load, be allowed and unchanged."""

        def recheck(page_id: int) -> Optional[PageDocument]:
            binding = current_binding()
            expected = text_page if page_id == text_page.page_id else (
                (binding.cache.get("owners") or {}).get(page_id) if binding is not None else None
            )
            if expected is None:
                return None
            try:
                live = self.load_page(page_id, 10.0, with_images=False)
            except SyncError:
                return None
            if live is None or not self.policy.allows(live) or (live.book_id, live.chapter_id, live.updated_at) != (
                expected.book_id, expected.chapter_id, expected.updated_at,
            ):
                return None
            return live

        return recheck

    def _image_origin(self, src: str, page_id: int) -> Optional[List[int]]:
        """Pages whose policy must allow an image before its bytes go to a vision provider.

        Inline data: images belong to their page. BookStack uploads are resolved to the image record's
        uploaded_to page, which must itself be policy-allowed. Anything unresolvable is blocked.
        """
        processor = self.image_processor
        if processor is None:
            return None
        if src.startswith("data:"):
            return [int(page_id)] if processor.decode_data_image(src) else None
        if processor.is_bookstack_url(src):
            path = src if src.startswith("/") else urlparse(src).path
            path = _IMAGE_VARIANT.sub("/", path.split("?", 1)[0].split("#", 1)[0])
            if not path.startswith("/uploads/images/") or ".." in path:
                return None
            uploaded_to = self._image_uploaded_to(path)
            if not uploaded_to:
                return None
            if uploaded_to == int(page_id):
                return [int(page_id)]
            try:
                owner = self.load_page(uploaded_to, 10.0, with_images=False)
            except SyncError:
                return None
            binding = current_binding()
            if owner is None or owner.page_id != uploaded_to or binding is None:
                return None
            binding.grant([owner])
            binding.cache.setdefault("owners", {})[uploaded_to] = owner
            return [int(page_id), uploaded_to]
        allow_external = os.getenv("IMAGE_ALLOW_EXTERNAL", "0").strip().lower() in {"1", "true", "yes", "on"}
        if allow_external and processor.is_trusted_image_url(src):
            return [int(page_id)]
        return None

    # Internal links ----------------------------------------------------------------------------------------------

    def _linked_refs(self, rewriter: Optional["LinkRewriter"], page_id: int) -> Optional[List[ImageOrigin]]:
        if rewriter is None:
            return []
        refs = []
        for target_id in rewriter.kept_pages:
            if target_id == int(page_id):
                continue
            target = rewriter.targets.get(target_id)
            if target is None:
                return None
            refs.append(ImageOrigin(
                page_id=target.page_id, book_id=target.book_id, chapter_id=target.chapter_id,
                updated_at=target.updated_at,
            ))
        return refs

    def _link_decider(self, page_id: int):
        """Resolve a link to a page (by id, by slug, or an attachment's page): the allowed page id, or None."""
        pages: Dict[int, Optional[PageDocument]] = {}

        def page_allowed(target_id: Optional[int]) -> Optional[int]:
            if not target_id:
                return None
            if target_id == int(page_id):
                return target_id
            if target_id not in pages:
                try:
                    pages[target_id] = self.load_page(target_id, 10.0, with_images=False)
                except SyncError:
                    pages[target_id] = None
            page = pages[target_id]
            if page is None or page.page_id != target_id or not self.policy.allows(page):
                return None
            decide.targets[target_id] = page
            return target_id

        def decide(target: LinkTarget) -> Optional[int]:
            try:
                if target.kind == "page_id":
                    return page_allowed(target.key[0])
                if target.kind == "attachment":
                    return page_allowed(self._attachment_owner(target.key[0]))
                if target.kind == "page_slug":
                    return page_allowed(self._slug_id("pages", target.key[1], target.key[0]))
            except EgressDenied:
                raise
            except Exception as exc:
                logger.warning("Could not resolve an internal link on page %s: %s", page_id, type(exc).__name__)
            return None

        decide.targets = {}
        return decide

    def _entity(self, kind: str, entity_id: Optional[int]) -> Optional[dict]:
        if not entity_id:
            return None
        with httpx.Client(timeout=10.0) as client:
            res = client.get(f"{self.bookstack_url}/api/{kind}/{int(entity_id)}", headers=self._get_headers())
        if res.status_code != 200:
            return None
        data = res.json()
        return data if isinstance(data, dict) and data.get("id") == int(entity_id) else None

    def _attachment_owner(self, attachment_id: int) -> Optional[int]:
        attachment = self._entity("attachments", attachment_id)
        owner = attachment.get("uploaded_to") if attachment else None
        return owner if type(owner) is int and owner > 0 else None

    def _slug_id(self, kind: str, slug: str, book_slug: Optional[str] = None) -> Optional[int]:
        """The single entity with this slug (and book slug); anything else is unresolvable."""
        with httpx.Client(timeout=10.0) as client:
            res = client.get(
                f"{self.bookstack_url}/api/{kind}", params={"filter[slug]": slug, "count": 100},
                headers=self._get_headers(),
            )
        if res.status_code != 200:
            return None
        rows = [
            row for row in (res.json().get("data") or [])
            if isinstance(row, dict) and row.get("slug") == slug and (book_slug is None or row.get("book_slug") == book_slug)
        ]
        if len(rows) != 1 or type(rows[0].get("id")) is not int:
            return None
        return int(rows[0]["id"])

    def _image_uploaded_to(self, path: str) -> Optional[int]:
        """Resolve a BookStack upload path to the page the image was uploaded to."""
        try:
            self._require_credentials()
            with httpx.Client(timeout=10.0) as client:
                res = client.get(
                    f"{self.bookstack_url}/api/image-gallery",
                    params={"filter[path]": path, "count": 2},
                    headers=self._get_headers(),
                )
                if res.status_code != 200:
                    return None
                rows = res.json().get("data")
        except Exception as exc:
            logger.warning("Could not resolve image origin %s: %s", path, exc)
            return None
        if not isinstance(rows, list):
            return None
        matches = [
            row for row in rows
            if isinstance(row, dict) and (row.get("path") == path or urlparse(str(row.get("url") or "")).path == path)
        ]
        if len(matches) != 1:
            return None
        uploaded_to = matches[0].get("uploaded_to")
        if isinstance(uploaded_to, bool) or not isinstance(uploaded_to, int) or not 1 <= uploaded_to <= 2**63 - 1:
            return None
        return uploaded_to

    def list_container_page_ids(self, *, book_id: Optional[int] = None, chapter_id: Optional[int] = None) -> List[int]:
        """Page ids currently in a BookStack book or chapter. A missing container returns []."""
        self._require_credentials()
        kind, item_id = ("chapters", chapter_id) if chapter_id else ("books", book_id)
        try:
            with httpx.Client(timeout=30.0) as client:
                res = client.get(f"{self.bookstack_url}/api/{kind}/{int(item_id)}", headers=self._get_headers())
                if res.status_code == 404:
                    return []
                if res.status_code >= 400:
                    raise SyncError(f"BookStack {kind} {item_id} failed with HTTP {res.status_code}")
                data = res.json()
        except SyncError:
            raise
        except Exception as exc:
            raise SyncError(f"Could not list BookStack {kind} {item_id}: {exc}") from exc
        ids = []
        if chapter_id:
            entries = data.get("pages") or []
        else:
            entries = []
            for item in data.get("contents") or []:
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "chapter":
                    entries.extend(item.get("pages") or [])
                else:
                    entries.append(item)
        for entry in entries:
            if isinstance(entry, dict) and type(entry.get("id")) is int and entry["id"] > 0:
                ids.append(int(entry["id"]))
        return list(dict.fromkeys(ids))

    def _list_entities(self, kind: str, client: httpx.Client) -> List[dict]:
        """Every row of a BookStack list endpoint (pages, books, chapters, shelves). Failures raise SyncError."""
        rows: List[dict] = []
        total = None
        while total is None or len(rows) < total:
            res = client.get(
                f"{self.bookstack_url}/api/{kind}", params={"count": 500, "offset": len(rows)}, headers=self._get_headers(),
            )
            if res.status_code >= 400:
                raise SyncError(f"BookStack {kind} list failed with HTTP {res.status_code}")
            data = res.json()
            batch, total = data.get("data"), data.get("total")
            if not isinstance(batch, list) or type(total) is not int or (not batch and len(rows) < total):
                raise SyncError(f"BookStack {kind} list returned invalid pagination")
            if not all(isinstance(item, dict) for item in batch) or len(rows) + len(batch) > total:
                raise SyncError(f"BookStack {kind} list returned malformed rows")
            rows.extend(batch)
        return rows

    def live_catalog(self, timeout: float = 10.0) -> dict:
        """Current BookStack catalog metadata for policy-mode catalog answers: one listing per entity type."""
        self._require_credentials()
        try:
            with httpx.Client(timeout=timeout) as client:
                pages = self._list_entities("pages", client)
                books = self._list_entities("books", client)
                chapters = self._list_entities("chapters", client)
                shelves = self._list_entities("shelves", client)
        except SyncError:
            raise
        except Exception as exc:
            raise SyncError(f"Could not list the BookStack catalog: {exc}") from exc
        return {
            "pages": {
                int(row["id"]): {
                    "book_id": int(row.get("book_id") or 0), "chapter_id": int(row.get("chapter_id") or 0),
                    "updated_at": str(row.get("updated_at") or ""), "name": str(row.get("name") or ""),
                }
                for row in pages if type(row.get("id")) is int
            },
            "books": {int(row["id"]): str(row.get("name") or "") for row in books if type(row.get("id")) is int},
            "chapters": {
                int(row["id"]): {"book_id": int(row.get("book_id") or 0), "name": str(row.get("name") or "")}
                for row in chapters if type(row.get("id")) is int
            },
            "shelves": {str(row.get("name") or "") for row in shelves},
        }

    def restricted_identifiers(self, timeout: float = 30.0) -> RestrictedSet:
        """Ids, slugs and names of everything the policy restricts, from one listing per entity type.

        Restricted: denied books; chapters denied or in a denied book; pages denied or in a denied book or chapter;
        attachments uploaded to those pages (names). Names and slugs of everything else are returned as allowed, so
        the denylist can skip identifiers an allowed entity shares.
        """
        self._require_credentials()
        policy = self.policy
        try:
            with httpx.Client(timeout=timeout) as client:
                pages = self._list_entities("pages", client)
                books = self._list_entities("books", client)
                chapters = self._list_entities("chapters", client)
                shelves = self._list_entities("shelves", client)
                attachments = self._list_entities("attachments", client)
        except SyncError:
            raise
        except Exception as exc:
            raise SyncError(f"Could not list the BookStack catalog: {exc}") from exc
        restricted = RestrictedSet(page_ids=set(policy.page_ids))

        def file(row: dict, denied: bool) -> None:
            names, slugs = (restricted.names, restricted.slugs) if denied else (
                restricted.allowed_names, restricted.allowed_slugs,
            )
            if row.get("name"):
                names.add(str(row["name"]))
            if row.get("slug"):
                slugs.add(str(row["slug"]))

        denied_books = set(policy.book_ids)
        for book in books:
            file(book, _int(book.get("id")) in denied_books)
        denied_chapters = set(policy.chapter_ids)
        for chapter in chapters:
            denied = _int(chapter.get("id")) in denied_chapters or _int(chapter.get("book_id")) in denied_books
            if denied:
                denied_chapters.add(_int(chapter.get("id")))
            file(chapter, denied)
        denied_pages = set(policy.page_ids)
        for page in pages:
            denied = (
                _int(page.get("id")) in policy.page_ids or _int(page.get("book_id")) in denied_books
                or _int(page.get("chapter_id")) in denied_chapters
            )
            if denied:
                denied_pages.add(_int(page.get("id")))
            file(page, denied)
        for shelf in shelves:
            file(shelf, False)
        for attachment in attachments:
            if _int(attachment.get("uploaded_to")) in denied_pages and attachment.get("name"):
                restricted.names.add(str(attachment["name"]))
        restricted.page_ids |= {page_id for page_id in denied_pages if page_id > 0}
        # Fail closed: a denied id this token cannot list (missing, or hidden from the token) leaves the denylist
        # without that entity's names. The ingest token must be able to read restricted entities' metadata.
        listed_books = {_int(row.get("id")) for row in books}
        listed_chapters = {_int(row.get("id")) for row in chapters}
        listed_pages = {_int(row.get("id")) for row in pages}
        unresolved = (
            len(set(policy.book_ids) - listed_books) + len(set(policy.chapter_ids) - listed_chapters)
            + len(set(policy.page_ids) - listed_pages)
        )
        if unresolved:
            raise DenylistIncomplete(f"Denylist incomplete: {unresolved} denied ids are not visible to the BookStack token")
        return restricted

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
            legacy=self if self.approvals is None and self.policy is None else None,
            verify_all=self.approvals is not None or self.policy is not None,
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
