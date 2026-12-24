import os
import re
import sqlite3
import hashlib
import base64
import binascii
import json
import logging
import httpx
from bs4 import BeautifulSoup
from typing import Callable, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urljoin, urlparse

from adaptive.egress_policy import EgressDenied, authorize_outbound
from adaptive.provider import complete_llm, redact_secrets

logger = logging.getLogger("ImageProcessor")
# Raise this when the prompt below changes: stored descriptions of another version are made again at the next sync.
DEFAULT_IMAGE_PROMPT_VERSION = "v3"
IMAGE_PROMPT_VERSION = os.getenv("IMAGE_PROMPT_VERSION", DEFAULT_IMAGE_PROMPT_VERSION)
_DATA_IMAGE = re.compile(r"^data:(image/(?:png|jpeg|webp|gif));base64,([A-Za-z0-9+/=\s]+)$", re.IGNORECASE)

# (src, containing page id) -> page ids whose policy must allow the image, or None when its origin is unknown.
OriginResolver = Callable[[str, int], Optional[List[int]]]


class ImageProcessor:
    def __init__(self, db_dir: Optional[str] = None, origin_resolver: Optional[OriginResolver] = None):
        self.origin_resolver = origin_resolver
        self.vision_provider = os.getenv("IMAGE_VISION_PROVIDER", "gemini").strip().lower()
        if self.vision_provider not in {"gemini", "openai"}:
            raise ValueError(f"Unsupported IMAGE_VISION_PROVIDER: {self.vision_provider}")
        self.gemini_key = os.getenv("GEMINI_API_KEY", "")
        self.openai_key = os.getenv("OPENAI_API_KEY", "")
        if self.vision_provider == "openai":
            self.vision_model = os.getenv("OPENAI_VISION_MODEL") or "gpt-6-luna"
            default_effort = "high" if self.vision_model == "gpt-6-luna" else ""
            self.vision_reasoning_effort = (
                os.getenv("OPENAI_VISION_REASONING_EFFORT") or default_effort
            ).strip().lower()
            self.cache_model = f"openai:{self.vision_model}"
            if self.vision_reasoning_effort:
                self.cache_model += f":{self.vision_reasoning_effort}"
        else:
            self.vision_model = os.getenv("GEMINI_VISION_MODEL") or os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
            self.cache_model = self.vision_model
        fallback_str = os.getenv("GEMINI_FALLBACK_MODELS", "gemini-flash-latest,gemini-3.6-flash")
        self.vision_fallbacks = [m.strip() for m in fallback_str.split(",") if m.strip()]
        self.bookstack_internal_url = os.getenv("BOOKSTACK_URL", "http://bookstack:80").rstrip("/")
        self.bookstack_external_url = os.getenv("BOOKSTACK_EXTERNAL_URL", "http://localhost:6875").rstrip("/")
        
        persist_dir = db_dir or os.getenv("CHROMA_PERSIST_DIR", "/app/chroma_db")
        os.makedirs(persist_dir, exist_ok=True)
        self.db_path = os.path.join(persist_dir, "image_descriptions.db")
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path, check_same_thread=False)

    def _init_db(self):
        try:
            with self._get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS page_image_cache (
                        page_id INTEGER NOT NULL,
                        image_url TEXT NOT NULL,
                        alt_text TEXT NOT NULL,
                        image_hash TEXT NOT NULL,
                        visual_description TEXT NOT NULL,
                        vision_model TEXT NOT NULL,
                        prompt_version TEXT NOT NULL,
                        etag TEXT,
                        last_modified TEXT,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        PRIMARY KEY (page_id, image_url, alt_text)
                    )
                """)
                columns = {row[1] for row in cursor.execute("PRAGMA table_info(page_image_cache)").fetchall()}
                if "origin_page_ids" not in columns:
                    cursor.execute("ALTER TABLE page_image_cache ADD COLUMN origin_page_ids TEXT NOT NULL DEFAULT '[]'")
                conn.commit()
            logger.info(f"Image descriptions SQLite database initialized at {self.db_path}")
        except Exception as e:
            logger.error(f"Failed to initialize image descriptions SQLite DB: {e}")

    def get_internal_url(self, url: str) -> str:
        """Translates external or relative URLs to internal Docker network URL."""
        if not url:
            return ""
        if url == self.bookstack_external_url or url.startswith(self.bookstack_external_url + "/"):
            return url.replace(self.bookstack_external_url, self.bookstack_internal_url, 1)
        if url.startswith("/"):
            return f"{self.bookstack_internal_url}{url}"
        return url

    def get_external_url(self, url: str) -> str:
        """Translates internal or relative URLs to external public URL."""
        if not url:
            return ""
        if url == self.bookstack_internal_url or url.startswith(self.bookstack_internal_url + "/"):
            return url.replace(self.bookstack_internal_url, self.bookstack_external_url, 1)
        if url.startswith("/"):
            return f"{self.bookstack_external_url}{url}"
        return url

    def _detect_mime_type(self, image_bytes: bytes, url: str) -> str:
        url_lower = url.lower()
        if url_lower.endswith(".png"):
            return "image/png"
        elif url_lower.endswith(".jpg") or url_lower.endswith(".jpeg"):
            return "image/jpeg"
        elif url_lower.endswith(".webp"):
            return "image/webp"
        elif url_lower.endswith(".gif"):
            return "image/gif"
        
        # Simple magic bytes fallback
        if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
            return "image/png"
        elif image_bytes.startswith(b"\xff\xd8\xff"):
            return "image/jpeg"
        elif image_bytes.startswith(b"RIFF") and b"WEBP" in image_bytes[:16]:
            return "image/webp"
        elif image_bytes.startswith(b"GIF8"):
            return "image/gif"
        return "image/png"

    @staticmethod
    def _analysis_prompt(alt_text: str) -> str:
        return (
            "You are an expert AI documentation visual analyzer for a knowledge base RAG system.\n"
            "Analyze this technical screenshot/image thoroughly and concisely:\n"
            "1. SCREEN / UI CONTEXT: Identify what interface, window, dialog, page, or diagram is shown.\n"
            "2. INTERACTIVE ELEMENTS & STATE: List visible buttons, tabs, input fields, checkboxes (and whether they are checked/selected), dropdowns, and any highlighted/circled elements.\n"
            "3. EXACT OCR TEXT: Transcribe all readable text, labels, headers, error messages, and table content visible in the image.\n"
            "4. ACTION/PROCEDURE: Explain what action, setting, or workflow step this image illustrates.\n"
            "TABLES WITH GROUP HEADINGS: when headings span several columns (merged cells above the column headers), a "
            "separate list of headings and a separate list of columns loses which belongs to which. In part 3 write one "
            "line for each column with its full path instead, for example \"Approval > Finance team > Due date\". "
            "Leave out a group heading that is not clearly above the column.\n"
            "SPREADSHEETS: when the letters of the sheet's columns are visible, start the line of each column with its "
            "letter, for example \"Column H: Approval > Finance team > Due date\". Letters can be missing where columns "
            "are hidden, so read each letter directly above its own column.\n"
            "DIAGRAMS WITH GROUPS: when a wheel, chart, map or other diagram places items in sections, colors, rings, "
            "branches or boxes, listing the sections and the items separately loses which belongs to which. After part 4 "
            "always add \"5. GROUPS\" with one line for each section that names all its items, for example \"Payments "
            "(green, top left): invoices, refunds, reminders\". Work it out from the picture: for each item, see which "
            "section it lies beside or inside. Leave out only an item whose section cannot be seen.\n\n"
            f"Image Hint/Alt Text: '{alt_text}'\n"
            "Output your analysis in structured, clean Markdown with bullet points."
        )

    def analyze_image_with_openai(
        self, image_bytes: bytes, mime_type: str, alt_text: str = "", page_ids: Optional[Sequence[int]] = None,
    ) -> str:
        prompt = self._analysis_prompt(alt_text)
        data_url = f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode('ascii')}"
        content = {
            "role": "user",
            "content": [
                {"type": "input_text", "text": prompt},
                {"type": "input_image", "image_url": data_url, "detail": "high"},
            ],
        }
        high_budget = self.vision_reasoning_effort in {"medium", "high", "xhigh"}
        return complete_llm(
            provider="openai",
            model=self.vision_model,
            fallbacks=[],
            api_key="",
            openai_key=self.openai_key,
            system_instruction="Describe the supplied image for documentation search.",
            user_prompt=prompt,
            contents=[{"parts": [{"responsesItem": content}]}],
            purpose="image_indexing",
            timeout_s=90.0 if high_budget else 60.0,
            max_retries=0,
            # Reasoning counts against this limit; a wide table needs more than 4000, and a cut-off description is lost.
            max_output_tokens=8000 if high_budget else 1000,
            reasoning_effort=self.vision_reasoning_effort,
            egress_page_ids=page_ids,
            egress_kind="vision",
        ).text

    def analyze_image_with_gemini(
        self, image_bytes: bytes, mime_type: str, alt_text: str = "", page_ids: Optional[Sequence[int]] = None,
    ) -> str:
        """Generate an image description using Gemini's inline image input."""
        if not self.gemini_key:
            logger.warning("No GEMINI_API_KEY found, skipping vision analysis.")
            return ""

        models_to_try = [self.vision_model] + [m for m in self.vision_fallbacks if m != self.vision_model]
        base64_data = base64.b64encode(image_bytes).decode("utf-8")
        prompt_text = self._analysis_prompt(alt_text)
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt_text},
                        {
                            "inline_data": {
                                "mime_type": mime_type,
                                "data": base64_data
                            }
                        }
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 1000
            }
        }

        last_err = None
        for attempt, model_name in enumerate(models_to_try):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            # A fallback model is a new attempt: the page and image owner are re-verified live first.
            authorize_outbound("vision", "image_indexing", payload, page_ids, attempt=attempt)
            try:
                with httpx.Client(timeout=60.0) as client:
                    res = client.post(url, headers={"x-goog-api-key": self.gemini_key}, json=payload)
                    res.raise_for_status()
                    data = res.json()
                    candidates = data.get("candidates", [])
                    if candidates and "content" in candidates[0]:
                        parts = candidates[0]["content"].get("parts", [])
                        if parts and "text" in parts[0]:
                            return parts[0]["text"].strip()
            except Exception as exc:
                logger.warning(
                    "Vision analysis with model %s failed: %s",
                    model_name,
                    redact_secrets(str(exc), [self.gemini_key]),
                )
                last_err = exc

        logger.error("All Gemini Vision models failed: %s", redact_secrets(str(last_err), [self.gemini_key]))
        return ""

    @staticmethod
    def _http_origin(url: str) -> Optional[Tuple[str, str, int]]:
        try:
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
                return None
            default_port = 443 if parsed.scheme == "https" else 80
            port = parsed.port
            return parsed.scheme, parsed.hostname.lower(), default_port if port is None else port
        except ValueError:
            return None

    def trusted_image_hosts(self) -> set:
        raw = os.getenv("IMAGE_TRUSTED_HOSTS", "")
        return {host.strip().lower() for host in raw.split(",") if host.strip()}

    def is_trusted_image_url(self, url: str) -> bool:
        host = urlparse(url).hostname if url else None
        return bool(host and host.lower() in self.trusted_image_hosts())

    def is_bookstack_url(self, url: str) -> bool:
        if not url or "\\" in url or url.startswith("//"):
            return False
        if url.startswith("/"):
            return True
        origin = self._http_origin(url)
        return origin is not None and origin in {
            self._http_origin(self.bookstack_internal_url), self._http_origin(self.bookstack_external_url),
        }

    def fetch_image_bytes(
        self,
        url: str,
        auth_headers: Optional[Dict[str, str]] = None,
        transport: Optional[httpx.BaseTransport] = None,
        *,
        max_hops: int = 3,
    ) -> Optional[Tuple[bytes, str, str]]:
        """Download an image without sending BookStack credentials off-host.

        BookStack credentials go only to a chain that started at BookStack and never left it. With
        ``max_hops=1`` (policy mode) a redirect is not followed: the verified origin is the only URL fetched.
        """
        max_bytes = int(os.getenv("IMAGE_MAX_BYTES", "5000000"))
        timeout = float(os.getenv("IMAGE_TIMEOUT_SECONDS", "15"))
        allow_external = os.getenv("IMAGE_ALLOW_EXTERNAL", "0").strip().lower() in {"1", "true", "yes", "on"}
        current = url
        credentialed = self.is_bookstack_url(url)
        with httpx.Client(timeout=timeout, transport=transport, follow_redirects=False) as client:
            for _hop in range(max_hops):
                bookstack = self.is_bookstack_url(current)
                credentialed = credentialed and bookstack
                trusted = self.is_trusted_image_url(current)
                if not bookstack and not trusted and not allow_external:
                    logger.info("Skipping non-BookStack image host: %s", urlparse(current).hostname)
                    return None
                request_url = self.get_internal_url(current) if bookstack else current
                headers = {}
                if credentialed and auth_headers:
                    headers["Authorization"] = auth_headers.get("Authorization", "")
                response = client.get(request_url, headers=headers)
                if response.status_code in {301, 302, 303, 307, 308}:
                    if max_hops <= 1:
                        logger.info("Not following an image redirect from a verified origin: %s", urlparse(current).hostname)
                        return None
                    location = response.headers.get("location")
                    if not location:
                        return None
                    current = urljoin(request_url, location)
                    continue
                if response.status_code != 200:
                    logger.warning("Failed to download image %s: HTTP %s", request_url, response.status_code)
                    return None
                declared = response.headers.get("content-length")
                if declared and declared.isdigit() and int(declared) > max_bytes:
                    logger.warning("Image %s exceeds size limit", request_url)
                    return None
                payload = response.content
                if len(payload) > max_bytes:
                    logger.warning("Image %s exceeds size limit", request_url)
                    return None
                return payload, response.headers.get("etag", ""), response.headers.get("last-modified", "")
        return None

    def _save_image_cache(
        self, src: str, page_id: int, img_hash: str, alt: str, desc: str, etag: str, last_modified: str,
        origin_page_ids: Optional[Sequence[int]] = None,
    ) -> None:
        origins = json.dumps(sorted({int(item) for item in (origin_page_ids or [page_id])}))
        with self._get_connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO page_image_cache (
                    image_url, page_id, image_hash, alt_text, visual_description,
                    vision_model, prompt_version, etag, last_modified, origin_page_ids, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                (src, page_id, img_hash, alt, desc, self.cache_model, os.getenv("IMAGE_PROMPT_VERSION", IMAGE_PROMPT_VERSION), etag, last_modified, origins),
            )
            conn.commit()

    def dependent_pages(self, origin_page_id: int) -> List[int]:
        """Pages whose cached image descriptions came from an image uploaded to ``origin_page_id``."""
        with self._get_connection() as conn:
            rows = conn.execute("SELECT page_id, origin_page_ids FROM page_image_cache").fetchall()
        pages = set()
        for page_id, raw in rows:
            try:
                origins = {int(item) for item in json.loads(raw or "[]")}
            except (TypeError, ValueError):
                origins = set()
            if int(origin_page_id) in origins:
                pages.add(int(page_id))
        return sorted(pages)

    def purge_page(self, page_id: int) -> int:
        """Drop descriptions stored for a page and for images that page uploaded."""
        dependents = self.dependent_pages(page_id)
        with self._get_connection() as conn:
            removed = conn.execute("DELETE FROM page_image_cache WHERE page_id = ?", (int(page_id),)).rowcount
            rows = conn.execute("SELECT rowid, origin_page_ids FROM page_image_cache").fetchall()
            for rowid, raw in rows:
                try:
                    origins = {int(item) for item in json.loads(raw or "[]")}
                except (TypeError, ValueError):
                    origins = {int(page_id)}
                if int(page_id) in origins:
                    removed += conn.execute("DELETE FROM page_image_cache WHERE rowid = ?", (rowid,)).rowcount
            conn.commit()
        logger.info("Purged %s image descriptions for page %s (%s dependent pages)", removed, page_id, len(dependents))
        return removed

    @staticmethod
    def decode_data_image(src: str) -> Optional[bytes]:
        match = _DATA_IMAGE.match(src.strip())
        if not match:
            return None
        max_bytes = int(os.getenv("IMAGE_MAX_BYTES", "5000000"))
        encoded = re.sub(r"\s+", "", match.group(2))
        if len(encoded) > (max_bytes * 4) // 3 + 4:
            return None
        try:
            payload = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError):
            return None
        return payload if payload and len(payload) <= max_bytes else None

    def process_page_images(
        self,
        page_id: int,
        html_content: str,
        auth_headers: Optional[Dict[str, str]] = None,
        transport: Optional[httpx.BaseTransport] = None,
        origins_out: Optional[Dict[str, List[int]]] = None,
    ) -> Dict[str, str]:
        """
        Parses page images, revalidates bytes, and analyzes changed images.
        Returns a dictionary mapping original image src -> visual_description.
        """
        if not html_content:
            return {}

        soup = BeautifulSoup(html_content, "html.parser")
        img_tags = soup.find_all("img")
        if not img_tags:
            return {}

        image_descriptions: Dict[str, str] = {}
        analyze_image = (
            self.analyze_image_with_openai if self.vision_provider == "openai" else self.analyze_image_with_gemini
        )
        for img in img_tags:
            src = img.get("src", "").strip()
            alt = img.get("alt", "").strip() or img.get("title", "").strip()
            if not src:
                continue
            origins = None
            try:
                if self.origin_resolver is not None:
                    # Policy mode: the image's origin is verified before its bytes or alt text go anywhere.
                    origins = self.origin_resolver(src, page_id)
                    if not origins:
                        logger.info("Skipping image with unverified origin on page %s", page_id)
                        continue
                    if src.startswith("data:"):
                        decoded = self.decode_data_image(src)
                        fetched = (decoded, "", "") if decoded else None
                    else:
                        fetched = self.fetch_image_bytes(src, auth_headers=auth_headers, transport=transport, max_hops=1)
                else:
                    fetched = self.fetch_image_bytes(src, auth_headers=auth_headers, transport=transport)
                if not fetched:
                    continue
                img_bytes, etag, last_modified = fetched
                img_hash = hashlib.sha256(img_bytes).hexdigest()
                prompt_version = os.getenv("IMAGE_PROMPT_VERSION", IMAGE_PROMPT_VERSION)
                with self._get_connection() as conn:
                    cached = conn.execute(
                        """
                        SELECT visual_description FROM page_image_cache
                        WHERE page_id = ? AND image_url = ? AND alt_text = ?
                          AND image_hash = ? AND vision_model = ? AND prompt_version = ?
                          AND visual_description != ''
                        """,
                        (page_id, src, alt, img_hash, self.cache_model, prompt_version),
                    ).fetchone()
                if cached and cached[0]:
                    self._save_image_cache(src, page_id, img_hash, alt, cached[0], etag, last_modified, origins)
                    image_descriptions[src] = cached[0]
                    if origins_out is not None and origins:
                        origins_out[src] = list(origins)
                    continue
                mime_type = self._detect_mime_type(img_bytes, src)
                if origins is not None:
                    desc = analyze_image(img_bytes, mime_type, alt_text=alt, page_ids=origins)
                else:
                    desc = analyze_image(img_bytes, mime_type, alt_text=alt)
                if desc:
                    self._save_image_cache(src, page_id, img_hash, alt, desc, etag, last_modified, origins)
                    image_descriptions[src] = desc
                    if origins_out is not None and origins:
                        origins_out[src] = list(origins)
            except EgressDenied:
                # A refusal is never swallowed: the caller holds the whole page back.
                raise
            except Exception as exc:
                logger.error("Error processing image %s for page %s: %s", src, page_id, exc)
        return image_descriptions
