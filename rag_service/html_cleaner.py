import re
from html import escape

import html2text
from bs4 import BeautifulSoup
from typing import List, Dict, Any, Optional

from adaptive.contracts import VisualPassage

class HTMLCleaner:
    def __init__(self, ignore_links: bool = False):
        self.ignore_links = ignore_links

    def _converter(self) -> html2text.HTML2Text:
        """A new converter for each page: it keeps parse state, and pages are converted in several threads at once."""
        converter = html2text.HTML2Text()
        converter.ignore_links = self.ignore_links
        converter.ignore_images = True
        converter.ignore_tables = False
        converter.body_width = 0
        return converter

    def clean_to_markdown(self, html_content: str, image_descriptions: Optional[Dict[str, str]] = None) -> str:
        """
        Converts BookStack HTML string to clean Markdown.
        Injects rich visual context and OCR descriptions for images if provided,
        without raw image markdown links.
        """
        if not html_content:
            return ""

        if image_descriptions:
            try:
                soup = BeautifulSoup(html_content, "html.parser")
                for img in soup.find_all("img"):
                    src = img.get("src", "").strip()
                    alt = img.get("alt", "").strip() or img.get("title", "").strip() or "Ekran Görüntüsü"
                    desc = image_descriptions.get(src)
                    if desc:
                        # Construct a rich visual block without raw image link
                        clean_lines = [escape(line.strip()) for line in desc.splitlines() if line.strip()]
                        formatted_desc = "<br/>".join(clean_lines)
                        replacement_html = f"""
                        <p>
                            <strong>[Görsel / Ekran Görüntüsü: {escape(alt)}]</strong><br/>
                            <blockquote>
                                <strong>📷 Visual Context &amp; OCR:</strong><br/>
                                {formatted_desc}
                            </blockquote>
                        </p>
                        """
                        new_tag = BeautifulSoup(replacement_html, "html.parser")
                        img.replace_with(new_tag)
                html_content = str(soup)
            except Exception as e:
                pass

        markdown = self._converter().handle(html_content)
        markdown = re.sub(r'\n{3,}', '\n\n', markdown).strip()
        return markdown

    def visual_passages(self, html_content: str, descriptions: Dict[str, str]) -> List[VisualPassage]:
        if not descriptions:
            return []
        figures = []
        soup = BeautifulSoup(html_content, "html.parser")
        for ordinal, image in enumerate(soup.find_all("img"), start=1):
            description = descriptions.get(image.get("src", "").strip(), "").strip()
            if description:
                label = (image.get("alt") or image.get("title") or "Screenshot").strip()
                figures.append(VisualPassage(ordinal=ordinal, label=label[:250], description=description[:25_000]))
        return figures

    def chunk_markdown(self, text: str, page_meta: Dict[str, Any], target_size: int = 800, max_size: int = 1200) -> List[Dict[str, Any]]:
        """
        Full 4-Tier BookStack Hierarchy aware Markdown chunking.
        Injects [Raf: S] > [Kitap: B] > [Bölüm: C] > [Sayfa: P] [Etiketler: T]
        into every chunk text so ChromaDB vector embeddings carry 100% full hierarchy context.
        """
        if not text:
            return []

        shelf_name = page_meta.get("shelf_name", "General Shelf")
        book_name = page_meta.get("book_name", "General Library")
        chapter_name = page_meta.get("chapter_name", "General Chapter")
        page_title = page_meta.get("name", "Untitled Document")
        page_id = page_meta.get("id")
        tags_str = page_meta.get("tags_str", "")

        # Split text into section blocks by headings (#, ##, ###)
        lines = text.splitlines()
        sections = []
        current_heading = ""
        current_lines = []

        heading_re = re.compile(r'^(#{1,6})\s+(.*)$')

        for line in lines:
            match = heading_re.match(line)
            if match:
                if current_lines:
                    sections.append((current_heading, "\n".join(current_lines).strip()))
                    current_lines = []
                current_heading = match.group(2).strip()
            else:
                current_lines.append(line)

        if current_lines:
            sections.append((current_heading, "\n".join(current_lines).strip()))

        chunks = []
        chunk_idx = 0

        tags_header = f" [Tags: {tags_str}]" if tags_str else ""

        for heading, section_text in sections:
            if not section_text:
                continue

            section_label = f"\n[Section: {heading}]" if heading else ""
            header_context = f"[Shelf: {shelf_name}] > [Book: {book_name}] > [Chapter: {chapter_name}] > [Page: {page_title}]{tags_header}{section_label}"

            # If section is small enough, make it a chunk
            if len(section_text) <= max_size:
                full_chunk_text = f"{header_context}\n\n{section_text}"
                chunks.append({
                    "id": f"page_{page_id}_chunk_{chunk_idx}",
                    "text": full_chunk_text,
                    "metadata": {
                        **page_meta,
                        "heading": heading,
                        "chunk_index": chunk_idx
                    }
                })
                chunk_idx += 1
            else:
                # Split large section by paragraphs
                paragraphs = section_text.split("\n\n")
                buffer = ""
                for para in paragraphs:
                    if len(buffer) + len(para) <= target_size:
                        buffer += ("\n\n" + para if buffer else para)
                    else:
                        if buffer.strip():
                            full_chunk_text = f"{header_context}\n\n{buffer.strip()}"
                            chunks.append({
                                "id": f"page_{page_id}_chunk_{chunk_idx}",
                                "text": full_chunk_text,
                                "metadata": {
                                    **page_meta,
                                    "heading": heading,
                                    "chunk_index": chunk_idx
                                }
                            })
                            chunk_idx += 1
                        buffer = para
                if buffer.strip():
                    full_chunk_text = f"{header_context}\n\n{buffer.strip()}"
                    chunks.append({
                        "id": f"page_{page_id}_chunk_{chunk_idx}",
                        "text": full_chunk_text,
                        "metadata": {
                            **page_meta,
                            "heading": heading,
                            "chunk_index": chunk_idx
                        }
                    })
                    chunk_idx += 1

        return chunks
