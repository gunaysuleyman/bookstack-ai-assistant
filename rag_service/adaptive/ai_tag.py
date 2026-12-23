"""The BookStack tag ``AI`` decides whether a page may enter the assistant (policy file: ``require_ai_tag``).

The nearest tag wins: the page's own, then its chapter's, then its book's. Only the value ``true`` lets a page in.
No tag, any other value, contradicting tags or missing tag data keep it out.
"""
from typing import Any, List, Optional


def _is_ai_tag(tag: Any) -> bool:
    return isinstance(tag, dict) and str(tag.get("name") or "").strip().casefold() == "ai"


def ai_tag(tags: Any) -> Optional[bool]:
    """What the tags of one page, chapter or book say: True, False, or None when there is no AI tag."""
    if not isinstance(tags, list) or not all(isinstance(tag, dict) for tag in tags):
        return False  # unreadable tags must not look like "no tag here, ask the parent"
    values = [str(tag.get("value") or "").strip().casefold() for tag in tags if _is_ai_tag(tag)]
    return all(value == "true" for value in values) if values else None


def ai_allowed(page_tags: Any, chapter_tags: Any, book_tags: Any) -> bool:
    for tags in (page_tags, chapter_tags, book_tags):
        decision = ai_tag(tags)
        if decision is not None:
            return decision
    return False


def without_ai_tag(tags: Any) -> List[dict]:
    """The other tags: the control tag is not page text and must not match a search for "AI"."""
    return [tag for tag in tags if isinstance(tag, dict) and not _is_ai_tag(tag)] if isinstance(tags, list) else []
