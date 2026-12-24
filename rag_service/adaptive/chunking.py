import re
from dataclasses import dataclass
from typing import Iterator, List, Tuple

from adaptive.contracts import PageDocument
from adaptive.tokenizer import estimate_tokens, truncate_to_tokens


_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
# The line under a table's column names. Tables converted from HTML have no | at the start or end of a row.
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$")
_SENTENCE_END = re.compile(r"(?:(?<=[.!?:;])|(?<=[.!?:;][*_)\"”])|(?<=[.!?:;][*_]{2}))\s+")
# A line that only announces what follows: a heading, a bold line, or words that end with a colon.
_LABEL = re.compile(r"^\s*(?:[-*+\u2022]\s+)?(?:#{1,6}\s+\S.*|\*\*[^*]+\*\*:?|[^|]*:[*_]{0,3})\s*$")
# PageDocument defaults for a page without a known book or chapter: not worth embedding.
_PLACEHOLDER_NAMES = frozenset({"general library", "general chapter", ""})


def breadcrumb(page: PageDocument) -> str:
    """'Page title | Book > Chapter' for the embedded text only; displayed and judged text stay unchanged.

    The breadcrumb names the same page the chunk belongs to, so it reaches the embedding provider under that
    page's id and passes the egress guard with it.
    """
    title = " ".join((page.name or "").split())
    trail = [
        " ".join(name.split())
        for name in (page.book_name, page.chapter_name)
        if (name or "").strip().casefold() not in _PLACEHOLDER_NAMES
    ]
    if not trail:
        return title
    return f"{title} | {' > '.join(trail)}" if title else " > ".join(trail)


@dataclass
class ParentSection:
    parent_id: str
    page_id: int
    heading: str
    text: str
    ordinal: int

    @property
    def token_estimate(self) -> int:
        return estimate_tokens(self.text)


@dataclass
class ChildChunk:
    chunk_id: str
    parent_id: str
    page_id: int
    heading: str
    text: str
    embed_text: str
    ordinal: int

    @property
    def token_estimate(self) -> int:
        return estimate_tokens(self.embed_text)


def chunk_document(
    page: PageDocument, child_tokens: int = 160, embed_max_tokens: int = 180, *, visual_index: bool = False,
) -> tuple:
    structured = visual_index and page.text_markdown is not None
    sections = split_sections(page.text_markdown if structured else page.markdown)
    if structured:
        sections.extend((f"Image {image.ordinal}: {image.label}", image.description) for image in page.visuals)
    parents: List[ParentSection] = []
    children: List[ChildChunk] = []
    trail = breadcrumb(page)
    for index, (heading, body) in enumerate(sections):
        parent_id = f"p{page.page_id}s{index}"
        parent_text = f"# {heading}\n\n{body}".strip() if heading else body.strip()
        parents.append(ParentSection(parent_id, page.page_id, heading, parent_text, index))
        pieces = _pieces(body, child_tokens)
        for offset, piece in enumerate(pieces):
            embed = _embed_text(heading, piece, embed_max_tokens, trail)
            children.append(
                ChildChunk(
                    chunk_id=f"p{page.page_id}s{index}c{offset}",
                    parent_id=parent_id,
                    page_id=page.page_id,
                    heading=heading,
                    text=piece,
                    embed_text=embed,
                    ordinal=len(children),
                )
            )
    return parents, children


def split_sections(markdown: str) -> List[tuple]:
    if not markdown.strip():
        return []
    heading = ""
    lines: List[str] = []
    sections = []
    for line in markdown.splitlines():
        match = _HEADING.match(line)
        if match:
            body = "\n".join(lines).strip()
            if body:
                sections.append((heading, body))
            heading = match.group(2).strip() or heading
            lines = []
        else:
            lines.append(line)
    body = "\n".join(lines).strip()
    if body:
        sections.append((heading, body))
    return sections or [("", markdown.strip())]


def _pieces(body: str, child_tokens: int) -> List[str]:
    pieces: List[str] = []
    buffer = ""
    for block in _blocks(body):
        trial = f"{buffer}\n\n{block}" if buffer else block
        if estimate_tokens(trial) <= child_tokens:
            buffer = trial
            continue
        # A small heading or introduction goes with the text below it; alone it answers nothing.
        full, lead = ("", buffer) if estimate_tokens(buffer) <= child_tokens // 4 else _cut_labels(buffer, child_tokens)
        if full:
            pieces.append(full)
        trial = f"{lead}\n\n{block}" if lead else block
        if estimate_tokens(trial) <= child_tokens:
            buffer = trial
            continue
        parts = _split_oversized(block, child_tokens, lead)
        pieces.extend(parts[:-1])
        buffer = parts[-1] if parts else ""
    if buffer:
        pieces.append(buffer)
    return pieces or [body.strip()]


def _cut_labels(text: str, child_tokens: int) -> Tuple[str, str]:
    """The text without the headings at its end, and those headings: they belong to what comes next."""
    lines = text.splitlines()
    end = len(lines)
    while end and (not lines[end - 1].strip() or _LABEL.match(lines[end - 1])):
        end -= 1
    labels = "\n".join(lines[end:]).strip("\n")
    if not end or not labels.strip() or estimate_tokens(labels) > child_tokens // 4:
        return text, ""
    return "\n".join(lines[:end]).rstrip(), labels


def _blocks(body: str) -> List[str]:
    lines = body.splitlines()
    blocks: List[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("```"):
            fence = [line]
            index += 1
            while index < len(lines) and not lines[index].startswith("```"):
                fence.append(lines[index])
                index += 1
            if index < len(lines):
                fence.append(lines[index])
                index += 1
            blocks.append("\n".join(fence))
            continue
        if "|" in line and index + 1 < len(lines) and re.match(r"^\s*\|?\s*-+", lines[index + 1]):
            table = [line]
            index += 1
            while index < len(lines) and "|" in lines[index]:
                table.append(lines[index])
                index += 1
            blocks.append("\n".join(table))
            continue
        if re.match(r"^\s*([-*+]|\d+\.)\s+", line):
            items = [line]
            index += 1
            while index < len(lines) and (re.match(r"^\s*([-*+]|\d+\.)\s+", lines[index]) or lines[index].startswith("  ")):
                items.append(lines[index])
                index += 1
            blocks.append("\n".join(items))
            continue
        paragraph = [line]
        index += 1
        while index < len(lines) and lines[index].strip() and not lines[index].startswith("```"):
            if re.match(r"^\s*([-*+]|\d+\.)\s+", lines[index]):
                break
            paragraph.append(lines[index])
            index += 1
        text = "\n".join(paragraph).strip()
        if text:
            blocks.append(text)
        while index < len(lines) and not lines[index].strip():
            index += 1
    return [block for block in blocks if block.strip()]


def _split_oversized(block: str, child_tokens: int, lead: str = "") -> List[str]:
    rows = [row for row in block.splitlines() if row.strip()]
    rule = next((index for index, row in enumerate(rows[:3]) if _TABLE_RULE.match(row)), 0)
    header = "\n".join(rows[:rule + 1])
    if rule and estimate_tokens(header) <= child_tokens // 2:
        return _split_table(header, rows[rule + 1:], child_tokens, lead)
    return _split_lines(block, child_tokens, lead)


def _split_table(header: str, rows: List[str], child_tokens: int, lead: str = "") -> List[str]:
    """Whole rows, each piece under the column names. A row too long for one piece is cut like other text."""
    pieces: List[str] = []
    prefix = f"{lead}\n\n{header}" if lead else header
    current: List[str] = []
    for row in rows:
        if estimate_tokens("\n".join([prefix, *current, row])) <= child_tokens:
            current.append(row)
            continue
        if current:
            pieces.append("\n".join([prefix, *current]))
            prefix, current = header, []
        room = child_tokens - estimate_tokens(prefix) - 1
        if estimate_tokens(row) <= room:
            current = [row]
            continue
        for part in _split_lines(row, room):
            pieces.append(f"{prefix}\n{part}")
            prefix = header
    if current or not pieces:
        pieces.append("\n".join([prefix, *current]))
    return pieces


def _units(block: str, child_tokens: int) -> Iterator[Tuple[str, str]]:
    """The block as (separator before it, text): lines, and only where a line is too long its sentences or words."""
    longest_word = child_tokens * 3  # as many characters as estimate_tokens allows
    for line in block.splitlines():
        separator = "\n"
        for sentence in [line] if estimate_tokens(line) <= child_tokens else _SENTENCE_END.split(line):
            for part in [sentence] if estimate_tokens(sentence) <= child_tokens else sentence.split():
                for start in range(0, max(1, len(part)), longest_word):
                    yield separator, part[start:start + longest_word]
                    separator = ""
                separator = " "


def _split_lines(block: str, child_tokens: int, lead: str = "") -> List[str]:
    """Cut between lines, then sentences, then words, so that a list item or an instruction stays readable."""
    pieces: List[str] = []
    current, gap = lead, ""
    for index, (separator, text) in enumerate(_units(block, child_tokens)):
        limit = child_tokens
        if index == 0 and lead:
            # Better a slightly longer piece than a heading alone.
            separator, limit = "\n\n", child_tokens * 5 // 4
        trial = f"{current}{separator}{text}" if current else text
        if current and estimate_tokens(trial) > limit:
            full, labels = _cut_labels(current, child_tokens) if separator == "\n" else (current, "")
            if labels and estimate_tokens(f"{labels}\n{text}") <= child_tokens:
                pieces.append(full)
                current, gap = f"{labels}\n{text}", separator
            else:
                pieces.append(current)
                current, gap = text, separator
        else:
            current = trial
    if pieces and estimate_tokens(current) <= child_tokens // 8:
        # An ending this short is hard to find or understand alone; the piece before it may be a little longer.
        joined = f"{pieces[-1]}{gap}{current}"
        if estimate_tokens(joined) <= child_tokens * 5 // 4:
            pieces[-1], current = joined, ""
    if current.strip():
        pieces.append(current)
    return pieces


def _embed_text(heading: str, piece: str, embed_max_tokens: int, trail: str = "") -> str:
    # A short breadcrumb lets a question match a page by its title, book or chapter when the chunk body does not
    # repeat those words (e.g. a contact list under the title "WHO TO CONTACT").
    trail_budget = min(32, max(0, embed_max_tokens // 4))
    short_trail = truncate_to_tokens(trail, trail_budget) if trail and trail_budget else ""
    if heading and trail and heading.strip().casefold() == (trail.split(" | ")[0]).strip().casefold():
        heading = ""
    heading_budget = min(24, max(0, embed_max_tokens // 5))
    short_heading = truncate_to_tokens(heading, heading_budget) if heading else ""
    prefix = "\n".join(part for part in (short_trail, short_heading) if part)
    if prefix and estimate_tokens(prefix) < embed_max_tokens / 2:
        body_budget = max(1, embed_max_tokens - estimate_tokens(prefix) - 1)
        body = truncate_to_tokens(piece, body_budget)
        return f"{prefix}\n{body}".strip()
    return truncate_to_tokens(piece, embed_max_tokens)
