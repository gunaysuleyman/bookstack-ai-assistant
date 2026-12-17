import hashlib
import html
import json
import os
import re
import unicodedata
from dataclasses import replace
from pathlib import Path

from adaptive.config import Settings
from adaptive.contracts import PageDocument


_RESTRICTED = re.compile(r"(?<!\d)2029(?!\d)|(?<![a-z])fr[\s_-]*zz(?![a-z])", re.IGNORECASE)


def has_restricted_marker(text: str) -> bool:
    return bool(_RESTRICTED.search(unicodedata.normalize("NFKC", html.unescape(text))))


def approval_digest(page: PageDocument) -> str:
    serialized = json.dumps(
        page.model_dump(exclude={"generation"}), sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


class RevisionApprovals:
    def __init__(self, path: str):
        approvals = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(approvals, dict) or any(
            not re.fullmatch(r"[1-9][0-9]{0,18}", page_id)
            or int(page_id) > 2**63 - 1
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            for page_id, digest in approvals.items()
        ):
            raise ValueError("Invalid page revision approval file")
        self.digests = {int(page_id): digest for page_id, digest in approvals.items()}

    def allows(self, page: PageDocument) -> bool:
        return (
            not page.visuals and page.text_markdown is None
            and bool(page.updated_at)
            and self.digests.get(page.page_id) == approval_digest(page)
            and not has_restricted_marker(page.model_dump_json())
        )


def configure_approvals(settings: Settings) -> tuple[Settings, RevisionApprovals | None]:
    path = os.getenv("RAG_APPROVED_REVISIONS_FILE", "").strip()
    if not path:
        return settings, None
    if settings.mode != "on":
        raise RuntimeError("Revision approvals require adaptive search")
    return replace(
        settings,
        state_dir=os.path.join(settings.state_dir, "approved-revisions"),
        chroma_dir=os.path.join(settings.chroma_dir, "approved-revisions"),
        embedding_model_id="hash-bow", tools_enabled=False, reranker_enabled=False, visual_index=False,
    ), RevisionApprovals(path)
