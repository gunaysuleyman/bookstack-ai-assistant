"""Which pages the AI tag lets into the assistant, and which tag decides:
python deploy/show_ai_pages.py [book id]   (run inside the rag_service container; it only reads BookStack)

A page the policy file denies (PISA 2029) stays out even when it says IN here.
"""
import os
import sys
import time
from collections import Counter
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from adaptive.ai_tag import ai_tag  # noqa: E402

PAUSE_S = 0.15  # leaves most of BookStack's API limit to the assistant


def main() -> None:
    base = os.environ["BOOKSTACK_URL"].rstrip("/")
    token = f"Token {os.environ['BOOKSTACK_TOKEN_ID']}:{os.environ['BOOKSTACK_TOKEN_SECRET']}"
    only_book = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else None
    decisions = {}
    totals = Counter()
    with httpx.Client(headers={"Authorization": token}, timeout=30.0) as client:

        def get(path, **params):
            response = client.get(f"{base}/api/{path}", params=params)
            response.raise_for_status()
            return response.json()

        def decision(kind, entity_id):
            """(what the tags say, whether they could be read); like the service, unreadable tags keep a page out."""
            if (kind, entity_id) not in decisions:
                try:
                    decisions[kind, entity_id] = ai_tag(get(f"{kind}/{entity_id}").get("tags")), True
                except httpx.HTTPError:
                    decisions[kind, entity_id] = False, False
            return decisions[kind, entity_id]

        pages, total = [], None
        while total is None or len(pages) < total:
            data = get("pages", count=500, offset=len(pages))
            total = data["total"]
            if not data["data"]:
                break
            pages.extend(data["data"])
        for page in sorted(pages, key=lambda row: (row["book_id"], row["id"])):
            if only_book is not None and page["book_id"] != only_book:
                continue
            steps = [("page", "pages", page["id"]), ("chapter", "chapters", page["chapter_id"]), ("book", "books", page["book_id"])]
            result, source = None, "no tag"
            for label, kind, entity_id in steps:
                result, readable = decision(kind, entity_id) if entity_id else (None, True)
                if result is not None:
                    source = f"{label} tag" if readable else f"{label} could not be read"
                    break
            word = "IN" if result else "OUT"
            totals[word, source] += 1
            print(f"{word:<3} {page['id']:<6} book {page['book_id']:<5} {source}")
            time.sleep(PAUSE_S)
    print(", ".join(f"{word} by {source}: {count}" for (word, source), count in sorted(totals.items())) or "no pages")


if __name__ == "__main__":
    main()
