import argparse
import json

from adaptive.revision_approval import approval_digest, has_restricted_marker
from sync import BookStackSync


def main():
    parser = argparse.ArgumentParser(description="Review one BookStack text revision locally.")
    parser.add_argument("page_id", type=int)
    parser.add_argument("--show-text", action="store_true", help="Print the revision for review in a private console.")
    args = parser.parse_args()
    if not 0 < args.page_id < 2**63:
        parser.error("Expected a positive BookStack page ID")
    page = BookStackSync(None, text_only=True).load_page(args.page_id)
    if page is None:
        raise SystemExit("BookStack page missing or contains a restricted marker")
    result = {"page_id": page.page_id, "updated_at": page.updated_at}
    if args.show_text:
        result["revision"] = page.model_dump(exclude={"generation"})
    result["restricted_marker"] = has_restricted_marker(page.model_dump_json())
    if page.updated_at and not result["restricted_marker"]:
        result["sha256"] = approval_digest(page)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
