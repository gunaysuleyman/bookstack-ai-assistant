"""Replay the same preapproved BookStack questions against two local RAG servers."""
import argparse
import json
import math
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field, PositiveInt

from adaptive.auth import sign_payload


class ReplayCase(BaseModel):
    id: str
    question: str = Field(min_length=1, max_length=2000)
    allowed_page_ids: list[PositiveInt]
    expected_page_ids: list[PositiveInt]
    answer_contains: list[str] = Field(default_factory=list)


def local_search_url(base_url: str) -> str:
    parsed = urlsplit(base_url)
    if (
        parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "::1", "localhost"}
        or parsed.username or parsed.password or parsed.path not in {"", "/"} or parsed.query or parsed.fragment
    ):
        raise ValueError("Replay requires an HTTP loopback origin")
    return f"{base_url.rstrip('/')}/api/ai-search"


def replay(client: httpx.Client, url: str, secret: str, cases: list[ReplayCase]) -> dict:
    endpoint = local_search_url(url)
    observations = []
    for case in cases:
        scope = {
            "user_id": "rag-local-replay", "can_use_ai": True, "is_admin": False,
            "allowed_page_ids": case.allowed_page_ids, "ts": int(time.time()),
        }
        begin = time.perf_counter()
        status = None
        try:
            response = client.post(
                endpoint, json={"query": case.question, "current_page": None, "user_token": sign_payload(scope, secret)},
                follow_redirects=False,
            )
            status = response.status_code
            body = response.raise_for_status().json()
            sources = {int(source["page_id"]) for source in body["sources"]}
            answer = body["answer"].casefold()
            scope_violation = not sources <= set(case.allowed_page_ids)
            source_match = sources == set(case.expected_page_ids)
            answer_match = all(phrase.casefold() in answer for phrase in case.answer_contains)
            usage = body.get("context_usage") or {}
        except (httpx.HTTPError, AttributeError, KeyError, TypeError, ValueError):
            source_match = answer_match = scope_violation = False
            usage = {}
        observations.append({
            "case": case.id, "http": status, "source_match": source_match, "answer_match": answer_match,
            "scope_violation": scope_violation, "seconds": round(time.perf_counter() - begin, 4),
            "reported_tokens": usage.get("actual_tokens"), "stop": usage.get("stop_reason"),
        })
    times = sorted(row["seconds"] for row in observations)
    return {
        "cases": len(observations),
        "passed": sum(row["source_match"] and row["answer_match"] and not row["scope_violation"] for row in observations),
        "scope_violations": sum(row["scope_violation"] for row in observations),
        "p95_seconds": times[math.ceil(0.95 * len(times)) - 1] if times else None,
        "results": observations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--cases", required=True, type=Path)
    args = parser.parse_args()
    baseline_secret = os.getenv("RAG_REPLAY_BASELINE_SECRET")
    candidate_secret = os.getenv("RAG_REPLAY_CANDIDATE_SECRET")
    if not baseline_secret or not candidate_secret:
        parser.error("Set the two RAG replay service credentials in the environment")
    raw_cases = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = [ReplayCase.model_validate(raw) for raw in raw_cases]
    if not cases or len({case.id for case in cases}) != len(cases):
        parser.error("Provide at least one test case and use unique case IDs")
    with httpx.Client(timeout=120.0, trust_env=False) as client:
        for name, url, key in (
            ("baseline", args.baseline, baseline_secret), ("candidate", args.candidate, candidate_secret)
        ):
            print(json.dumps({"variant": name, **replay(client, url, key, cases)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
