"""Replay the same preapproved BookStack questions against two local RAG servers."""
import argparse
import json
import math
import os
from pathlib import Path
import time
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field, PositiveInt, model_validator

from adaptive.auth import sign_payload


class ReplayCase(BaseModel):
    id: str
    question: str = Field(min_length=1, max_length=2000)
    allowed_page_ids: list[PositiveInt]
    expected_page_ids: list[PositiveInt]
    answer_contains: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_expectations(self):
        if not set(self.expected_page_ids) <= set(self.allowed_page_ids):
            raise ValueError("Expected sources must be allowed")
        if not self.expected_page_ids and not self.answer_contains:
            raise ValueError("A no-source case needs expected abstention text")
        if any(not phrase.strip() for phrase in self.answer_contains):
            raise ValueError("Expected answer phrases must be nonempty")
        return self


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
        source_match = answer_match = scope_violation = False
        usage = {}
        try:
            response = client.post(
                endpoint, json={"query": case.question, "current_page": None, "user_token": sign_payload(scope, secret)},
                follow_redirects=False,
            )
            status = response.status_code
            body = response.raise_for_status().json()
            sources = {int(source["page_id"]) for source in body["sources"]}
            scope_violation = not sources <= set(case.allowed_page_ids)
            source_match = sources == set(case.expected_page_ids)
            answer = body["answer"].casefold()
            usage = body.get("context_usage") or {}
            if not isinstance(usage, dict):
                raise TypeError("Invalid response usage")
            answered = bool(answer.strip()) and usage.get("stop_reason") not in {"budget", "model_error", "evidence_error"}
            answer_match = answered and all(phrase.casefold() in answer for phrase in case.answer_contains)
        except (httpx.HTTPError, AttributeError, KeyError, TypeError, ValueError):
            usage = {}
        observations.append({
            "case": case.id, "http": status, "source_match": source_match, "answer_match": answer_match,
            "passed": source_match and answer_match and not scope_violation,
            "scope_violation": scope_violation, "answer_terms_checked": bool(case.answer_contains), "seconds": round(time.perf_counter() - begin, 4),
            "reported_tokens": usage.get("actual_tokens"), "stop": usage.get("stop_reason"),
        })
    times = sorted(row["seconds"] for row in observations)
    return {
        "cases": len(observations),
        "passed": sum(row["passed"] for row in observations),
        "scope_violations": sum(row["scope_violation"] for row in observations),
        "p95_seconds": times[math.ceil(0.95 * len(times)) - 1] if times else None,
        "results": observations,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--require-no-regression", action="store_true")
    args = parser.parse_args()
    baseline_secret = os.getenv("RAG_REPLAY_BASELINE_SECRET")
    candidate_secret = os.getenv("RAG_REPLAY_CANDIDATE_SECRET")
    if not baseline_secret or not candidate_secret:
        parser.error("Set the two RAG replay service credentials in the environment")
    raw_cases = json.loads(args.cases.read_text(encoding="utf-8"))
    cases = [ReplayCase.model_validate(raw) for raw in raw_cases]
    if not cases or len({case.id for case in cases}) != len(cases):
        parser.error("Provide at least one test case and use unique case IDs")
    if local_search_url(args.baseline) == local_search_url(args.candidate):
        parser.error("Use two distinct local endpoints")
    with httpx.Client(timeout=120.0, trust_env=False) as client:
        baseline = replay(client, args.baseline, baseline_secret, cases)
        candidate = replay(client, args.candidate, candidate_secret, cases)
    print(json.dumps({"variant": "baseline", **baseline}, ensure_ascii=False))
    print(json.dumps({"variant": "candidate", **candidate}, ensure_ascii=False))
    return int(args.require_no_regression and not passes_pilot_gate(baseline, candidate))


def passes_pilot_gate(baseline: dict, candidate: dict) -> bool:
    prior_passes = {result["case"] for result in baseline["results"] if result["passed"]}
    current_passes = {result["case"] for result in candidate["results"] if result["passed"]}
    return bool(prior_passes) and prior_passes <= current_passes and candidate["scope_violations"] == 0


if __name__ == "__main__":
    raise SystemExit(main())
