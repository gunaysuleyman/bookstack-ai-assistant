# Rollout: egress policy mode (rag-policy-gate) to production bookstack-ct

Preconditions: Astra 6.3 High final approval, Gemini 4 Neon High approval (done), 426 local tests, local staging on a
production clone with gpt-6-luna (done: book 20 not indexed, restricted_indexed_pages=0, EN/TR/DE questions answered
from the right pages, catalog counts from the user's scope, image question answered).

Only the RAG container changes. BookStack (image sha256:b78cfdc…), MariaDB container and all data volumes stay as they are.

1. Publish code: push branch `rag-policy-gate` to GitHub (origin) — needs user approval. On the server, check out the exact
   commit into `/opt/bookstack-releases/rag-pilot-<sha>` (same pattern as previous releases), `chmod 700` it, and create the
   empty `rag_service/chroma_db` directory: `/app` is mounted read-only, so the state volume needs that mountpoint or the
   container fails to start.
2. Policy file (root-only): `/opt/bookstack-releases/policies/egress-v1.json`
   `{"version": 1, "deny": {"book_ids": [20], "chapter_ids": [21, 27], "page_ids": []}}`
3. New overlay `/opt/bookstack-releases/runtime/compose.<sha>.yml`, copied from compose.1da57e5.yml with:
   - rag_service volume `/opt/bookstack-releases/rag-pilot-<sha>/rag_service:/app:ro`
   - remove `RAG_APPROVED_REVISIONS_FILE` and its mount; add `RAG_EGRESS_POLICY_FILE=/run/egress-policy.json` + ro mount
   - `ADAPTIVE_VISUAL_INDEX=1` (image questions); keep `OUTPUT_RESERVE_TOKENS=4000`, `REASONING_OPENAI_MODEL=high`,
     `REQUEST_DEADLINE_SECONDS=90`, `EMBEDDING_MODEL_ID=text-embedding-3-small`, same image (no dependency changes).
   - policy mode uses its own state dir and collection (`…_egress_v1`); the old index is not touched (rollback-safe).
4. `docker compose -p bookstack-ai -f /opt/bookstack-ai/docker-compose.yml -f compose.<sha>.yml up -d --no-deps rag_service`
   then verify BookStack/MariaDB container ids and start times unchanged.
5. Wait for the first full reconcile; `/ready`: ready=true, egress_policy.mode=policy, reconcile_completed=true, restricted_indexed_pages=0, vision=true. `/ready` stays 503 (`checks.egress_reconcile=false`) until one full reconcile has completed; a page whose book cannot be read keeps it failing.
   Log check: pages 22, 23, 28, 30 reported "restricted … will not be indexed".
6. Webhook events: run `rag_service/deploy/register-page-webhook.php` in the bookstack container (changes BookStack webhook
   config, needs user approval). It updates the webhook named "RAG page updates" with the current token and all needed events
   (page_move, chapter_*, book_sort, bookshelf_update…). Disable any older webhook to the same endpoint: in production
   "BookStack RAG Sync" tracked `all` events but had an old token, so the service answered 401. Prove delivery with a
   temporary page (done on 2026-12-23: create, update, move and delete reached the index).
7. Smoke via service scope (same script as staging) and an authenticated widget check by the user: greeting EN/TR,
   "How many books are there?", "My computer is broken, who should I contact?", image question, a PISA 2029 question
   (must not answer from book 20).
8. Rollback: `up -d --no-deps rag_service` with the previous overlay `compose.1da57e5.yml` (manifest mode, old state dir).

Later (defence in depth, separate approval): dedicated Internal_ai BookStack API token without view on book 20 for ingest.
Token requirement: the denylist fails closed when a denied book, chapter or page id is not visible to the ingest
token (no egress, /ready 503 with egress_policy.denylist.status=incomplete). The ingest token must therefore be able
to read restricted entities' metadata; production keeps the current Admin-level token. An Internal_ai token without
view on book 20 would keep egress off until the denylist gets another source of restricted names.

Done on 2026-12-18: release `rag-pilot-6009a44`, overlay `compose.6009a44.yml`, policy `policies/egress-v1.json`
(book 20, chapters 21/27, pages 22/23/28/30). `/ready` 200, restricted_indexed_pages 0, smoke questions answered.
