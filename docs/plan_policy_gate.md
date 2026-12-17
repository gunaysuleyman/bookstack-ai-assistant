# Plan v2: central egress policy instead of per-revision approval (branch rag-policy-gate, base 1da57e5)

v2 addresses the Astra 6.3 High review of v1 (RED): central deny-by-default guard for every external provider path,
fail-closed configuration, move/chapter webhooks, fresh index, local catalog, history limited to user turns,
server-side titles, reordered work packages.

## Facts (production, read 2026-12-17)
- Production RAG runs 1da57e5 in guarded mode: `RAG_APPROVED_REVISIONS_FILE` with ONE page (id 7, "WHO TO CONTACT").
  `/ready`: embedding_model_id=hash-bow, tools_enabled=false, multi_query=false, hierarchy_search=false.
- BookStack v26.09.3: 6 books, 5 shelves, 5 chapters, 16 published pages. Content mostly English; users ask in Turkish.
- Restricted set (user decision): ONLY PISA 2029 must never reach an external provider: book 20 (chapters 21, 27;
  pages 22, 23, 28, 30). Book 1 is PISA 2025 and MAY go out. Text markers: "2029", "PISA 2029", "FR-ZZ".
- RAG's BookStack API token belongs to user 1 (Admin + all roles) and can read book 20. Role Internal_ai (id 7)
  cannot view book 20.
- Requirements: (1) natural conversation, (2) understand any question and match the right documents,
  (3) each user only reaches documents they can view in BookStack.

## Threat model and invariants
I1. No text, title, breadcrumb, tag, image or chunk of a restricted page is ever sent to any external provider
    (LLM, embedding, vision; including retries, fallbacks, judge, follow-up, tool outputs).
I2. Restricted = page/chapter/book id in the policy deny-list, OR the page's book/chapter cannot be resolved
    (fail closed), OR any of name/book name/chapter name/tags/text matches the marker regex.
I3. Missing/invalid policy configuration => the service refuses to start in any mode that has an external provider
    configured, unless the legacy revision manifest is set (old mode kept intact, mutually exclusive with policy).
I4. Users only see pages in their BookStack scope (unchanged), now also intersected with the policy for everything
    that reaches a provider or a catalog answer.
Residual risk (accepted, documented): a user who can view book 20 may paste unmarked PISA 2029 text into the chat;
the marker check on query/user turns reduces but cannot eliminate this. Assistant turns are never re-sent.

## Design
1. New module `adaptive/egress_policy.py`: `EgressPolicy` (deny ids, marker regex incl. `PISA\s*2029`, page->book/chapter
   resolution via store/BookStack), `is_restricted(page)`, and `guard(purpose, texts, page_ids)` that raises
   `EgressDenied` on any restricted id, unknown id or marker match.
2. Single choke point: wrap the provider clients (LLM complete incl. retries/fallback models, embedding client for both
   documents and queries, vision client) so EVERY outbound call passes `guard`. Providers cannot be constructed
   without a policy (or the legacy manifest). Tests spy on all outbound HTTP bodies.
3. Ingest: sync/indexer evaluate policy BEFORE vision and embedding; restricted pages are tombstoned and their
   chunks/vectors/metadata removed. Legacy (non-adaptive) indexing path (jobs.py ~44-55, main.py ~267) disabled in
   policy mode. Metadata changes (book rename/move) trigger re-evaluation and re-embedding.
4. Webhooks: handle page_move, chapter_move, chapter_update, book_update (and keep page_*): re-evaluate every page in
   the affected book/chapter; reconcile job as safety net.
5. Index: new collection name + new state dir; first start does a full `verify_all=True` reindex; recovery path also
   policy-checked.
6. Answer path: tools ON, multi_query ON, hierarchy ON, real embeddings (text-embedding-3-small). Live re-check of
   selected pages before answer (reuse `_fresh_approved_candidates` idea, policy instead of digest).
   Source titles/urls always from the store, never from the client. History: only USER turns (last N), marker-checked.
7. Catalog (counts/lists): answered locally and deterministically from scope ∩ policy, no provider call.
   Greeting/thanks: deterministic local fast path. Empty-answer guard: never HTTP 200 with "".

## Work packages (sub-agents, TDD, in this worktree; order fixed to avoid file conflicts)
- WP-A+D (security first): egress_policy.py, provider wrappers (provider.py, embeddings.py, image_processor.py),
  main.py (configure/startup fail-closed, `_adaptive_llm`, webhook events, `_current_page_for_request` scope check +
  server-side title, register_scope assert_fresh, CORS to BOOKSTACK_EXTERNAL_URL origin), sync.py, indexer.py, jobs.py,
  config.py, engine.py guarded block generalised to policy mode, widget safeUrl, compose/.env.example/docs.
- WP-C (after A+D): retrieval. chunking.py `_embed_text` adds title + breadcrumb (policy-checked), adaptive/__init__.py
  schema bump, hybrid.py fts fold/stopwords/prefix, engine.py ~336-345 + tools.py route.query expansion guidance,
  call budget defaults (config.py, compose, .env.example) MAX_MODEL_CALLS=6. Judge changes ONLY if a failing test
  shows the contact-page case is rejected (tools.py 511-513 already allows partial contact evidence).
- WP-B (after C): conversation. engine.py greeting fast path, `_looks_turkish`, `_finish` empty guard,
  `_conversation`/`_compose` fallbacks, local catalog answers, history = user turns only.
- Integration tests, then local Docker rehearsal with disposable BookStack (book "PISA 2029" + normal books).

## Tests (minimum)
Restricted book/page never in any outbound body (LLM, embedding doc+query, vision, judge, follow-up, fallback model);
unmarked page in book 20 blocked by id; unknown book => blocked; page moved into/out of book 20 via webhook;
book rename adding "2029"; stale index/recovery; provider 403/timeout => 503 not empty 200; startup without policy
refuses; spoofed client current_page title ignored; greeting/catalog with 0 model calls; catalog excludes book 20 even
for admin; Turkish symptom question retrieves the contact page (multilingual embedding stub); no 200 with empty answer.

## Production rollout (each step needs user approval)
Internal_ai API token (view on all books except 20), env (policy vars, remove RAG_APPROVED_REVISIONS_FILE), new
collection + full reindex, /ready, authenticated checks of greeting / catalog count / support question, DB check that
no book-20 page is in the index.

## Astra 6.3 High review of v2: CONDITIONAL APPROVAL (security layer may start; manifest stays in production until met)
C1. Legacy off/shadow query modes, `/api/sources` (main.py ~133, ~465-484) and CLI entry points (adaptive/cli.py ~63-82)
    must either go through the same policy or be disabled when the policy is active.
C2. Live binding is checked too late today: page titles and judge candidates reach the model before selection
    (engine.py ~355, ~720). Every outbound call (and every retry) must verify that each included page id is bound to its
    current, policy-allowed revision (live BookStack metadata check, cached per request).
C3. Document embedding calls lose the page id (vector_index.py ~54, embeddings.py ~206): the embedding interface must
    carry page ids so the guard can check them. Query embeddings carry only user text: marker check.
C4. Images whose origin cannot be verified are blocked. Decision: in policy mode the visual index and vision stay OFF.
C5. Zero leakage proven at HTTP level (spy on every outbound request body) for: delayed webhook, stale index,
    content without page id, retries/fallback models.

## User requirement update (2026-12-17, after v2 review)
R1': conversation in ANY language, especially English; answers in the user's language (no Turkish-only heuristics;
     deterministic fallback texts must be language-aware).
R4: users can ask about images in documents they may view. C4 is REPLACED: vision stays ON in policy mode with image
    origin verification: data: URI = containing page; BookStack-hosted image => images.uploaded_to page AND containing
    page must both be policy-allowed and revision-bound; unknown origin => blocked; external only via trusted hosts.
    Production: denied book 20 holds 10 gallery images; allowed book 1 pages 3, 4, 14 contain images.
R5: catalog answers (deliberate plan change, replaces design item 7's "no provider call"). The user's rule is that
    everything except PISA 2029 (book 20) may go to external models. Catalog answers may therefore send verified,
    policy-allowed book and shelf names and counts to the model (purpose catalog_answer). Every such call is still
    checked by the guard: catalog pages are re-verified live on each call, and the denylist of restricted names,
    slugs and /link ids refuses any body that names a restricted entity.
