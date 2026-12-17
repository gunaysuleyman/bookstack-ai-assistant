"""Adaptive RAG path. Inactive unless ADAPTIVE_RAG is enabled."""

# pc-v3: embedded text carries a page/book/chapter breadcrumb (chunking.breadcrumb); requires a re-embed.
# pc-v4: internal BookStack links are removed or neutralised at ingest (internal_links); stored chunks from
# pc-v3 may still hold raw links, which the egress guard refuses, so they must be rebuilt.
SCHEMA_VERSION = "pc-v4"
INDEX_VERSION = "adaptive-2"
