"""Adaptive RAG path. Inactive unless ADAPTIVE_RAG is enabled."""

# pc-v3: embedded text carries a page/book/chapter breadcrumb (chunking.breadcrumb); requires a re-embed.
# pc-v4: internal BookStack links are removed or neutralised at ingest (internal_links); stored chunks from
# pc-v3 may still hold raw links, which the egress guard refuses, so they must be rebuilt.
# pc-v5: policy page text comes from rendered HTML only with allowlisted link text; pc-v4 chunks could hold
# raw-markdown links that the old parser missed, so they are rebuilt too.
# pc-v6: pages record the pages BookStack rendered into them ({{@id}} includes) and are held back when one is
# restricted; pc-v5 pages were indexed without that check.
# pc-v7: long sections are cut between lines and sentences and table rows keep their column names; pc-v6 joined
# all lines of a long section into one, so rows and list items ran into each other.
# pc-v8: a heading at the end of a passage moves to the passage with the text below it.
SCHEMA_VERSION = "pc-v8"
INDEX_VERSION = "adaptive-2"
