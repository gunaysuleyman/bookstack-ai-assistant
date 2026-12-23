"""List failed questions: python deploy/show_failures.py [error code]   (run inside the rag_service container)"""
import datetime
import os
import sqlite3
import sys

base = os.getenv("RAG_STATE_DIR", "/app/chroma_db")
if os.getenv("RAG_EGRESS_POLICY_FILE"):
    base = os.path.join(base, "egress-policy-v1")
db = sqlite3.connect(f"file:{os.path.join(base, 'rag_state.sqlite')}?mode=ro", uri=True)
code = sys.argv[1] if len(sys.argv) > 1 else "%"
rows = db.execute(
    "SELECT created_at, code, status, reason, user_id, seconds, query, detail FROM failed_questions"
    " WHERE code LIKE ? ORDER BY id DESC LIMIT 50", (code,),
).fetchall()
for created, code, status, reason, user, seconds, query, detail in rows:
    when = datetime.datetime.fromtimestamp(created, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    print(f"{when}  {code}  {status} {reason}  user={user or '-'}  {seconds:.1f}s\n    question: {query or '-'}\n    detail: {detail or '-'}")
print(f"{len(rows)} failed question(s)")
