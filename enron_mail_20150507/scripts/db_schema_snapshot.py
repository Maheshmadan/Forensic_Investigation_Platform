import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from database import get_connection

TABLES = [
    "message_table",
    "messages",
    "participants",
    "threads",
    "message_participants",
    "triage",
    "entities",
    "events",
    "evidence_links",
]

conn = get_connection()
cur = conn.cursor()
for t in TABLES:
    cur.execute(
        """
        SELECT EXISTS (
          SELECT 1 FROM information_schema.tables
          WHERE table_schema='public' AND table_name=%s
        )
        """,
        (t,),
    )
    if not cur.fetchone()[0]:
        print(f"=== {t}: MISSING")
        continue
    cur.execute(
        """
        SELECT column_name, data_type, is_nullable
        FROM information_schema.columns
        WHERE table_name=%s ORDER BY ordinal_position
        """,
        (t,),
    )
    cols = cur.fetchall()
    cur.execute(
        """
        SELECT c.conname, c.contype
        FROM pg_constraint c
        JOIN pg_class cl ON c.conrelid = cl.oid
        WHERE cl.relname = %s
        """,
        (t,),
    )
    cons = cur.fetchall()
    cur.execute(f"SELECT COUNT(*) FROM {t}")
    n = cur.fetchone()[0]
    pk = [c[0] for c in cons if c[1] == "p"]
    print(f"=== {t} rows={n} pk={pk}")
    for name, dtype, null in cols:
        print(f"  {name}: {dtype} null={null}")
conn.close()
