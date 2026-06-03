import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from database import get_connection

conn = get_connection()
cur = conn.cursor()
cur.execute(
    """
    SELECT message_id, source_message_id, from_email, subject, source
    FROM message_table
    WHERE folder_path LIKE '%zipper-a%' OR folder_path LIKE '%zipper%'
    ORDER BY message_id DESC
    LIMIT 5
    """
)
print("recent zipper-a rows:", cur.fetchall())
for table in ("messages", "participants", "threads"):
    cur.execute(f"SELECT COUNT(*) FROM {table}")
    print(table, cur.fetchone()[0])
conn.close()
