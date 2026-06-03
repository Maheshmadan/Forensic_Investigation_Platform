from __future__ import annotations
from datetime import datetime, timezone


def stamp_processed_at(conn, message_ids: list[str] | None = None) -> None:
    now = datetime.now(timezone.utc)
    with conn.cursor() as cur:
        if message_ids:
            cur.executemany(
                "UPDATE triage SET processed_at = %s WHERE message_id = %s AND processed_at IS NULL",
                [(now, mid) for mid in message_ids],
            )
        else:
            cur.execute(
                "UPDATE triage SET processed_at = %s WHERE processed_at IS NULL",
                (now,),
            )
    conn.commit()
