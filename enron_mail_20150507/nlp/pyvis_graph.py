"""
Build interactive Pyvis HTML graphs for high-signal threads (demo subset).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

log = logging.getLogger(__name__)


def select_thread_ids(
    conn,
    *,
    min_thread_messages: int = 3,
    max_threads: int = 15,
    prefer_relevant: bool = True,
    min_priority: float | None = None,
    min_participants: int = 3,
) -> list[int]:
    triage_exists = pd.read_sql(
        "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'triage')",
        conn,
    ).iloc[0, 0]

    if prefer_relevant and triage_exists:
        sql = """
            SELECT t.thread_id, MAX(tr.priority_score) AS pscore
            FROM threads t
            JOIN triage tr ON tr.thread_id_int = t.thread_id
            WHERE COALESCE(t.message_count, 0) >= %s
              AND COALESCE(t.participant_count, 0) >= %s
              AND LOWER(tr.triage_label) = 'relevant'
            GROUP BY t.thread_id
            ORDER BY pscore DESC NULLS LAST
            LIMIT %s
        """
        df = pd.read_sql(sql, conn, params=(min_thread_messages, min_participants, max_threads))
        if not df.empty:
            return [int(x) for x in df["thread_id"].tolist()]

    extra = ""
    params: list[Any] = [min_thread_messages, min_participants, max_threads]
    if min_priority is not None and triage_exists:
        extra = """
            AND EXISTS (
                SELECT 1 FROM triage tr
                WHERE tr.thread_id_int = t.thread_id
                  AND tr.priority_score >= %s
            )
        """
        params = [min_thread_messages, min_participants, min_priority, max_threads]

    sql = f"""
        SELECT t.thread_id
        FROM threads t
        WHERE COALESCE(t.message_count, 0) >= %s
          AND COALESCE(t.participant_count, 0) >= %s
        {extra}
        ORDER BY t.message_count DESC, t.end_date_utc DESC NULLS LAST
        LIMIT %s
    """
    df = pd.read_sql(sql, conn, params=tuple(params))
    return [int(x) for x in df["thread_id"].tolist()]


def build_relationship_graph_data(
    conn,
    thread_ids: list[int],
) -> dict[str, Any]:
    """Participant-to-participant graph for the selected threads.

    Nodes are participants (labeled by name). Edges connect a sender to each
    recipient; edge weight = number of messages exchanged across these threads
    (relationship strength). Returns nodes, weighted edges, and node/edge stats.
    """
    if not thread_ids:
        return {"nodes": [], "edges": [], "thread_ids": [], "stats": {"nodes": 0, "edges": 0}}

    sql = """
        SELECT m.sender_id AS a, mp.participant_id AS b, COUNT(*) AS weight
        FROM messages m
        JOIN message_participants mp
          ON mp.message_id = m.message_id AND mp.role = 'to'
        WHERE m.thread_id = ANY(%s)
          AND m.sender_id IS NOT NULL
          AND m.sender_id <> mp.participant_id
        GROUP BY 1, 2
    """
    df = pd.read_sql(sql, conn, params=(thread_ids,))

    pids = sorted(set(df["a"]).union(set(df["b"]))) if not df.empty else []
    names: dict[int, str] = {}
    if pids:
        ndf = pd.read_sql(
            "SELECT participant_id, COALESCE(display_name, email_address, 'P'||participant_id) AS name "
            "FROM participants WHERE participant_id = ANY(%s)",
            conn,
            params=(pids,),
        )
        names = {int(r["participant_id"]): str(r["name"]) for _, r in ndf.iterrows()}

    nodes = [{"id": f"P{pid}", "label": names.get(pid, f"P{pid}"), "group": "participant"} for pid in pids]
    edges = []
    for _, r in df.iterrows():
        w = int(r["weight"])
        edges.append({
            "source": f"P{int(r['a'])}",
            "target": f"P{int(r['b'])}",
            "weight": w,
            "value": w,
            "label": f"{w} msgs",
            "title": f"relationship_strength={w}",
        })

    return {
        "thread_ids": thread_ids,
        "nodes": nodes,
        "edges": edges,
        "stats": {
            "nodes": len(nodes),
            "edges": len(edges),
            "threads": len(thread_ids),
            "max_edge_weight": max((e["weight"] for e in edges), default=0),
        },
    }


def build_message_graph_data(
    conn,
    thread_ids: list[int],
    max_messages_per_thread: int = 25,
) -> dict[str, Any]:
    """Nodes/edges for messages and participants with dates in labels."""
    if not thread_ids:
        return {"nodes": [], "edges": [], "thread_ids": []}

    sql = """
        SELECT
            m.message_id,
            m.thread_id,
            m.date_utc,
            m.subject,
            COALESCE(sp.display_name, sp.email_address, 'Unknown') AS sender_name,
            COALESCE(rn.names, '') AS receiver_names
        FROM messages m
        LEFT JOIN participants sp ON m.sender_id = sp.participant_id
        LEFT JOIN LATERAL (
            SELECT string_agg(DISTINCT p.display_name, '; ' ORDER BY p.display_name) AS names
            FROM message_participants mp
            JOIN participants p ON mp.participant_id = p.participant_id
            WHERE mp.message_id = m.message_id AND mp.role = 'to'
        ) rn ON TRUE
        WHERE m.thread_id = ANY(%s)
        ORDER BY m.thread_id, m.date_utc ASC
    """
    df = pd.read_sql(sql, conn, params=(thread_ids,))
    nodes: list[dict] = []
    edges: list[dict] = []
    seen_participants: set[str] = set()

    for tid in thread_ids:
        sub = df[df["thread_id"] == tid].head(max_messages_per_thread)
        if sub.empty:
            continue
        t_node = f"T{tid}"
        subj = str(sub.iloc[0].get("subject") or "")[:50]
        nodes.append({
            "id": t_node,
            "label": f"Thread {tid}",
            "title": subj,
            "group": "thread",
        })
        prev_msg = None
        for _, r in sub.iterrows():
            mid = int(r["message_id"])
            m_node = f"M{mid}"
            dt = r.get("date_utc")
            dstr = dt.strftime("%Y-%m-%d %H:%M") if hasattr(dt, "strftime") else str(dt or "")[:16]
            sender = str(r.get("sender_name") or "Unknown")[:40]
            receivers = str(r.get("receiver_names") or "")[:60]
            title = f"From: {sender}\nTo: {receivers}\nDate: {dstr}"
            nodes.append({
                "id": m_node,
                "label": f"{sender}\n{dstr}",
                "title": title,
                "group": "message",
            })
            edges.append({"source": t_node, "target": m_node, "label": "contains"})
            p_node = f"P:{sender}"
            if p_node not in seen_participants:
                seen_participants.add(p_node)
                nodes.append({
                    "id": p_node,
                    "label": sender,
                    "title": sender,
                    "group": "participant",
                })
            edges.append({"source": p_node, "target": m_node, "label": "sent"})
            if prev_msg:
                edges.append({"source": prev_msg, "target": m_node, "label": "reply"})
            prev_msg = m_node

    return {
        "thread_ids": thread_ids,
        "nodes": nodes,
        "edges": edges,
        "filter": (
            f"threads>={len(thread_ids)} selected; max {max_messages_per_thread} msgs/thread"
        ),
    }


def render_pyvis_html(
    graph_data: dict[str, Any],
    output_path: Path,
    *,
    height: str = "700px",
    width: str = "100%",
) -> str | None:
    try:
        from pyvis.network import Network
    except ImportError:
        log.warning("pyvis not installed; pip install pyvis")
        return None

    net = Network(height=height, width=width, directed=True, notebook=False)
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=120)

    for n in graph_data.get("nodes", []):
        net.add_node(
            n["id"],
            label=n.get("label", n["id"]),
            title=n.get("title", ""),
            group=n.get("group", ""),
        )
    for e in graph_data.get("edges", []):
        net.add_edge(
            e["source"],
            e["target"],
            title=e.get("title", e.get("label", "")),
            label=e.get("label", ""),
            value=e.get("weight", e.get("value")),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    net.save_graph(str(output_path))
    log.info("Wrote Pyvis graph: %s", output_path)
    return str(output_path)


def build_demo_pyvis(
    conn,
    output_dir: Path | None = None,
    **kwargs,
) -> dict[str, Any]:
    output_dir = output_dir or Path(__file__).resolve().parents[1] / "demo" / "graphs"
    thread_ids = select_thread_ids(conn, **kwargs)
    data = build_message_graph_data(conn, thread_ids)
    html_path = render_pyvis_html(data, output_dir / "relationships_demo.html")
    return {"html_path": html_path, **data}
