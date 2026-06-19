import logging
from pathlib import Path
import pandas as pd

log = logging.getLogger(__name__)


def select_thread_ids(
    conn,
    min_thread_messages=3,
    max_threads=15,
    prefer_relevant=True,
    min_priority=None,
    min_participants=3,
):
    # check if triage table exists
    check_sql = (
        "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'triage')"
    )
    check_df = pd.read_sql(check_sql, conn)
    triage_exists = check_df.iloc[0, 0]

    # first try to get relevant threads from triage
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
        df = pd.read_sql(
            sql, conn, params=(min_thread_messages, min_participants, max_threads)
        )
        if not df.empty:
            result = []
            for x in df["thread_id"].tolist():
                result.append(int(x))
            return result

    # fallback query - build extra filter if needed
    extra = ""
    params = [min_thread_messages, min_participants, max_threads]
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

    result = []
    for x in df["thread_id"].tolist():
        result.append(int(x))
    return result


def build_relationship_graph_data(conn, thread_ids, min_edge_messages=2):
    """Build participant graph for selected threads.

    Only includes directed sender->recipient edges where at least
    ``min_edge_messages`` messages were exchanged (default 2), so one-off
    interactions do not clutter the visualization.
    """
    if not thread_ids:
        empty_stats = {"nodes": 0, "edges": 0, "min_edge_messages": min_edge_messages}
        return {
            "nodes": [],
            "edges": [],
            "thread_ids": [],
            "stats": empty_stats,
        }

    sql = """
        SELECT m.sender_id AS a, mp.participant_id AS b, COUNT(*) AS weight
        FROM messages m
        JOIN message_participants mp
          ON mp.message_id = m.message_id AND mp.role = 'to'
        WHERE m.thread_id = ANY(%s)
          AND m.sender_id IS NOT NULL
          AND m.sender_id <> mp.participant_id
        GROUP BY 1, 2
        HAVING COUNT(*) >= %s
    """
    df = pd.read_sql(sql, conn, params=(thread_ids, min_edge_messages))

    pids = []
    if not df.empty:
        set_a = set(df["a"])
        set_b = set(df["b"])
        combined = set_a.union(set_b)
        pids = sorted(combined)

    names = {}
    if pids:
        name_sql = (
            "SELECT participant_id, COALESCE(display_name, email_address, 'P'||participant_id) AS name "
            "FROM participants WHERE participant_id = ANY(%s)"
        )
        ndf = pd.read_sql(name_sql, conn, params=(pids,))
        for idx, row in ndf.iterrows():
            pid = int(row["participant_id"])
            name = str(row["name"])
            names[pid] = name

    nodes = []
    for pid in pids:
        label = names.get(pid, f"P{pid}")
        nodes.append({
            "id": f"P{pid}",
            "label": label,
            "group": "participant",
        })

    edges = []
    for idx, row in df.iterrows():
        w = int(row["weight"])
        source_id = f"P{int(row['a'])}"
        target_id = f"P{int(row['b'])}"
        edges.append({
            "source": source_id,
            "target": target_id,
            "weight": w,
            "value": w,
            "label": f"{w} msgs",
            "title": f"relationship_strength={w}",
        })

    max_weight = 0
    for e in edges:
        if e["weight"] > max_weight:
            max_weight = e["weight"]

    stats = {
        "nodes": len(nodes),
        "edges": len(edges),
        "threads": len(thread_ids),
        "max_edge_weight": max_weight,
        "min_edge_messages": min_edge_messages,
    }

    return {
        "thread_ids": thread_ids,
        "nodes": nodes,
        "edges": edges,
        "stats": stats,
    }


def build_message_graph_data(conn, thread_ids, max_messages_per_thread=25):
    """Build message/participant graph with dates in labels."""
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

    nodes = []
    edges = []
    seen_participants = set()

    for tid in thread_ids:
        sub = df[df["thread_id"] == tid].head(max_messages_per_thread)
        if sub.empty:
            continue

        t_node = f"T{tid}"
        first_row = sub.iloc[0]
        subj = str(first_row.get("subject") or "")
        if len(subj) > 50:
            subj = subj[:50]

        nodes.append({
            "id": t_node,
            "label": f"Thread {tid}",
            "title": subj,
            "group": "thread",
        })

        prev_msg = None
        for idx, row in sub.iterrows():
            mid = int(row["message_id"])
            m_node = f"M{mid}"

            dt = row.get("date_utc")
            if hasattr(dt, "strftime"):
                dstr = dt.strftime("%Y-%m-%d %H:%M")
            else:
                dstr = str(dt or "")[:16]

            sender = str(row.get("sender_name") or "Unknown")
            if len(sender) > 40:
                sender = sender[:40]

            receivers = str(row.get("receiver_names") or "")
            if len(receivers) > 60:
                receivers = receivers[:60]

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

    filter_text = (
        f"threads>={len(thread_ids)} selected; max {max_messages_per_thread} msgs/thread"
    )

    return {
        "thread_ids": thread_ids,
        "nodes": nodes,
        "edges": edges,
        "filter": filter_text,
    }


def render_pyvis_html(graph_data, output_path, height="700px", width="100%"):
    try:
        from pyvis.network import Network
    except ImportError:
        log.warning("pyvis not installed; pip install pyvis")
        return None

    net = Network(height=height, width=width, directed=True, notebook=False)
    net.barnes_hut(gravity=-8000, central_gravity=0.3, spring_length=120)

    node_list = graph_data.get("nodes", [])
    for n in node_list:
        node_id = n["id"]
        label = n.get("label", n["id"])
        title = n.get("title", "")
        group = n.get("group", "")
        net.add_node(node_id, label=label, title=title, group=group)

    edge_list = graph_data.get("edges", [])
    for e in edge_list:
        title = e.get("title", e.get("label", ""))
        label = e.get("label", "")
        weight = e.get("weight", e.get("value"))
        net.add_edge(
            e["source"],
            e["target"],
            title=title,
            label=label,
            value=weight,
            width=max(1, min(12, int(weight or 1))),
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    net.save_graph(str(output_path))
    log.info("Wrote Pyvis graph: %s", output_path)
    return str(output_path)


def build_demo_pyvis(conn, output_dir=None, **kwargs):
    if output_dir is None:
        output_dir = Path(__file__).resolve().parents[1] / "demo" / "graphs"

    thread_ids = select_thread_ids(conn, **kwargs)
    data = build_message_graph_data(conn, thread_ids)
    html_file = output_dir / "relationships_demo.html"
    html_path = render_pyvis_html(data, html_file)

    result = {"html_path": html_path}
    result.update(data)
    return result
