import pandas as pd

try:
    import networkx as nx
except ImportError:
    nx = None


def build_relationship_graph(conn, min_thread_messages=3, max_nodes=200):
    if nx is None:
        return {"error": "networkx not installed", "nodes": [], "edges": []}

    check = pd.read_sql(
        "SELECT EXISTS (SELECT 1 FROM information_schema.tables WHERE table_name = 'thread_data') AS ok",
        conn,
    )
    if bool(check.iloc[0, 0]):
        sql = """
            SELECT thread_id, thread_subject, total_messages, participant_list
            FROM thread_data
            WHERE COALESCE(total_messages, 0) > %s
            ORDER BY total_messages DESC
            LIMIT 200
        """
        df = pd.read_sql(sql, conn, params=(min_thread_messages,))
        G = nx.Graph()
        for _, r in df.iterrows():
            tid = str(r["thread_id"])
            subj = str(r.get("thread_subject") or "")[:60]
            G.add_node(f"T{tid}", label=f"Thread {tid}", subject=subj)
            parts = str(r.get("participant_list") or "").split(";")
            for p in parts:
                p = p.strip()
                if not p:
                    continue
                pid = p[:30]
                G.add_node(pid, label=pid)
                G.add_edge(pid, f"T{tid}")
        nodes = []
        for n in G.nodes():
            node_data = {"id": n}
            node_data.update(G.nodes[n])
            nodes.append(node_data)
        edges = []
        for u, v in G.edges():
            edges.append({"source": u, "target": v})
        if len(nodes) > max_nodes:
            nodes = nodes[:max_nodes]
        return {
            "thread_count": len(df),
            "node_count": len(nodes),
            "edge_count": len(edges),
            "nodes": nodes,
            "edges": edges,
            "filter": f"thread_data with > {min_thread_messages} messages",
        }

    sql = """
        SELECT t.thread_id, t.message_count, t.subject,
               mp.participant_id, p.display_name, p.email_address
        FROM threads t
        JOIN messages m ON m.thread_id = t.thread_id
        JOIN message_participants mp ON mp.message_id = m.message_id
        JOIN participants p ON p.participant_id = mp.participant_id
        WHERE COALESCE(t.message_count, 0) > %s
        LIMIT 5000
    """
    try:
        df = pd.read_sql(sql, conn, params=(min_thread_messages,))
    except Exception as e:
        return {"nodes": [], "edges": [], "error": str(e)}

    G = nx.Graph()
    for _, r in df.iterrows():
        tid = int(r["thread_id"])
        pid = int(r["participant_id"])
        name = r.get("display_name") or r.get("email_address") or f"P{pid}"
        G.add_node(f"P{pid}", label=str(name)[:40])
        G.add_node(f"T{tid}", label=f"Thread {tid}")
        G.add_edge(f"P{pid}", f"T{tid}")

    all_node_ids = list(G.nodes())
    nodes = []
    for n in all_node_ids[:max_nodes]:
        node_data = {"id": n}
        node_data.update(G.nodes[n])
        nodes.append(node_data)
    node_ids = set()
    for n in nodes:
        node_ids.add(n["id"])
    edges = []
    for u, v in G.edges():
        if u in node_ids and v in node_ids:
            edges.append({"source": u, "target": v})

    if not df.empty:
        thread_count = df["thread_id"].nunique()
    else:
        thread_count = 0

    return {
        "thread_count": thread_count,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "nodes": nodes,
        "edges": edges,
        "filter": f"threads with > {min_thread_messages} messages",
    }
