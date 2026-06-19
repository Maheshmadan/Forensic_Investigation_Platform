import logging
import re
import sys
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

from triage_db import db_cursor, ensure_triage_table, get_connection, load_config

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAG_DIR = ROOT / "rag"
if str(RAG_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_DIR))

from query import EMBEDDING_DIM  # noqa: E402


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra = self.find(a)
        rb = self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def parse_vector(val):
    if val is None:
        return None

    if isinstance(val, (list, tuple, np.ndarray)):
        arr = np.asarray(val, dtype=np.float32)
    elif hasattr(val, "__iter__") and not isinstance(val, (str, bytes)):
        arr = np.asarray(list(val), dtype=np.float32)
    else:
        s = str(val).strip()
        if s.startswith("[") and s.endswith("]"):
            arr = np.fromstring(s[1:-1], sep=",", dtype=np.float32)
        else:
            return None

    if arr.size != EMBEDDING_DIM:
        return None
    return arr


def load_thread_vectors(conn, normalize):
    sql = """
        SELECT thread_id, embedding
        FROM embeddings
        WHERE embedding IS NOT NULL
        ORDER BY thread_id, chunk_index
    """
    by_thread = {}
    with db_cursor(conn) as cur:
        cur.execute(sql)
        for row in cur.fetchall():
            tid = int(row["thread_id"])
            vec = parse_vector(row["embedding"])
            if vec is not None:
                if tid not in by_thread:
                    by_thread[tid] = []
                by_thread[tid].append(vec)

    thread_vec = {}
    for tid, vecs in by_thread.items():
        stacked = np.stack(vecs, axis=0)
        mean = np.mean(stacked, axis=0).astype(np.float32)
        if normalize:
            norm = np.linalg.norm(mean)
            if norm > 0:
                mean = mean / norm
        thread_vec[tid] = mean

    log.info("Loaded %d thread vectors from embeddings", len(thread_vec))
    return thread_vec


def jaccard_similarity(a, b):
    ta = set(re.findall(r"\w+", (a or "").lower()))
    tb = set(re.findall(r"\w+", (b or "").lower()))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    intersection = ta & tb
    union = ta | tb
    return len(intersection) / len(union)


def text_overlap(a, b, method="jaccard"):
    if method == "sequence":
        return SequenceMatcher(None, a or "", b or "").ratio()
    return jaccard_similarity(a, b)


def similarity_search(thread_ids, matrix, top_k, backend, threshold):
    n = len(thread_ids)
    pairs = []
    if n == 0:
        return pairs

    use_faiss = False
    if backend == "faiss":
        use_faiss = True
    elif backend == "auto" and n >= threshold:
        use_faiss = True

    if use_faiss:
        try:
            import faiss  # type: ignore

            index = faiss.IndexFlatIP(matrix.shape[1])
            index.add(matrix.astype(np.float32))
            k = top_k + 1
            if k > n:
                k = n
            scores, indices = index.search(matrix.astype(np.float32), k)
            for i in range(n):
                for jpos in range(k):
                    j = int(indices[i, jpos])
                    if j < 0 or j >= n or j <= i:
                        continue
                    score = float(scores[i, jpos])
                    pairs.append((thread_ids[i], thread_ids[j], score))
            return pairs
        except ImportError:
            log.warning("faiss not installed; falling back to sklearn")

    from sklearn.metrics.pairwise import cosine_similarity

    sim = cosine_similarity(matrix)
    for i in range(n):
        row = sim[i].copy()
        row[i] = -1.0
        if top_k >= n - 1:
            neighbors = np.argsort(-row)
        else:
            neighbors = np.argsort(-row)[:top_k]
        for j in neighbors:
            if row[j] < 0:
                continue
            if j > i:
                pairs.append((thread_ids[i], thread_ids[j], float(row[j])))
    return pairs


def fetch_thread_effective_bodies(conn):
    sql = """
        SELECT thread_id_int, effective_body
        FROM triage
        WHERE effective_body IS NOT NULL AND LENGTH(TRIM(effective_body)) > 0
    """
    best = {}
    with db_cursor(conn) as cur:
        cur.execute(sql)
        for row in cur.fetchall():
            tid = int(row["thread_id_int"])
            body = str(row["effective_body"])
            if tid not in best:
                best[tid] = body
            elif len(body) > len(best[tid]):
                best[tid] = body
    return best


def fetch_thread_text_for_overlap(conn):
    best = {}
    with db_cursor(conn) as cur:
        cur.execute(
            """
            SELECT thread_id, chunk_text
            FROM embeddings
            WHERE chunk_text IS NOT NULL AND LENGTH(TRIM(chunk_text)) > 0
            ORDER BY thread_id, chunk_index
            """
        )
        for row in cur.fetchall():
            tid = int(row["thread_id"])
            text = str(row["chunk_text"])
            if tid not in best:
                best[tid] = text
            elif len(text) > len(best[tid]):
                best[tid] = text

    bodies = fetch_thread_effective_bodies(conn)
    for tid, body in bodies.items():
        if body.strip():
            best[tid] = body

    return best


def fetch_messages_by_threads(conn, thread_ids):
    if not thread_ids:
        return {}

    sql = """
        SELECT t.message_id, t.thread_id, t.thread_id_int, t.priority_score, m.date_utc
        FROM triage t
        JOIN messages m ON m.message_id = t.message_id_int
        WHERE t.thread_id_int = ANY(%s)
    """
    out = {}
    with db_cursor(conn) as cur:
        cur.execute(sql, (list(thread_ids),))
        for row in cur.fetchall():
            tid = int(row["thread_id_int"])
            if tid not in out:
                out[tid] = []
            out[tid].append(dict(row))
    return out


def triage_has_column(conn, column):
    with db_cursor(conn) as cur:
        cur.execute(
            """
            SELECT 1 FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'triage' AND column_name = %s
            """,
            (column,),
        )
        row = cur.fetchone()
        if row is not None:
            return True
        return False


def get_message_sort_key(m):
    pr = float(m.get("priority_score") or 0)
    dt = m.get("date_utc")
    if isinstance(dt, datetime):
        ts = dt.timestamp()
    else:
        ts = 0.0
    return (-pr, ts)


def run_duplication(conn, cfg=None, thread_ids_filter=None):
    if cfg is None:
        cfg = load_config()
    ensure_triage_table(conn)

    top_k = int(cfg.get("faiss_top_k", 10))
    vec_thresh = float(cfg.get("vector_similarity_threshold", 0.75))
    text_thresh = float(cfg.get("text_overlap_threshold", 0.60))
    small_thresh = int(cfg.get("small_dataset_thread_threshold", 5000))
    normalize = bool(cfg.get("normalize_thread_vectors", True))
    backend = str(cfg.get("similarity_backend", "auto"))
    text_method = str(cfg.get("text_overlap_method", "jaccard"))

    full_thread_vec = load_thread_vectors(conn, normalize)
    if not full_thread_vec:
        log.warning("No embeddings found for deduplication")
        return 0

    all_thread_ids = sorted(full_thread_vec.keys())
    vectors = []
    for t in all_thread_ids:
        vectors.append(full_thread_vec[t])
    matrix = np.stack(vectors, axis=0)
    candidates = similarity_search(all_thread_ids, matrix, top_k, backend, small_thresh)

    if thread_ids_filter is not None:
        focus = thread_ids_filter
        filtered = []
        for t1, t2, sim in candidates:
            if t1 in focus or t2 in focus:
                filtered.append((t1, t2, sim))
        candidates = filtered
        log.info(
            "Dedup candidate pairs touching batch threads: %d (of full corpus %d threads)",
            len(candidates),
            len(all_thread_ids),
        )

    bodies = fetch_thread_text_for_overlap(conn)
    uf = UnionFind()
    vec_pass = 0
    text_pass = 0

    for t1, t2, sim in candidates:
        if sim < vec_thresh:
            continue
        vec_pass += 1
        b1 = bodies.get(t1, "")
        b2 = bodies.get(t2, "")
        overlap = text_overlap(b1, b2, text_method)
        if overlap >= text_thresh:
            text_pass += 1
            uf.union(t1, t2)

    log.info(
        "Dedup thresholds: vector>=%.2f (%d pairs), text>=%.2f (%d confirmed)",
        vec_thresh,
        vec_pass,
        text_thresh,
        text_pass,
    )

    clusters = {}
    threads_in_uf = set(uf.parent.keys())
    for tid in threads_in_uf:
        root = uf.find(tid)
        if root not in clusters:
            clusters[root] = set()
        clusters[root].add(tid)

    multi_clusters = {}
    for root, members in clusters.items():
        if len(members) > 1:
            multi_clusters[root] = members

    if not multi_clusters:
        log.info("No duplicate clusters found")
        return 0

    all_cluster_threads = set()
    for members in multi_clusters.values():
        for tid in members:
            all_cluster_threads.add(tid)

    msgs_by_thread = fetch_messages_by_threads(conn, all_cluster_threads)
    has_is_duplicate = triage_has_column(conn, "is_duplicate")

    updated_mids = set()
    cluster_list = list(multi_clusters.values())
    cluster_list.sort(key=lambda s: min(s))

    with conn.cursor() as cur:
        idx = 1
        for members in cluster_list:
            cid = f"dup_{idx:06d}"
            idx += 1

            all_messages = []
            for tid in members:
                thread_msgs = msgs_by_thread.get(tid, [])
                for m in thread_msgs:
                    all_messages.append(m)

            if not all_messages:
                continue

            dup_count = len(all_messages) - 1
            if dup_count < 0:
                dup_count = 0

            all_messages.sort(key=get_message_sort_key)
            rep_mid = all_messages[0]["message_id"]

            for m in all_messages:
                mid = m["message_id"]
                is_rep = mid == rep_mid
                if has_is_duplicate:
                    cur.execute(
                        """
                        UPDATE triage SET
                            cluster_id = %s,
                            duplicate_count = %s,
                            is_cluster_representative = %s,
                            is_duplicate = %s
                        WHERE message_id = %s AND cluster_id IS NULL
                        """,
                        (cid, dup_count, is_rep, is_rep, mid),
                    )
                else:
                    cur.execute(
                        """
                        UPDATE triage SET
                            cluster_id = %s,
                            duplicate_count = %s,
                            is_cluster_representative = %s
                        WHERE message_id = %s AND cluster_id IS NULL
                        """,
                        (cid, dup_count, is_rep, mid),
                    )
                updated_mids.add(mid)

    conn.commit()
    log.info(
        "Assigned %d messages across %d duplicate clusters",
        len(updated_mids),
        len(multi_clusters),
    )
    return len(updated_mids)


def main(thread_ids=None):
    logging.basicConfig(level=logging.INFO)
    conn = get_connection()
    try:
        return run_duplication(conn, thread_ids_filter=thread_ids)
    finally:
        conn.close()


if __name__ == "__main__":
    n = main()
    print(f"Updated {n} messages with cluster assignments")
