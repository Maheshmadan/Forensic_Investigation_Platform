from __future__ import annotations

import logging
import re
import sys
from collections import defaultdict
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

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
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _parse_vector(val: Any) -> np.ndarray | None:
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


def load_thread_vectors(conn, normalize: bool) -> dict[int, np.ndarray]:
    sql = """
        SELECT thread_id, embedding
        FROM embeddings
        WHERE embedding IS NOT NULL
        ORDER BY thread_id, chunk_index
    """
    by_thread: dict[int, list[np.ndarray]] = defaultdict(list)
    with db_cursor(conn) as cur:
        cur.execute(sql)
        for row in cur.fetchall():
            tid = int(row["thread_id"])
            vec = _parse_vector(row["embedding"])
            if vec is not None:
                by_thread[tid].append(vec)

    thread_vec: dict[int, np.ndarray] = {}
    for tid, vecs in by_thread.items():
        mean = np.mean(np.stack(vecs, axis=0), axis=0).astype(np.float32)
        if normalize:
            norm = np.linalg.norm(mean)
            if norm > 0:
                mean = mean / norm
        thread_vec[tid] = mean
    log.info("Loaded %d thread vectors from embeddings", len(thread_vec))
    return thread_vec


def jaccard_similarity(a: str, b: str) -> float:
    ta = set(re.findall(r"\w+", (a or "").lower()))
    tb = set(re.findall(r"\w+", (b or "").lower()))
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def text_overlap(a: str, b: str, method: str = "jaccard") -> float:
    if method == "sequence":
        return SequenceMatcher(None, a or "", b or "").ratio()
    return jaccard_similarity(a, b)


def _similarity_search(
    thread_ids: list[int],
    matrix: np.ndarray,
    top_k: int,
    backend: str,
    threshold: int,
) -> list[tuple[int, int, float]]:
    n = len(thread_ids)
    pairs: list[tuple[int, int, float]] = []
    if n == 0:
        return pairs

    use_faiss = backend == "faiss" or (backend == "auto" and n >= threshold)
    if use_faiss:
        try:
            import faiss  # type: ignore

            index = faiss.IndexFlatIP(matrix.shape[1])
            index.add(matrix.astype(np.float32))
            k = min(top_k + 1, n)
            scores, indices = index.search(matrix.astype(np.float32), k)
            for i in range(n):
                for jpos in range(k):
                    j = int(indices[i, jpos])
                    if j < 0 or j >= n or j <= i:
                        continue
                    pairs.append((thread_ids[i], thread_ids[j], float(scores[i, jpos])))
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


def fetch_thread_effective_bodies(conn) -> dict[int, str]:
    sql = """
        SELECT thread_id_int, effective_body
        FROM triage
        WHERE effective_body IS NOT NULL AND LENGTH(TRIM(effective_body)) > 0
    """
    best: dict[int, str] = {}
    with db_cursor(conn) as cur:
        cur.execute(sql)
        for row in cur.fetchall():
            tid = int(row["thread_id_int"])
            body = str(row["effective_body"])
            if tid not in best or len(body) > len(best[tid]):
                best[tid] = body
    return best


def fetch_thread_text_for_overlap(conn) -> dict[int, str]:
    best: dict[int, str] = {}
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
            if tid not in best or len(text) > len(best[tid]):
                best[tid] = text

    for tid, body in fetch_thread_effective_bodies(conn).items():
        if body.strip():
            best[tid] = body

    return best


def fetch_messages_by_threads(conn, thread_ids: set[int]) -> dict[int, list[dict]]:
    if not thread_ids:
        return {}
    sql = """
        SELECT t.message_id, t.thread_id, t.thread_id_int, t.priority_score, m.date_utc
        FROM triage t
        JOIN messages m ON m.message_id = t.message_id_int
        WHERE t.thread_id_int = ANY(%s)
    """
    out: dict[int, list[dict]] = defaultdict(list)
    with db_cursor(conn) as cur:
        cur.execute(sql, (list(thread_ids),))
        for row in cur.fetchall():
            out[int(row["thread_id_int"])].append(dict(row))
    return out


def _triage_has_column(conn, column: str) -> bool:
    with db_cursor(conn) as cur:
        cur.execute(
            """
            SELECT 1 FROM information_schema.columns
            WHERE table_schema = 'public' AND table_name = 'triage' AND column_name = %s
            """,
            (column,),
        )
        return cur.fetchone() is not None


def run_duplication(
    conn,
    cfg: dict | None = None,
    thread_ids_filter: set[int] | None = None,
) -> int:
    cfg = cfg or load_config()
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
    matrix = np.stack([full_thread_vec[t] for t in all_thread_ids], axis=0)
    candidates = _similarity_search(all_thread_ids, matrix, top_k, backend, small_thresh)

    if thread_ids_filter is not None:
        focus = thread_ids_filter
        candidates = [
            (t1, t2, sim) for t1, t2, sim in candidates if t1 in focus or t2 in focus
        ]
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

    clusters: dict[int, set[int]] = defaultdict(set)
    threads_in_uf = set(uf.parent.keys())
    for tid in threads_in_uf:
        clusters[uf.find(tid)].add(tid)

    multi_clusters = {root: members for root, members in clusters.items() if len(members) > 1}
    if not multi_clusters:
        log.info("No duplicate clusters found")
        return 0

    all_cluster_threads: set[int] = set()
    for members in multi_clusters.values():
        all_cluster_threads.update(members)

    msgs_by_thread = fetch_messages_by_threads(conn, all_cluster_threads)
    has_is_duplicate = _triage_has_column(conn, "is_duplicate")

    def sort_key(m: dict) -> tuple:
        pr = float(m.get("priority_score") or 0)
        dt = m.get("date_utc")
        if isinstance(dt, datetime):
            ts = dt.timestamp()
        else:
            ts = 0.0
        return (-pr, ts)

    updated_mids: set[int] = set()
    with conn.cursor() as cur:
        for idx, members in enumerate(
            sorted(multi_clusters.values(), key=lambda s: min(s)),
            start=1,
        ):
            cid = f"dup_{idx:06d}"
            all_messages: list[dict] = []
            for tid in members:
                all_messages.extend(msgs_by_thread.get(tid, []))
            if not all_messages:
                continue
            dup_count = max(len(all_messages) - 1, 0)
            rep_mid = sorted(all_messages, key=sort_key)[0]["message_id"]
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
    log.info("Assigned %d messages across %d duplicate clusters", len(updated_mids), len(multi_clusters))
    return len(updated_mids)


def main(thread_ids: set[int] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    conn = get_connection()
    try:
        return run_duplication(conn, thread_ids_filter=thread_ids)
    finally:
        conn.close()


if __name__ == "__main__":
    n = main()
    print(f"Updated {n} messages with cluster assignments")
