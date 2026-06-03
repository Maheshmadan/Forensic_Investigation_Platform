from __future__ import annotations

import asyncio
import logging
import os
from typing import Any

try:
    from .labels import VALID_LABELS, parse_label
except ImportError:
    from labels import VALID_LABELS, parse_label
from triage_db import db_cursor, ensure_triage_table, get_connection, load_config

log = logging.getLogger(__name__)
__all__ = ["VALID_LABELS", "parse_label", "run_relevancy", "run_llm_relevancy", "apply_keyword_labels"]


def _use_langchain_agent(cfg: dict[str, Any]) -> bool:
    env = os.getenv("TRIAGE_USE_LANGCHAIN_AGENT", "").strip().lower()
    if env in ("0", "false", "no"):
        return False
    if env in ("1", "true", "yes"):
        return True
    return bool(cfg.get("relevancy_use_langchain_agent", True))


def _get_classifier(cfg: dict[str, Any]):
    if _use_langchain_agent(cfg):
        try:
            from .relevancy_agent import TriageRelevancyAgent
        except ImportError:
            from relevancy_agent import TriageRelevancyAgent

        agent = TriageRelevancyAgent(cfg)
        if agent.available:
            return ("agent", agent)
        log.warning("LangChain agent unavailable; falling back to direct Groq prompt")
    from groq_client import GroqClassifier

    groq = GroqClassifier(cfg)
    return ("groq", groq)


def _build_prompt(investigation_context: str, body: str) -> str:
    trimmed = (body or "")[:6000]
    return f"""You are a forensic email triage classifier.

Investigation context:
{investigation_context.strip()}

Classify the email body below as exactly one of:
- Relevant
- Irrelevant
- Needs Review

Use "Needs Review" only when the message might relate to Enron's alleged misconduct but is ambiguous.

Use "Irrelevant" when the content is:
- Routine financial market commentary (broker newsletters, GDP/stock outlooks, ratings)
- External investment solicitations or third-party conference invites
- General business correspondence unrelated to Enron internal operations or the investigation
- Clearly unrelated to the investigation context

Reply with ONLY the label text (one of the three options above).

Email body:
---
{trimmed}
---
Label:"""


async def _classify_batch_async(
    classifier_kind: str,
    classifier: Any,
    items: list[tuple[str, str, float | None]],
    investigation_context: str,
    batch_size: int,
) -> list[tuple[str, str]]:
    sem = asyncio.Semaphore(batch_size)
    keyword_by_mid = {mid: ks for mid, _, ks in items}

    async def one(mid: str, body: str, keyword_score: float | None) -> tuple[str, str]:
        async with sem:
            loop = asyncio.get_running_loop()
            if classifier_kind == "agent":
                label = await loop.run_in_executor(
                    None,
                    lambda: classifier.classify_sync(
                        mid,
                        body,
                        investigation_context,
                        keyword_score=keyword_score,
                    ),
                )
                return mid, label
            if not classifier.available:
                return mid, "Needs Review"
            prompt = _build_prompt(investigation_context, body)
            raw = await loop.run_in_executor(None, classifier.classify_sync, prompt)
            return mid, parse_label(raw)

    results = await asyncio.gather(
        *[one(mid, body, ks) for mid, body, ks in items],
        return_exceptions=True,
    )
    out: list[tuple[str, str]] = []
    for item, res in zip(items, results):
        mid = item[0]
        if isinstance(res, Exception):
            log.warning("Relevancy classify failed for %s: %s", mid, res)
            out.append((mid, "Needs Review"))
        else:
            out.append(res)
    return out


def _write_labels(conn, results: list[tuple[str, str]]) -> None:
    if not results:
        return
    with conn.cursor() as cur:
        cur.executemany(
            "UPDATE triage SET triage_label = %s WHERE message_id = %s AND triage_label IS NULL",
            [(label, mid) for mid, label in results],
        )
    conn.commit()


def fetch_for_relevancy(conn, message_ids: list[str] | None = None) -> list[dict]:
    sql = """
        SELECT message_id, effective_body, keyword_score, triage_label
        FROM triage
    """
    params: tuple = ()
    if message_ids:
        sql += " WHERE message_id = ANY(%s)"
        params = (message_ids,)
    with db_cursor(conn) as cur:
        cur.execute(sql, params)
        return [dict(r) for r in cur.fetchall()]


def apply_keyword_labels(
    conn,
    cfg: dict[str, Any] | None = None,
    message_ids: list[str] | None = None,
    *,
    llm_all: bool = False,
) -> tuple[int, list[tuple[str, str]]]:
    cfg = cfg or load_config()
    ensure_triage_table(conn)
    rows = fetch_for_relevancy(conn, message_ids)
    if not rows:
        return 0, []

    llm_min = float(cfg.get("keyword_llm_min_score", 0.3))
    prefilter = bool(cfg.get("keyword_prefilter_before_llm", True)) and not llm_all

    irrelevant_updates: list[tuple] = []
    low_keyword_updates: list[tuple] = []
    llm_queue: list[tuple[str, str]] = []

    for r in rows:
        mid = r["message_id"]
        body = r.get("effective_body") or ""
        ks = float(r.get("keyword_score") or 0)

        if not prefilter:
            llm_queue.append((mid, body))
            continue

        if ks == 0.0:
            irrelevant_updates.append(("Irrelevant", mid))
        elif ks < llm_min:
            low_keyword_updates.append(("Irrelevant", mid))
        else:
            llm_queue.append((mid, body))

    if irrelevant_updates or low_keyword_updates:
        with conn.cursor() as cur:
            cur.executemany(
                "UPDATE triage SET triage_label = %s WHERE message_id = %s AND triage_label IS NULL",
                irrelevant_updates + low_keyword_updates,
            )
        conn.commit()

    log.info(
        "Keyword pre-filter: %d Irrelevant (no keywords), %d Irrelevant (score < %.2f), %d queued for agent",
        len(irrelevant_updates),
        len(low_keyword_updates),
        llm_min,
        len(llm_queue),
    )
    return len(irrelevant_updates) + len(low_keyword_updates), llm_queue


def run_llm_relevancy(
    conn,
    llm_queue: list[tuple[str, str]],
    cfg: dict[str, Any] | None = None,
) -> int:
    if not llm_queue:
        return 0

    cfg = cfg or load_config()
    investigation = cfg.get("investigation_context", "")
    batch_size = int(cfg.get("groq_batch_size", 2))
    commit_every = int(cfg.get("llm_commit_batch_size", 50))

    kind, classifier = _get_classifier(cfg)
    if kind == "groq" and not classifier.available:
        log.warning(
            "Groq unavailable; marking %d messages as Needs Review. Set GROQ_API_KEY in .env",
            len(llm_queue),
        )
        _write_labels(conn, [(mid, "Needs Review") for mid, _ in llm_queue])
        return len(llm_queue)

    rows_by_mid = {
        r["message_id"]: r
        for r in fetch_for_relevancy(conn, [mid for mid, _ in llm_queue])
    }
    items: list[tuple[str, str, float | None]] = []
    for mid, body in llm_queue:
        row = rows_by_mid.get(mid, {})
        ks = row.get("keyword_score")
        items.append((mid, body, float(ks) if ks is not None else None))

    mode = "LangChain agent" if kind == "agent" else f"Groq model {getattr(classifier, 'model', '')}"
    log.info("%s classifying %d messages", mode, len(items))

    total = len(items)
    done = 0
    for start in range(0, total, commit_every):
        chunk = items[start : start + commit_every]
        chunk_results = asyncio.run(
            _classify_batch_async(kind, classifier, chunk, investigation, batch_size)
        )
        _write_labels(conn, chunk_results)
        done += len(chunk_results)
        log.info("Relevancy labeled %d / %d messages", done, total)

    return done


def run_relevancy(
    conn,
    cfg: dict[str, Any] | None = None,
    message_ids: list[str] | None = None,
    *,
    use_llm: bool = True,
    llm_all: bool = False,
) -> int:
    n_irrelevant, llm_queue = apply_keyword_labels(conn, cfg, message_ids, llm_all=llm_all)
    if not use_llm:
        if llm_queue:
            with conn.cursor() as cur:
                cur.executemany(
                    "UPDATE triage SET triage_label = %s WHERE message_id = %s AND triage_label IS NULL",
                    [("Needs Review", mid) for mid, _ in llm_queue],
                )
            conn.commit()
            log.info("LLM skipped: %d messages set to Needs Review", len(llm_queue))
        return n_irrelevant + len(llm_queue)
    return n_irrelevant + run_llm_relevancy(conn, llm_queue, cfg)
