from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from database import (  # noqa: E402
    db_cursor,
    get_connection,
    health_check,
    init_schema,
    pipeline_runs_summary,
    project_root,
    table_counts,
)
from timeline_reconstruction.extracting import get_all_cases, get_case_by_id, get_engine
from timeline_reconstruction.timeline_reconstruction import build_timeline_for_case
from observability.middleware import mlflow_api_middleware
from observability.tracing import merge_stage_metrics

from observability.logging_setup import configure_logging

configure_logging()
log = logging.getLogger("api")

from observability.mlflow_manager import _tracking_uri, get_manager  # noqa: E402

_mgr = get_manager()
log.info(
    "MLflow tracking: enabled=%s uri=%s experiment=%s",
    _mgr.is_enabled(),
    _tracking_uri(),
    os.getenv("MLFLOW_EXPERIMENT", "ediscovery"),
)

app = FastAPI(
    title="E-Discovery Investigation Platform API",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# simple in-process timing for /metrics (complements MLflow)
API_METRICS: dict[str, dict[str, float]] = {}


@app.middleware("http")
async def _observability_middleware(request, call_next):
    t0 = time.time()
    status_code = 500
    try:
        response = await mlflow_api_middleware(request, call_next)
        status_code = response.status_code
        return response
    finally:
        elapsed = round(time.time() - t0, 4)
        key = f"{request.method} {request.scope.get('route').path if request.scope.get('route') else request.url.path}"
        m = API_METRICS.setdefault(
            key, {"count": 0, "total_sec": 0.0, "max_sec": 0.0, "errors": 0}
        )
        m["count"] += 1
        m["total_sec"] = round(m["total_sec"] + elapsed, 4)
        m["max_sec"] = max(m["max_sec"], elapsed)
        if status_code >= 500:
            m["errors"] += 1
        merge_stage_metrics({"route_latency_sec": elapsed})
        log.info("%s -> %s in %.3fs", key, status_code, elapsed)


def _error_payload(message: str, *, detail: Any = None, path: str = "") -> dict[str, Any]:
    return {
        "status": "error",
        "message": message,
        "data": {},
        "metadata": {"path": path, "detail": detail},
        "metrics": {},
    }


@app.exception_handler(HTTPException)
async def _http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_payload(
            message=exc.detail if isinstance(exc.detail, str) else "Request failed",
            detail=exc.detail if not isinstance(exc.detail, str) else None,
            path=request.url.path,
        ),
    )


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content=_error_payload("Validation error", detail=exc.errors(), path=request.url.path),
    )


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception):
    log.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content=_error_payload("Internal server error", detail=str(exc), path=request.url.path),
    )



# schemas

class HealthResponse(BaseModel):
    status: str
    database: str
    pgvector: Optional[bool] = None
    pgvector_hint: Optional[str] = None
    counts: dict[str, int] = {}


class SearchRequest(BaseModel):
    sender: str = Field(
        ...,
        min_length=1,
        description="Sender display name or email address (partial match on message_table)",
    )
    top_k: int = Field(
        100,
        ge=1,
        le=500,
        description="Maximum number of message_table rows to return",
    )


class RagQueryRequest(BaseModel):
    query: str = Field(
        ...,
        min_length=1,
        description="Natural-language search query (retrieves embedding/text chunks)",
    )
    top_k: int = Field(
        10,
        ge=1,
        le=50,
        description="Maximum number of retrieved chunks to return",
    )


class CaseCreateRequest(BaseModel):
    case_name: str
    case_category: Optional[str] = None
    description: Optional[str] = None
    allegation_keywords: Optional[list[str]] = None
    date_range_start: Optional[str] = None
    date_range_end: Optional[str] = None
    status: str = "Active"


class CaseUpdateRequest(BaseModel):
    case_name: Optional[str] = None
    description: Optional[str] = None
    status: Optional[str] = None
    allegation_keywords: Optional[list[str]] = None


class EmailIngestRequest(BaseModel):
    input_folder: Optional[str] = Field(
        None,
        description="Path to email data (inbox/sent layout or flat folder with files 1., 2., ...)",
    )
    zip_path: Optional[str] = Field(None, description="Path to a zip archive of email data")
    limit: Optional[int] = Field(None, description="Cap normalized rows upserted (testing)")
    run_id: Optional[str] = Field(
        None,
        description="Shared ingest run UUID; reuse across /ingest/email and /ingest/chat",
    )


class ChatIngestRequest(BaseModel):
    csv_path: Optional[str] = Field(None, description="Path to a chat CSV (defaults to bundled chats.csv)")
    run_id: Optional[str] = Field(
        None,
        description="Shared ingest run UUID; must match a prior /ingest/email run to combine stats",
    )


class ApiResponse(BaseModel):
    status: Literal["success", "error"] = "success"
    message: str = ""
    data: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    metrics: dict[str, Any] = {}


def _envelope(data: dict, message: str = "", *, metrics: dict | None = None,
              metadata: dict | None = None) -> ApiResponse:
    return ApiResponse(
        status="success",
        message=message,
        data=data or {},
        metadata=metadata or {},
        metrics=metrics or {},
    )


# helpers

def _fetch_message_row(conn, message_id: str) -> dict | None:
    with db_cursor(conn) as cur:
        cur.execute(
            "SELECT * FROM message_table WHERE message_id = %s LIMIT 1",
            (message_id,),
        )
        row = cur.fetchone()
        if row:
            return dict(row)
        try:
            cur.execute(
                """
                SELECT m.*, t.subject AS thread_subject
                FROM messages m
                LEFT JOIN threads t ON m.thread_id = t.thread_id
                WHERE m.source_message_id = %s OR CAST(m.message_id AS TEXT) = %s
                LIMIT 1
                """,
                (message_id, message_id.replace("MSG", "")),
            )
            row = cur.fetchone()
            return dict(row) if row else None
        except Exception:
            return None


def _format_message_table_row(row: dict) -> dict[str, Any]:
    """API-friendly view of a full message_table record."""
    out = {k: (None if v is None else v) for k, v in row.items() if not str(k).startswith("_")}
    out.update(
        {
            "from": row.get("from_email"),
            "to": row.get("to_email"),
            "subject": row.get("subject"),
            "date": row.get("date_utc"),
            "body": row.get("clean_body") or row.get("thread_body") or row.get("raw_body_combined"),
        }
    )
    return out


def _sender_search(conn, sender: str, *, limit: int) -> dict[str, Any]:
    import sys

    sys.path.insert(0, str(ROOT / "rag"))
    from sender_search import search_by_sender  # type: ignore

    raw = search_by_sender(conn, sender, limit=limit)
    messages = [_format_message_table_row(r) for r in raw.get("messages") or []]
    return {
        "sender": raw.get("sender"),
        "search_mode": raw.get("search_mode"),
        "messages": messages,
        "message_count": len(messages),
        "messages_searched": raw.get("messages_searched", 0),
    }


def _rag_search(req: RagQueryRequest) -> dict[str, Any]:
    import sys

    sys.path.insert(0, str(ROOT / "rag"))
    from retriever import retrieve_chunks  # type: ignore

    return retrieve_chunks(req.query, top_k=req.top_k)


def _email_like_message(row: dict) -> dict:
    return {
        "message_id": row.get("message_id"),
        "thread_id": row.get("thread_id"),
        "from": row.get("from_email") or row.get("email_sender") or row.get("sender_name") or row.get("from"),
        "to": row.get("to_email") or row.get("email_to") or row.get("receiver_names") or row.get("receiver_name") or row.get("to"),
        "cc": row.get("cc") or row.get("email_cc"),
        "subject": row.get("subject") or row.get("email_subject") or row.get("normalized_subject"),
        "date": str(row.get("date_utc") or row.get("email_date") or row.get("date") or ""),
        "body": row.get("clean_body") or row.get("body") or row.get("body_raw") or row.get("effective_body") or "",
        "folder": row.get("folder"),
        "triage_label": row.get("triage_label"),
        "priority_score": row.get("priority_score"),
    }


# routes

@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health():
    hc = health_check()
    if hc.get("database") != "connected":
        raise HTTPException(status_code=503, detail=hc)
    try:
        counts = table_counts()
    except Exception:
        counts = {}
    return HealthResponse(
        status="ok",
        database="connected",
        pgvector=hc.get("pgvector"),
        pgvector_hint=hc.get("pgvector_hint"),
        counts=counts,
    )


@app.get("/stats", tags=["Health"])
def stats():
    start = time.time()
    counts = table_counts()
    elapsed = round(time.time() - start, 3)
    return {"counts": counts, "query_latency_sec": elapsed}


@app.get("/metrics", tags=["Health"])
def metrics():
    try:
        counts = table_counts()
    except Exception:
        counts = {}

    api_summary = {}
    for route, m in API_METRICS.items():
        cnt = m.get("count", 0) or 1
        api_summary[route] = {
            "count": int(m.get("count", 0)),
            "avg_sec": round(m.get("total_sec", 0.0) / cnt, 4),
            "max_sec": round(m.get("max_sec", 0.0), 4),
            "errors": int(m.get("errors", 0)),
        }

    return {
        "records": {
            "ingested_messages": counts.get("messages", 0),
            "message_table": counts.get("message_table", 0),
            "participants": counts.get("participants", 0),
            "threads": counts.get("threads", 0),
            "triaged": counts.get("triage", 0),
            "entities": counts.get("entities", 0),
            "events": counts.get("events", 0),
            "embeddings": counts.get("embeddings", 0),
            "attachments": counts.get("attachment_table", 0),
        },
        "database_counts": counts,
        "api_performance": api_summary,
        "pipeline_runs": pipeline_runs_summary(),
    }


@app.post("/ingest/email", response_model=ApiResponse, tags=["Ingest"])
def ingest_email(
    req: EmailIngestRequest,
    x_ingest_run_id: Optional[str] = Header(None, alias="X-Ingest-Run-Id"),
):
    if not (req.input_folder or req.zip_path):
        raise HTTPException(status_code=400, detail="Provide input_folder or zip_path")
    t0 = time.time()
    try:
        from ingest.runs import resolve_run_id
        from ingest.service import ingest_email as _ingest_email

        run_id = resolve_run_id(req.run_id, x_ingest_run_id)
        stats = _ingest_email(
            input_folder=req.input_folder,
            zip_path=req.zip_path,
            limit=req.limit,
            run_id=run_id,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        log.exception("Email ingestion failed")
        raise HTTPException(status_code=500, detail=str(e))
    if not stats.get("success", True):
        from ingest.serialize import api_safe_stats

        raise HTTPException(
            status_code=422,
            detail={"message": "Pipeline failed", "stats": api_safe_stats(stats)},
        )
    return _envelope(
        data=stats,
        message=f"Ingested email dump: {stats.get('rows_normalized', stats.get('new_rows', 0))} rows",
        metrics={
            "rows_normalized": stats.get("rows_normalized"),
            "rows_upserted": stats.get("rows_upserted"),
            "new_rows": stats.get("new_rows"),
            "latency_sec": round(time.time() - t0, 3),
        },
        metadata={
            "source": "email",
            "incremental": True,
            "ingest_run_id": stats.get("ingest_run_id"),
        },
    )


@app.post("/ingest/chat", response_model=ApiResponse, tags=["Ingest"])
def ingest_chat(
    req: ChatIngestRequest,
    x_ingest_run_id: Optional[str] = Header(None, alias="X-Ingest-Run-Id"),
):
    t0 = time.time()
    try:
        from ingest.runs import resolve_run_id
        from ingest.service import ingest_chat as _ingest_chat

        run_id = resolve_run_id(req.run_id, x_ingest_run_id)
        stats = _ingest_chat(csv_path=req.csv_path, run_id=run_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        log.exception("Chat ingestion failed")
        raise HTTPException(status_code=500, detail=str(e))
    return _envelope(
        data=stats,
        message=f"Ingested chat dump: {stats.get('new_rows', 0)} new rows",
        metrics={
            "rows_normalized": stats.get("rows_normalized"),
            "rows_upserted": stats.get("rows_upserted"),
            "new_rows": stats.get("new_rows"),
            "latency_sec": round(time.time() - t0, 3),
        },
        metadata={
            "source": "chat",
            "incremental": True,
            "ingest_run_id": stats.get("ingest_run_id"),
        },
    )


@app.get("/ingest/runs/{run_id}", response_model=ApiResponse, tags=["Ingest"])
def ingest_run_detail(run_id: str):
    from ingest.runs import get_ingest_run_meta

    meta = get_ingest_run_meta(run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Ingest run not found: {run_id}")
    return _envelope(data=meta, message="Ingest run metadata")


@app.post("/search", tags=["Search"])
def search(req: SearchRequest):
    """Sender search: returns full rows from message_table (by sender name or email)."""
    t0 = time.time()
    sender_text = req.sender.strip()
    conn = get_connection()
    try:
        result = _sender_search(conn, sender_text, limit=req.top_k)
        result["latency_sec"] = round(time.time() - t0, 3)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        log.exception("Search failed")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        conn.close()


@app.get("/cases", tags=["Cases"])
def list_cases():
    try:
        engine = get_engine()
        df = get_all_cases(engine)
        cases = df.to_dict(orient="records") if not df.empty else []
        return {"total": len(cases), "cases": cases}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/cases/{case_id}", tags=["Cases"])
def get_case(case_id: str):
    engine = get_engine()
    case = get_case_by_id(engine, case_id)
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")
    return {k: (str(v) if v is not None else None) for k, v in case.items()}


@app.post("/cases", tags=["Cases"])
def create_case(req: CaseCreateRequest):
    case_id = f"CASE{uuid.uuid4().hex[:6].upper()}"
    now = datetime.now(timezone.utc)
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO cases (
                    case_id, case_name, case_category, description, status,
                    allegation_keywords, date_range_start, date_range_end,
                    created_by, created_at, updated_at
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                """,
                (
                    case_id,
                    req.case_name,
                    req.case_category,
                    req.description,
                    req.status,
                    json.dumps(req.allegation_keywords or []),
                    req.date_range_start,
                    req.date_range_end,
                    "api",
                    now,
                    now,
                ),
            )
        conn.commit()
        return {"case_id": case_id, "case_name": req.case_name, "status": req.status}
    finally:
        conn.close()


@app.put("/cases/{case_id}", tags=["Cases"])
def update_case(case_id: str, req: CaseUpdateRequest):
    raise HTTPException(
        status_code=403,
        detail="Append-only policy: existing case records cannot be modified. Create a new case via POST /cases.",
    )

@app.get("/evidence-links", response_model=ApiResponse, tags=["Evidence"])
def list_evidence_links(
    case_id: Optional[str] = Query(None),
    entity_id: Optional[str] = Query(None),
    event_id: Optional[str] = Query(None),
    min_confidence: Optional[float] = Query(None, ge=0.0, le=1.0),
    max_confidence: Optional[float] = Query(None, ge=0.0, le=1.0),
    page: int = Query(1, ge=1),
    page_size: int = Query(50, ge=1, le=200),
):
    t0 = time.time()
    offset = (page - 1) * page_size
    clauses: list[str] = []
    params: list[Any] = []

    if case_id:
        clauses.append("case_id = %s")
        params.append(case_id)
    if entity_id:
        clauses.append("entity_id = %s")
        params.append(entity_id)
    if event_id:
        clauses.append("event_id = %s")
        params.append(event_id)
    if min_confidence is not None:
        clauses.append("relevance_score >= %s")
        params.append(min_confidence)
    if max_confidence is not None:
        clauses.append("relevance_score <= %s")
        params.append(max_confidence)

    where = (" WHERE " + " AND ".join(clauses)) if clauses else ""
    conn = get_connection()
    try:
        with db_cursor(conn) as cur:
            cur.execute(f"SELECT COUNT(*) AS n FROM evidence_links{where}", params)
            total = int(cur.fetchone()["n"])
            cur.execute(
                f"""
                SELECT evidence_id, case_id, source_table, source_id, entity_id,
                       event_id, relevance_reason, relevance_score, created_at
                FROM evidence_links
                {where}
                ORDER BY created_at DESC NULLS LAST, evidence_id
                LIMIT %s OFFSET %s
                """,
                params + [page_size, offset],
            )
            rows = [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()

    items = []
    for r in rows:
        src_table = r.get("source_table") or ""
        source_message_id = r.get("source_id") if "message" in src_table else None
        items.append({
            "evidence_link_id": r.get("evidence_id"),
            "case_id": r.get("case_id"),
            "source_message_id": source_message_id or r.get("source_id"),
            "target_entity_id": r.get("entity_id"),
            "target_event_id": r.get("event_id"),
            "relationship_type": r.get("relevance_reason") or src_table or "evidence",
            "confidence": r.get("relevance_score"),
            "created_at": str(r.get("created_at") or ""),
        })

    return _envelope(
        data={"total": total, "page": page, "page_size": page_size, "items": items},
        message=f"Found {total} evidence links",
        metrics={"latency_sec": round(time.time() - t0, 3), "returned": len(items)},
    )


@app.get("/evidence-links/{evidence_link_id}/events", response_model=ApiResponse, tags=["Evidence"])
def events_by_evidence_link(evidence_link_id: str):
    t0 = time.time()
    conn = get_connection()
    try:
        with db_cursor(conn) as cur:
            cur.execute(
                """
                SELECT evidence_id, case_id, event_id, source_id, entity_id, relevance_score
                FROM evidence_links WHERE evidence_id = %s
                """,
                (evidence_link_id,),
            )
            link = cur.fetchone()
            if not link:
                raise HTTPException(status_code=404, detail="Evidence link not found")
            link = dict(link)

            event_ids = {link["event_id"]} if link.get("event_id") else set()
            if link.get("source_id"):
                cur.execute(
                    """
                    SELECT DISTINCT event_id FROM evidence_links
                    WHERE source_id = %s AND event_id IS NOT NULL
                    """,
                    (link["source_id"],),
                )
                event_ids.update(r["event_id"] for r in cur.fetchall() if r.get("event_id"))

            if not event_ids:
                return _envelope(
                    data={"evidence_link_id": evidence_link_id, "events": []},
                    message="No linked events for this evidence link",
                    metrics={"latency_sec": round(time.time() - t0, 3)},
                )

            cur.execute(
                """
                SELECT event_id, event_type, timestamp, summary, confidence,
                       source_id, involved_entity_ids, involved_participants
                FROM events
                WHERE event_id = ANY(%s)
                ORDER BY timestamp ASC NULLS LAST
                """,
                (list(event_ids),),
            )
            event_rows = [dict(r) for r in cur.fetchall()]
    finally:
        conn.close()

    events_out = []
    for ev in event_rows:
        involved: list[str] = []
        raw = ev.get("involved_entity_ids")
        if raw:
            try:
                involved = json.loads(raw) if isinstance(raw, str) else list(raw)
            except Exception:
                involved = [str(raw)]
        events_out.append({
            "event_id": ev.get("event_id"),
            "event_type": ev.get("event_type"),
            "event_timestamp": str(ev.get("timestamp") or ""),
            "event_summary": ev.get("summary"),
            "involved_entities": involved,
            "source_message_id": ev.get("source_id") or link.get("source_id"),
            "confidence_score": ev.get("confidence"),
        })

    return _envelope(
        data={"evidence_link_id": evidence_link_id, "events": events_out},
        message=f"Found {len(events_out)} linked event(s)",
        metrics={"latency_sec": round(time.time() - t0, 3)},
    )

@app.get("/timeline/{case_id}", tags=["Timeline"])
def timeline(case_id: str):
    t0 = time.time()
    try:
        data = build_timeline_for_case(case_id)
        data["elapsed_seconds"] = round(time.time() - t0, 3)
        data["generated_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        return data
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        log.exception("Timeline error")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rag/query", tags=["RAG"])
def rag_query(req: RagQueryRequest):
    """RAG search: hybrid retrieval over embeddings. Returns retrieved chunks for the query."""
    t0 = time.time()
    try:
        result = _rag_search(req)
        result["latency_sec"] = round(time.time() - t0, 3)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        log.exception("RAG query failed")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/triage/queue", tags=["Triage"])
def triage_queue(
    label: Optional[str] = None,
    limit: int = 50,
    order: str = "priority",
):
    conn = get_connection()
    try:
        sql = """
            SELECT message_id, thread_id, triage_label, priority_score,
                   keyword_score, cluster_id, is_cluster_representative,
                   is_duplicate, duplicate_count, processed_at
            FROM triage
            WHERE COALESCE(is_duplicate, FALSE) = FALSE
        """
        params: list[Any] = []
        if label:
            sql += " AND LOWER(triage_label) = LOWER(%s)"
            params.append(label)
        if order == "priority":
            sql += " ORDER BY priority_score DESC NULLS LAST"
        else:
            sql += " ORDER BY processed_at DESC NULLS LAST"
        sql += " LIMIT %s"
        params.append(limit)

        with db_cursor(conn) as cur:
            cur.execute(sql, params)
            rows = [dict(r) for r in cur.fetchall()]

        stats_sql = """
            SELECT triage_label, COUNT(*) AS cnt
            FROM triage WHERE COALESCE(is_duplicate, FALSE) = FALSE
            GROUP BY triage_label
        """
        with db_cursor(conn) as cur:
            cur.execute(stats_sql)
            label_stats = {r["triage_label"] or "unlabeled": r["cnt"] for r in cur.fetchall()}

        return {"stats": label_stats, "queue": rows, "total_returned": len(rows)}
    finally:
        conn.close()


@app.get("/triage/stats", response_model=ApiResponse, tags=["Triage"])
def triage_stats_global():
    """Statistics over the full triage corpus (~all ingested mail)."""
    t0 = time.time()
    from ingest.triage_stats import global_triage_stats

    data = global_triage_stats()
    total = data.get("total_messages", 0)
    return _envelope(
        data=data,
        message=f"Global triage stats over {total} messages",
        metrics={"latency_sec": round(time.time() - t0, 3)},
        metadata={"scope": "global"},
    )


@app.get("/triage/stats/upload", response_model=ApiResponse, tags=["Triage"])
def triage_stats_upload(
    run_id: str = Query(..., description="ingest_run_id from POST /ingest/email or /ingest/chat response"),
):
    """Statistics only for messages from one ingest upload (by ingest_run_id)."""
    t0 = time.time()
    from ingest.triage_stats import upload_triage_stats

    data = upload_triage_stats(run_id)
    if not data.get("found", True):
        raise HTTPException(
            status_code=404,
            detail=f"No ingest run found for run_id={run_id}. Use ingest_run_id from the ingest response.",
        )
    total = data.get("triage_rows_for_upload", data.get("total_messages", 0))
    return _envelope(
        data=data,
        message=f"Upload triage stats: {total} triage rows for {data.get('upload_message_ids', 0)} uploaded messages",
        metrics={"latency_sec": round(time.time() - t0, 3)},
        metadata={"scope": "upload", "ingest_run_id": run_id},
    )


@app.get("/triage/message/{message_id}", tags=["Triage"])
def triage_message(message_id: str):
    conn = get_connection()
    try:
        with db_cursor(conn) as cur:
            cur.execute("SELECT * FROM triage WHERE message_id = %s", (message_id,))
            triage = cur.fetchone()
        msg = _fetch_message_row(conn, message_id)
        if not msg and not triage:
            raise HTTPException(status_code=404, detail="Message not found")
        combined = dict(msg or {})
        if triage:
            combined.update(dict(triage))
        return {"message": _email_like_message(combined)}
    finally:
        conn.close()


@app.get("/anomalies", response_model=ApiResponse, tags=["Analytics"])
def communication_anomalies(
    min_messages: int = Query(5, ge=1, description="Min daily count for a volume spike"),
    window_days: int = Query(30, ge=1, description="Recency window for new relationships"),
    behavioral_min_messages: int = Query(20, ge=1, description="Min sent messages for behavioral check"),
):
    t0 = time.time()
    from nlp.anomaly import detect_communication_anomalies

    conn = get_connection()
    try:
        result = detect_communication_anomalies(
            conn,
            min_messages=min_messages,
            window_days=window_days,
            behavioral_min_messages=behavioral_min_messages,
        )
    finally:
        conn.close()
    return _envelope(
        data=result,
        message="Communication anomalies detected",
        metrics={**result.get("summary", {}), "latency_sec": round(time.time() - t0, 3)},
        metadata={"source_table": result.get("source_table")},
    )


@app.get("/graph/relationships", tags=["Analytics"])
def relationship_graph(min_thread_messages: int = 3, max_nodes: int = 200):
    from nlp.graph_builder import build_relationship_graph

    conn = get_connection()
    try:
        return build_relationship_graph(conn, min_thread_messages, max_nodes)
    finally:
        conn.close()


@app.get("/graph/pyvis", response_model=ApiResponse, tags=["Analytics"])
def graph_pyvis(
    min_thread_messages: int = Query(3, ge=1),
    min_participants: int = Query(3, ge=3, description="Only threads with MORE THAN two participants"),
    max_threads: int = Query(12, ge=1, le=50),
    write_html: bool = Query(True),
):
    t0 = time.time()
    from nlp.pyvis_graph import (
        build_relationship_graph_data,
        render_pyvis_html,
        select_thread_ids,
    )

    conn = get_connection()
    try:
        thread_ids = select_thread_ids(
            conn,
            min_thread_messages=min_thread_messages,
            min_participants=min_participants,
            max_threads=max_threads,
        )
        data = build_relationship_graph_data(conn, thread_ids)
        html_path = None
        if write_html:
            out = project_root() / "demo" / "graphs" / "api_relationships.html"
            html_path = render_pyvis_html(data, out)
    finally:
        conn.close()

    return _envelope(
        data={
            "html_path": html_path,
            "nodes": data["nodes"],
            "edges": data["edges"],
            "thread_ids": data["thread_ids"],
        },
        message=f"Relationship graph over {data['stats'].get('threads', 0)} threads",
        metrics={**data.get("stats", {}), "latency_sec": round(time.time() - t0, 3)},
        metadata={
            "min_participants": min_participants,
            "min_thread_messages": min_thread_messages,
            "edge_metric": "relationship_strength (message count)",
        },
    )


__all__ = ["app"]
