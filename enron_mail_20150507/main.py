import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
root_str = str(ROOT)
if root_str not in sys.path:
    sys.path.insert(0, root_str)

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

# Keep RAG embedding startup fast (skip TensorFlow backend).
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from utils.database import (  # noqa: E402
    db_cursor,
    get_connection,
    health_check,
    pipeline_runs_summary,
    project_root,
    table_counts,
)
from observability.middleware import mlflow_api_middleware  # noqa: E402
from observability.context import merge_stage_metrics  # noqa: E402
from observability.tracker import get_tracker  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("api")

_tracker = get_tracker()
log.info(
    "MLflow tracking: enabled=%s experiment=%s",
    _tracker.is_enabled(),
    os.getenv("MLFLOW_EXPERIMENT", "ediscovery"),
)

app = FastAPI(
    title="E-Discovery Investigation Platform API",
    version="2.0.0",
)

API_METRICS = {}


@app.on_event("startup")
def _warmup_rag_on_startup():
    """Pre-load embedding model in background so /rag/query avoids a 30-90s cold start."""
    import threading

    def _load():
        try:
            rag_dir = str(ROOT / "rag")
            if rag_dir not in sys.path:
                sys.path.insert(0, rag_dir)
            from retriever import warmup_retriever  # type: ignore

            warmup_retriever()
        except Exception as exc:
            log.warning("RAG warmup skipped: %s", exc)

    thread = threading.Thread(target=_load, daemon=True, name="rag-warmup")
    thread.start()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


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
        route = request.scope.get("route")
        if route:
            path = route.path
        else:
            path = request.url.path
        key = f"{request.method} {path}"
        if key not in API_METRICS:
            API_METRICS[key] = {
                "count": 0,
                "total_sec": 0.0,
                "max_sec": 0.0,
                "errors": 0,
            }
        m = API_METRICS[key]
        m["count"] = m["count"] + 1
        m["total_sec"] = round(m["total_sec"] + elapsed, 4)
        if elapsed > m["max_sec"]:
            m["max_sec"] = elapsed
        if status_code >= 500:
            m["errors"] = m["errors"] + 1
        merge_stage_metrics({"route_latency_sec": elapsed})
        log.info("%s -> %s in %.3fs", key, status_code, elapsed)


def _error_payload(message, detail=None, path=""):
    result = {
        "status": "error",
        "message": message,
        "data": {},
        "metadata": {"path": path, "detail": detail},
        "metrics": {},
    }
    return result


@app.exception_handler(HTTPException)
async def _http_exception_handler(request: Request, exc: HTTPException):
    if isinstance(exc.detail, str):
        message = exc.detail
        detail = None
    else:
        message = "Request failed"
        detail = exc.detail
    content = _error_payload(
        message=message,
        detail=detail,
        path=request.url.path,
    )
    return JSONResponse(status_code=exc.status_code, content=content)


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


class HealthResponse(BaseModel):
    status: str
    database: Literal["connected", "disconnected"]
    pgvector: Literal["connected", "disconnected"]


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


class IngestRunRequest(BaseModel):
    run_id: str = Field(..., description="ingest_run_id from an ingest response")


class CaseIdRequest(BaseModel):
    case_id: str = Field(..., min_length=1)


class EvidenceLinksRequest(BaseModel):
    case_id: Optional[str] = None
    entity_id: Optional[str] = None
    event_id: Optional[str] = None
    min_confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    max_confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    page: int = Field(1, ge=1)
    page_size: int = Field(50, ge=1, le=200)


class EvidenceLinkEventsRequest(BaseModel):
    evidence_link_id: str = Field(..., min_length=1)


class TimelineRequest(BaseModel):
    case_id: str = Field(..., min_length=1)


class TriageQueueRequest(BaseModel):
    label: Optional[str] = None
    limit: int = Field(50, ge=1, le=500)
    order: str = Field("priority", description="priority or processed_at")


class TriageStatsUploadRequest(BaseModel):
    run_id: Optional[str] = Field(
        None,
        description="ingest_run_id from POST /ingest/email or /ingest/chat (data.ingest_run_id)",
    )
    ingest_run_id: Optional[str] = Field(
        None,
        description="Alias for run_id � same value returned when you upload data",
    )


class TriageMessageRequest(BaseModel):
    message_id: str = Field(..., min_length=1)


class AnomaliesRequest(BaseModel):
    min_messages: int = Field(5, ge=1, description="Min daily count for a volume spike")
    window_days: int = Field(30, ge=1, description="Recency window for new relationships")
    behavioral_min_messages: int = Field(20, ge=1, description="Min sent messages for behavioral check")


class RelationshipGraphRequest(BaseModel):
    min_thread_messages: int = Field(3, ge=1)
    max_nodes: int = Field(200, ge=1)


class GraphPyvisRequest(BaseModel):
    min_thread_messages: int = Field(3, ge=1)
    min_participants: int = Field(3, ge=3, description="Only threads with MORE THAN two participants")
    max_threads: int = Field(12, ge=1, le=50)
    write_html: bool = True


class ApiResponse(BaseModel):
    status: Literal["success", "error"] = "success"
    message: str = ""
    data: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    metrics: dict[str, Any] = {}


def _envelope(data, message="", metrics=None, metadata=None):
    if data is None:
        data = {}
    if metrics is None:
        metrics = {}
    if metadata is None:
        metadata = {}
    return ApiResponse(
        status="success",
        message=message,
        data=data,
        metadata=metadata,
        metrics=metrics,
    )


def build_health_response():
    """Return connectivity status only: database and pgvector connected or not."""
    hc = health_check()
    db_ok = hc.get("database") == "connected"
    pg_ok = db_ok and bool(hc.get("pgvector"))

    if db_ok and pg_ok:
        status = "ok"
    else:
        status = "unavailable"

    response = HealthResponse(
        status=status,
        database="connected" if db_ok else "disconnected",
        pgvector="connected" if pg_ok else "disconnected",
    )
    code = 200 if db_ok and pg_ok else 503
    return response, code


def _fetch_message_row(conn, message_id):
    with db_cursor(conn) as cur:
        cur.execute(
            "SELECT * FROM message_table WHERE message_id = %s LIMIT 1",
            (message_id,),
        )
        row = cur.fetchone()
        if row:
            return dict(row)
        try:
            msg_id_text = message_id.replace("MSG", "")
            cur.execute(
                """
                SELECT m.*, t.subject AS thread_subject
                FROM messages m
                LEFT JOIN threads t ON m.thread_id = t.thread_id
                WHERE m.source_message_id = %s OR CAST(m.message_id AS TEXT) = %s
                LIMIT 1
                """,
                (message_id, msg_id_text),
            )
            row = cur.fetchone()
            if row:
                return dict(row)
            return None
        except Exception:
            return None


def _format_message_table_row(row):
    """API-friendly view of a full message_table record."""
    out = {}
    for k, v in row.items():
        key_str = str(k)
        if key_str.startswith("_"):
            continue
        if v is None:
            out[k] = None
        else:
            out[k] = v

    from_val = row.get("from_email")
    to_val = row.get("to_email")
    subject_val = row.get("subject")
    date_val = row.get("date_utc")

    body = row.get("clean_body")
    if not body:
        body = row.get("thread_body")
    if not body:
        body = row.get("raw_body_combined")

    out["from"] = from_val
    out["to"] = to_val
    out["subject"] = subject_val
    out["date"] = date_val
    out["body"] = body
    return out


def _sender_search(conn, sender, limit=100):
    rag_path = str(ROOT / "rag")
    sys.path.insert(0, rag_path)
    from sender_search import search_by_sender  # type: ignore

    raw = search_by_sender(conn, sender, limit=limit)
    raw_messages = raw.get("messages")
    if raw_messages is None:
        raw_messages = []

    messages = []
    for item in raw_messages:
        formatted = _format_message_table_row(item)
        messages.append(formatted)

    result = {
        "sender": raw.get("sender"),
        "search_mode": raw.get("search_mode"),
        "messages": messages,
        "message_count": len(messages),
        "messages_searched": raw.get("messages_searched", 0),
    }
    return result


def _rag_search(req):
    rag_path = str(ROOT / "rag")
    sys.path.insert(0, rag_path)
    from retriever import answer_query  # type: ignore

    result = answer_query(req.query, top_k=req.top_k)
    return result


def _email_like_message(row):
    from_val = row.get("from_email")
    if not from_val:
        from_val = row.get("email_sender")
    if not from_val:
        from_val = row.get("sender_name")
    if not from_val:
        from_val = row.get("from")

    to_val = row.get("to_email")
    if not to_val:
        to_val = row.get("email_to")
    if not to_val:
        to_val = row.get("receiver_names")
    if not to_val:
        to_val = row.get("receiver_name")
    if not to_val:
        to_val = row.get("to")

    cc_val = row.get("cc")
    if not cc_val:
        cc_val = row.get("email_cc")

    subject_val = row.get("subject")
    if not subject_val:
        subject_val = row.get("email_subject")
    if not subject_val:
        subject_val = row.get("normalized_subject")

    date_raw = row.get("date_utc")
    if not date_raw:
        date_raw = row.get("email_date")
    if not date_raw:
        date_raw = row.get("date")
    date_val = str(date_raw or "")

    body = row.get("clean_body")
    if not body:
        body = row.get("body")
    if not body:
        body = row.get("body_raw")
    if not body:
        body = row.get("effective_body")
    if not body:
        body = ""

    result = {
        "message_id": row.get("message_id"),
        "thread_id": row.get("thread_id"),
        "from": from_val,
        "to": to_val,
        "cc": cc_val,
        "subject": subject_val,
        "date": date_val,
        "body": body,
        "folder": row.get("folder"),
        "triage_label": row.get("triage_label"),
        "priority_score": row.get("priority_score"),
    }
    return result
