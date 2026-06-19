import json
import time
import uuid
from datetime import datetime, timezone

from fastapi import Header, HTTPException
from fastapi.responses import JSONResponse

from main import (
    API_METRICS,
    AnomaliesRequest,
    ApiResponse,
    CaseCreateRequest,
    CaseIdRequest,
    CaseUpdateRequest,
    ChatIngestRequest,
    EmailIngestRequest,
    EvidenceLinkEventsRequest,
    EvidenceLinksRequest,
    GraphPyvisRequest,
    IngestRunRequest,
    RagQueryRequest,
    RelationshipGraphRequest,
    SearchRequest,
    TimelineRequest,
    TriageMessageRequest,
    TriageQueueRequest,
    TriageStatsUploadRequest,
    _email_like_message,
    _envelope,
    _fetch_message_row,
    _rag_search,
    _sender_search,
    app,
    build_health_response,
    db_cursor,
    get_connection,
    log,
    pipeline_runs_summary,
    project_root,
    table_counts,
)
from timeline_reconstruction.extracting import get_all_cases, get_case_by_id, get_engine
from timeline_reconstruction.timeline_reconstruction import build_timeline_for_case


@app.get(
    "/health",
    tags=["Health"],
    responses={
        200: {"description": "Successful Response"},
        503: {"description": "Service Unavailable"},
    },
)
def health():
    response, status_code = build_health_response()
    return JSONResponse(status_code=status_code, content=response.model_dump())

@app.post("/stats", tags=["Health"])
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
        cnt = m.get("count", 0)
        if not cnt:
            cnt = 1
        api_summary[route] = {
            "count": int(m.get("count", 0)),
            "avg_sec": round(m.get("total_sec", 0.0) / cnt, 4),
            "max_sec": round(m.get("max_sec", 0.0), 4),
            "errors": int(m.get("errors", 0)),
        }

    records = {
        "ingested_messages": counts.get("messages", 0),
        "message_table": counts.get("message_table", 0),
        "participants": counts.get("participants", 0),
        "threads": counts.get("threads", 0),
        "triaged": counts.get("triage", 0),
        "entities": counts.get("entities", 0),
        "events": counts.get("events", 0),
        "embeddings": counts.get("embeddings", 0),
        "attachments": counts.get("attachment_table", 0),
    }

    return {
        "records": records,
        "database_counts": counts,
        "api_performance": api_summary,
        "pipeline_runs": pipeline_runs_summary(),
    }


@app.post("/ingest/email", response_model=ApiResponse, tags=["Ingest"])
def ingest_email(
    req: EmailIngestRequest,
    x_ingest_run_id: str = Header(None, alias="X-Ingest-Run-Id"),
):
    if not req.input_folder and not req.zip_path:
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
        from ingest.service import api_safe_stats

        raise HTTPException(
            status_code=422,
            detail={"message": "Pipeline failed", "stats": api_safe_stats(stats)},
        )

    row_count = stats.get("rows_normalized", stats.get("new_rows", 0))
    run_id = stats.get("ingest_run_id")
    return _envelope(
        data=stats,
        message=(
            f"Ingested email dump: {row_count} rows. "
            f"Save ingest_run_id={run_id} for POST /triage/stats/upload."
        ),
        metrics={
            "ingest_run_id": run_id,
            "rows_normalized": stats.get("rows_normalized"),
            "rows_upserted": stats.get("rows_upserted"),
            "new_rows": stats.get("new_rows"),
            "upload_message_count": stats.get("upload_message_count"),
            "latency_sec": round(time.time() - t0, 3),
        },
        metadata={
            "source": "email",
            "incremental": True,
            "ingest_run_id": run_id,
        },
    )


@app.post("/ingest/chat", response_model=ApiResponse, tags=["Ingest"])
def ingest_chat(
    req: ChatIngestRequest,
    x_ingest_run_id: str = Header(None, alias="X-Ingest-Run-Id"),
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

    run_id = stats.get("ingest_run_id")
    return _envelope(
        data=stats,
        message=(
            f"Ingested chat dump: {stats.get('new_rows', 0)} new rows. "
            f"Save ingest_run_id={run_id} for POST /triage/stats/upload."
        ),
        metrics={
            "ingest_run_id": run_id,
            "rows_normalized": stats.get("rows_normalized"),
            "rows_upserted": stats.get("rows_upserted"),
            "new_rows": stats.get("new_rows"),
            "upload_message_count": stats.get("upload_message_count"),
            "latency_sec": round(time.time() - t0, 3),
        },
        metadata={
            "source": "chat",
            "incremental": True,
            "ingest_run_id": run_id,
        },
    )


@app.post("/ingest/runs", response_model=ApiResponse, tags=["Ingest"])
def ingest_run_detail(req: IngestRunRequest):
    from ingest.runs import get_ingest_run_meta

    meta = get_ingest_run_meta(req.run_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"Ingest run not found: {req.run_id}")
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


@app.post("/cases/list", tags=["Cases"])
def list_cases():
    try:
        engine = get_engine()
        df = get_all_cases(engine)
        if df.empty:
            cases = []
        else:
            cases = df.to_dict(orient="records")
        return {"total": len(cases), "cases": cases}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/cases/detail", tags=["Cases"])
def get_case(req: CaseIdRequest):
    engine = get_engine()
    case = get_case_by_id(engine, req.case_id)
    if not case:
        raise HTTPException(status_code=404, detail="Case not found")

    result = {}
    for k, v in case.items():
        if v is not None:
            result[k] = str(v)
        else:
            result[k] = None
    return result


@app.post("/cases", tags=["Cases"])
def create_case(req: CaseCreateRequest):
    case_id = f"CASE{uuid.uuid4().hex[:6].upper()}"
    now = datetime.now(timezone.utc)
    conn = get_connection()
    try:
        with conn.cursor() as cur:
            keywords = req.allegation_keywords
            if keywords is None:
                keywords = []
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
                    json.dumps(keywords),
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


@app.post("/evidence-links", response_model=ApiResponse, tags=["Evidence"])
def list_evidence_links(req: EvidenceLinksRequest):
    t0 = time.time()
    offset = (req.page - 1) * req.page_size
    clauses = []
    params = []

    if req.case_id:
        clauses.append("case_id = %s")
        params.append(req.case_id)
    if req.entity_id:
        clauses.append("entity_id = %s")
        params.append(req.entity_id)
    if req.event_id:
        clauses.append("event_id = %s")
        params.append(req.event_id)
    if req.min_confidence is not None:
        clauses.append("relevance_score >= %s")
        params.append(req.min_confidence)
    if req.max_confidence is not None:
        clauses.append("relevance_score <= %s")
        params.append(req.max_confidence)

    if clauses:
        where = " WHERE " + " AND ".join(clauses)
    else:
        where = ""

    conn = get_connection()
    try:
        with db_cursor(conn) as cur:
            count_sql = f"SELECT COUNT(*) AS n FROM evidence_links{where}"
            cur.execute(count_sql, params)
            total = int(cur.fetchone()["n"])

            query_sql = f"""
                SELECT evidence_id, case_id, source_table, source_id, entity_id,
                       event_id, relevance_reason, relevance_score, created_at
                FROM evidence_links
                {where}
                ORDER BY created_at DESC NULLS LAST, evidence_id
                LIMIT %s OFFSET %s
            """
            query_params = params + [req.page_size, offset]
            cur.execute(query_sql, query_params)

            raw_rows = cur.fetchall()
            rows = []
            for r in raw_rows:
                rows.append(dict(r))
    finally:
        conn.close()

    items = []
    for r in rows:
        src_table = r.get("source_table") or ""
        source_message_id = None
        if "message" in src_table:
            source_message_id = r.get("source_id")
        if source_message_id is None:
            source_message_id = r.get("source_id")

        rel_type = r.get("relevance_reason")
        if not rel_type:
            if src_table:
                rel_type = src_table
            else:
                rel_type = "evidence"

        items.append({
            "evidence_link_id": r.get("evidence_id"),
            "case_id": r.get("case_id"),
            "source_message_id": source_message_id,
            "target_entity_id": r.get("entity_id"),
            "target_event_id": r.get("event_id"),
            "relationship_type": rel_type,
            "confidence": r.get("relevance_score"),
            "created_at": str(r.get("created_at") or ""),
        })

    return _envelope(
        data={"total": total, "page": req.page, "page_size": req.page_size, "items": items},
        message=f"Found {total} evidence links",
        metrics={"latency_sec": round(time.time() - t0, 3), "returned": len(items)},
    )


@app.post("/evidence-links/events", response_model=ApiResponse, tags=["Evidence"])
def events_by_evidence_link(req: EvidenceLinkEventsRequest):
    t0 = time.time()
    evidence_link_id = req.evidence_link_id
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

            event_ids = set()
            if link.get("event_id"):
                event_ids.add(link["event_id"])

            if link.get("source_id"):
                cur.execute(
                    """
                    SELECT DISTINCT event_id FROM evidence_links
                    WHERE source_id = %s AND event_id IS NOT NULL
                    """,
                    (link["source_id"],),
                )
                for r in cur.fetchall():
                    eid = r.get("event_id")
                    if eid:
                        event_ids.add(eid)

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
            raw_events = cur.fetchall()
            event_rows = []
            for r in raw_events:
                event_rows.append(dict(r))
    finally:
        conn.close()

    events_out = []
    for ev in event_rows:
        involved = []
        raw = ev.get("involved_entity_ids")
        if raw:
            try:
                if isinstance(raw, str):
                    involved = json.loads(raw)
                else:
                    involved = list(raw)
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


@app.post("/timeline", tags=["Timeline"])
def timeline(req: TimelineRequest):
    t0 = time.time()
    try:
        data = build_timeline_for_case(req.case_id)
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
    """RAG search: hybrid retrieval, message citations, and optional LLM answer (controlled by RAG_LLM_MODE in .env)."""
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


@app.post("/triage/queue", tags=["Triage"])
def triage_queue(req: TriageQueueRequest):
    conn = get_connection()
    try:
        sql = """
            SELECT message_id, thread_id, triage_label, priority_score,
                   keyword_score, cluster_id, is_cluster_representative,
                   is_duplicate, duplicate_count, processed_at
            FROM triage
            WHERE COALESCE(is_duplicate, FALSE) = FALSE
        """
        params = []
        if req.label:
            sql += " AND LOWER(triage_label) = LOWER(%s)"
            params.append(req.label)

        if req.order == "priority":
            sql += " ORDER BY priority_score DESC NULLS LAST"
        else:
            sql += " ORDER BY processed_at DESC NULLS LAST"

        sql += " LIMIT %s"
        params.append(req.limit)

        with db_cursor(conn) as cur:
            cur.execute(sql, params)
            raw_rows = cur.fetchall()
            rows = []
            for r in raw_rows:
                rows.append(dict(r))

        stats_sql = """
            SELECT triage_label, COUNT(*) AS cnt
            FROM triage WHERE COALESCE(is_duplicate, FALSE) = FALSE
            GROUP BY triage_label
        """
        with db_cursor(conn) as cur:
            cur.execute(stats_sql)
            label_stats = {}
            for r in cur.fetchall():
                label = r["triage_label"]
                if not label:
                    label = "unlabeled"
                label_stats[label] = r["cnt"]

        return {"stats": label_stats, "queue": rows, "total_returned": len(rows)}
    finally:
        conn.close()


@app.post("/triage/stats", response_model=ApiResponse, tags=["Triage"])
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


@app.post("/triage/stats/upload", response_model=ApiResponse, tags=["Triage"])
def triage_stats_upload(req: TriageStatsUploadRequest):
    """Statistics only for messages from one ingest upload (by ingest_run_id)."""
    t0 = time.time()
    from ingest.triage_stats import upload_triage_stats

    run_id = (req.ingest_run_id or req.run_id or "").strip()
    if not run_id:
        raise HTTPException(
            status_code=400,
            detail="Provide run_id or ingest_run_id from POST /ingest/email or /ingest/chat (field data.ingest_run_id).",
        )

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


@app.post("/triage/message", tags=["Triage"])
def triage_message(req: TriageMessageRequest):
    conn = get_connection()
    try:
        with db_cursor(conn) as cur:
            cur.execute("SELECT * FROM triage WHERE message_id = %s", (req.message_id,))
            triage = cur.fetchone()
        msg = _fetch_message_row(conn, req.message_id)
        if not msg and not triage:
            raise HTTPException(status_code=404, detail="Message not found")

        if msg:
            combined = dict(msg)
        else:
            combined = {}

        if triage:
            combined.update(dict(triage))

        return {"message": _email_like_message(combined)}
    finally:
        conn.close()


@app.post("/anomalies", response_model=ApiResponse, tags=["Analytics"])
def communication_anomalies(req: AnomaliesRequest):
    t0 = time.time()
    from nlp.anomaly import detect_communication_anomalies

    conn = get_connection()
    try:
        result = detect_communication_anomalies(
            conn,
            min_messages=req.min_messages,
            window_days=req.window_days,
            behavioral_min_messages=req.behavioral_min_messages,
        )
    finally:
        conn.close()

    summary = result.get("summary", {})
    metrics = {}
    for k, v in summary.items():
        metrics[k] = v
    metrics["latency_sec"] = round(time.time() - t0, 3)

    return _envelope(
        data=result,
        message="Communication anomalies detected",
        metrics=metrics,
        metadata={"source_table": result.get("source_table")},
    )


@app.post("/graph/relationships", tags=["Analytics"])
def relationship_graph(req: RelationshipGraphRequest):
    from nlp.graph_builder import build_relationship_graph

    conn = get_connection()
    try:
        return build_relationship_graph(conn, req.min_thread_messages, req.max_nodes)
    finally:
        conn.close()


@app.post("/graph/pyvis", response_model=ApiResponse, tags=["Analytics"])
def graph_pyvis(req: GraphPyvisRequest):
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
            min_thread_messages=req.min_thread_messages,
            min_participants=req.min_participants,
            max_threads=req.max_threads,
        )
        data = build_relationship_graph_data(conn, thread_ids)
        html_path = None
        if req.write_html:
            out = project_root() / "demo" / "graphs" / "api_relationships.html"
            html_path = render_pyvis_html(data, out)
    finally:
        conn.close()

    stats = data.get("stats", {})
    metrics = {}
    for k, v in stats.items():
        metrics[k] = v
    metrics["latency_sec"] = round(time.time() - t0, 3)

    return _envelope(
        data={
            "html_path": html_path,
            "nodes": data["nodes"],
            "edges": data["edges"],
            "thread_ids": data["thread_ids"],
        },
        message=f"Relationship graph over {stats.get('threads', 0)} threads",
        metrics=metrics,
        metadata={
            "min_participants": req.min_participants,
            "min_thread_messages": req.min_thread_messages,
            "min_edge_messages": stats.get("min_edge_messages", 2),
            "edge_metric": "message count (single-message edges excluded)",
        },
    )


__all__ = ["app"]
