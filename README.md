# E-Discovery Investigation Platform

A lightweight forensic investigation and e-discovery platform for exploring email and chat corpora, performing entity/event extraction, triage, timeline reconstruction, and hybrid RAG (retrieval-augmented generation) search over ingested messages.

This repository contains an application focused on the Enron email dataset with tools to ingest, analyze, and visualize communication evidence for investigations.

## Stack
- Language(s): Python (primary)
- Framework / runtime: FastAPI + Uvicorn
- Notable libraries: SQLAlchemy/psycopg/batch DB access, MLflow (tracking), pgvector for RAG embeddings, common NLP tooling (spaCy / scikit-learn style utilities)

## Quickstart (local)
Run from the application folder `enron_mail_20150507` (many scripts assume the working directory is that folder):

```bash
cd enron_mail_20150507
python -m venv venv
# Linux / macOS
source venv/bin/activate
# Windows PowerShell
# venv\Scripts\Activate
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8000 --reload
```

Open the API docs at: http://127.0.0.1:8000/docs

Optional: run MLflow UI for experiment tracking (from the same folder):

```bash
mlflow ui --backend-store-uri sqlite:///./mlflow.db --port 5001
# then open http://127.0.0.1:5001 and select experiment "ediscovery"
```

Docker (from repository/app folder):

```bash
docker compose up --build
```

Database notes
- The application expects a PostgreSQL database named `forensic_data` on `127.0.0.1:5432` by default (see `.env` and `utils/database.py`).
- pgvector extension is required for RAG/vector search. See `enron_mail_20150507/RUN_SERVER.md` for Windows installation script and verification steps.

## Structure
```
enron_mail_20150507/
  main.py                 # App initialization, models and helper functions
  server.py               # API routes (FastAPI) and request handlers
  requirements.txt        # Python dependencies
  RUN_SERVER.md           # Run and deployment notes (local, Docker, MLflow)
  data_extraction/        # scripts to extract and normalize message data
  ingest/                 # ingestion pipeline (email/chat ingestion, runs)
  entity_and_event_extraction/ # NER, event extraction tooling
  nlp/                    # analysis modules, anomaly detection, graph builders
  rag/                    # retriever/embedding code for RAG searches
  timeline_reconstruction/ # build evidence timelines for cases
  triage/                 # triage and labeling pipeline
  utils/                  # database bootstrap, helpers, migration utilities
  observability/          # telemetry and mlflow middleware
```

How it fits together: messages are ingested (ingest/) into a Postgres `forensic_data` schema; NLP modules extract entities/events and create evidence links; the FastAPI app (server.py) exposes ingest endpoints, search, RAG queries and analytics endpoints. RAG uses pgvector-backed embeddings and an embedding warmup on startup to avoid cold starts.

## Usage examples
- Ingest an email dump: POST /ingest/email (see `server.py` and `ingest/service.py` for parameters)
- Run a sender search: POST /search with JSON {"sender":"kenneth lay"}
- Run a RAG query: POST /rag/query with JSON {"query":"who discussed stock options"}

## Maintainer
- Mahesh A. Madan (GitHub: @Maheshmadan)

---

If you'd like a different project title, or a more detailed README (architecture diagram, environment variables listing, or contribution guidelines), tell me which sections to expand and I will update the README.