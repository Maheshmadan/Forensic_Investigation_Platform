# Enron RAG Evidence Chatbot

| File | Purpose |
|------|---------|
| `query.py` | PostgreSQL setup, CSV load, embeddings table, store vectors, phase 1/2 validation |
| `embedding.py` | Thread chunking (Rules A/B/C), local embeddings (`all-MiniLM-L6-v2`) |
| `retriever.py` | Query embedding, pgvector search, citations, JSON evidence response |
| `llm.py` | Optional local LLM answers from evidence only (Ollama) |

## Chunking (validated on data)

- **Rule A**: ≤2000 tokens and ≤10 messages → 1 chunk
- **Rule B**: larger threads → max 8 messages/chunk, overlap 2
- **Rule C**: single-message threads always embedded alone
- **Rejected**: merging unrelated small threads (~59% are single-message)

## Quick start

```powershell
cd C:\Users\Mahesh A Madan\Downloads\enron_mail_20150507\rag

python query.py --phase1
python embedding.py --analyze
python embedding.py              # load CSV + embed full corpus (long run)
python query.py --phase2         # retrieval quality tests

python retriever.py "who discussed trading losses" --no-llm --json
```

Data: `effective_body.csv` · DB: `127.0.0.1:5432` / `forensic_data` (via `database.py`)
