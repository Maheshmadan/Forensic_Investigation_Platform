# Run server

API: http://127.0.0.1:8000/docs

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8000 --reload


## MLflow UI (local)
mlflow ui --backend-store-uri sqlite:///./mlflow.db



####3 FOR CREATING DATABASE
'''CREATE DATABASE forensic_data;'''
\c forensic_data
'''CREATE EXTENSION IF NOT EXISTS vector;'''


### Verify pgvector (required for RAG vector search):

```sql
SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';
```

```powershell
docker start pgvector-db
```

Set `.env` to `DB_PORT=5434` and the container's `POSTGRES_PASSWORD`. Then `python bootstrap.py --schema` and re-ingest.


## Docker

```powershell
docker compose up --build
```
MLflow UI: http://localhost:5000

## Local

Schema + optional seed CSVs + API:

```powershell
python bootstrap.py
```

Schema only:

```powershell
python bootstrap.py --schema
```

API only:

```powershell
python bootstrap.py --serve
```


Open http://127.0.0.1:5000

**Migrate old `mlruns/` data (optional, once):**

### powershell
mlflow migrate-filestore --file-store-uri file:./mlruns --database-uri sqlite:///./mlflow.db
```

