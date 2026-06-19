# Run server

API: http://127.0.0.1:8000/docs

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8000 --reload


## MLflow UI (local)

```powershell
cd enron_mail_20150507
mlflow ui --backend-store-uri sqlite:///./mlflow.db --port 5001
```

Open http://127.0.0.1:5001 and select experiment **ediscovery**.

Run this from the app folder (`enron_mail_20150507`), not the repo root.



####3 FOR CREATING DATABASE
'''CREATE DATABASE forensic_data;'''
\c forensic_data
'''CREATE EXTENSION IF NOT EXISTS vector;'''


### Install pgvector on Windows PostgreSQL 18 (required for RAG vector search)

PostgreSQL 18 on Windows does not ship with pgvector. Install the prebuilt extension once:

```powershell
# Open PowerShell as Administrator, then:
cd "C:\Users\Mahesh A Madan\OneDrive - Lumiz Management Consultants Limited\Desktop\boss\enron_mail_20150507\enron_mail_20150507"
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\tools\install_pgvector_pg18.ps1
```

The script downloads pgvector v0.8.2 for PG18, copies files into `C:\Program Files\PostgreSQL\18`, restarts the service, and runs `CREATE EXTENSION vector` on `forensic_data`.

Verify:

```sql
SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';
```

Or `GET http://127.0.0.1:8000/health` should show `"pgvector": true`.

All modules use one database: `forensic_data` on `127.0.0.1:5432` via `.env` and `utils/database.py`.


## Docker

```powershell
docker compose up --build
```
MLflow UI: http://localhost:5000

## Local

Schema + optional seed CSVs + API:

```powershell
python utils/bootstrap.py
```

Schema only:

```powershell
python utils/bootstrap.py --schema
```

API only:

```powershell
python utils/bootstrap.py --serve
```


Open http://127.0.0.1:5001

**Migrate old `mlruns/` data (optional, once):**

```powershell
mlflow migrate-filestore --file-store-uri file:./mlruns --database-uri sqlite:///./mlflow.db
```

