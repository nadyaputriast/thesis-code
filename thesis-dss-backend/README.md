# Bank Marketing Strategy DSS — Backend

FastAPI backend for the academic bank marketing strategy decision support
system. It authenticates users with JWTs, accepts transaction data, runs the
customer segmentation and decision-analysis pipeline, and provides exports
and company-scoped analysis history.

The algorithms and default decision data implement the research described in
the repository's [thesis proposal](../Proposal%20TA_Putu%20Nadya%20Putri%20Astina%20%28each%20chapter%29.pdf).
This is a proof of concept using simulated public transaction data and
literature-synthesized decision inputs, not a production banking service.

## What the backend does

The analysis workflow is:

1. Parse a CSV or Excel (`.csv`, `.xlsx`, or `.xls`) transaction file up to
   50 MB and map its customer, date, and amount columns. An optional
   transaction ID column can be used for deduplication.
2. Clean and aggregate transactions per customer, derive RFM and LRFM
   features, cap outliers, and normalize the feature sets.
3. Run K-Means++ for both feature representations, select cluster counts using
   the elbow method, and compare the results by silhouette score.
4. Calculate hierarchical Fuzzy AHP weights using the configured pairwise
   comparison matrices and Modified Fuzzy LLSM optimization.
5. Rank six marketing strategies for each customer cluster with the modified
   VIKOR method.
6. Evaluate ranking robustness over 121 sensitivity scenarios and provide
   Excel/JSON exports or save aggregate results to company history.

The default criteria, comparison matrices, strategy alternatives, decision
matrix, and target profiles are maintained in
[`app/db/metadata_repo.py`](app/db/metadata_repo.py). The current algorithmic
implementation is under `app/core/`; request handling and orchestration are
under `app/api/` and `app/services/`.

Clustering requires at least 10 customers to remain after preprocessing.

## Requirements

- Python 3.11 or later (the project has been used with Python 3.12)
- pip

Install the pinned dependencies from [`requirements.txt`](requirements.txt).
Run the tests with [`requirements-dev.txt`](requirements-dev.txt) instead, which
adds `pytest` and the HTTP test client (the production image does not ship them).
SQLite is provided by Python's standard library.

## Local setup

From the repository root:

```powershell
cd thesis-dss-backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

For macOS/Linux, activate the environment with:

```bash
source .venv/bin/activate
cp .env.example .env
```

Set `JWT_SECRET_KEY` in `.env` before starting the server. Generate a local
secret with:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Do not commit the generated secret. Production configuration requires a
random secret of at least 32 characters and HTTPS frontend origins.

### Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_NAME` | `thesis-dss-backend` | Application name shown by the health endpoint and API documentation |
| `APP_VERSION` | `0.1.0` | Application version |
| `ENVIRONMENT` | `development` | One of `development`, `staging`, or `production` |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed frontend origins |
| `SESSION_TIMEOUT_MINUTES` | `30` | Inactivity lifetime of an in-memory analysis session |
| `JWT_SECRET_KEY` | Required | Secret used to sign access tokens |
| `JWT_EXPIRE_HOURS` | `24` | Access-token lifetime |
| `DATABASE_URL` | Empty (SQLite); required in production | PostgreSQL/Supabase connection string |
| `ANALYSIS_DB_PATH` | `analysis_history.db` in the current working directory | SQLite analysis-history database path |

In production, startup rejects development-looking CORS origins and requires
at least one HTTPS origin. Configure origins for the actual frontend
deployment.

## Database

Without `DATABASE_URL` the API uses a local SQLite file and creates its tables
at startup. With `DATABASE_URL` it uses PostgreSQL (Supabase), and the tables
come from the SQL migrations in `../supabase/migrations/`.

From the repository root:

```bash
npx supabase login
npx supabase link --project-ref <project-ref>
npx supabase db push --dry-run   # preview
npx supabase db push             # apply
```

Never edit a migration that has already been applied. Add a new one with
`npx supabase migration new <name>`.

The Postgres integration test is opt-in and **wipes the target tables**; point
it only at a disposable database with the migrations applied:

```bash
TEST_DATABASE_URL=postgresql://... python -m pytest tests/test_postgres.py
```

## Run the API

Run from `thesis-dss-backend/`:

```bash
uvicorn app.main:app --reload
```

The default server URL is `http://localhost:8000`.

- Interactive API documentation: <http://localhost:8000/docs>
- OpenAPI schema: <http://localhost:8000/openapi.json>
- Health check: <http://localhost:8000/health>

The application initializes its SQLite databases at startup and periodically
removes expired in-memory analysis sessions.

## Authentication and registration

Register at `POST /api/auth/register` or sign in at `POST /api/auth/login`.
Both return an access token and user/company details. Send the token as a
Bearer token on protected requests:

```http
Authorization: Bearer <access_token>
```

Company registration supports two paths:

- Create a company with an organization email address. Personal email
  providers are rejected for new-company registration.
- Join a company using its join code and an email address with the company's
  registered domain.

`GET /api/auth/me` returns the current user's profile. `GET /api/company/me`
returns the caller's company profile and member list. All analysis sessions
and saved history are scoped to the authenticated user's company.

## API reference

Except for registration, login, and the health check, API routes require a
valid Bearer token. Pipeline routes use the `session_id` returned by upload.

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/auth/register` | Register a user and create or join a company |
| `POST` | `/api/auth/login` | Authenticate and return an access token |
| `GET` | `/api/auth/me` | Get the authenticated user's profile |
| `GET` | `/api/company/me` | Get the user's company and members |
| `POST` | `/api/upload/preview` | Read CSV/Excel headers and sample rows before choosing mappings |
| `POST` | `/api/upload` | Upload mapped CSV/Excel data and create an analysis session |
| `POST` | `/api/clustering/compare` | Start the RFM/LRFM comparison and return a `job_id` immediately |
| `GET` | `/api/clustering/active` | Resolve the pending/running job for a session (used by new tabs) |
| `GET` | `/api/clustering/status/{job_id}` | Poll the job; returns progress, then the full result once completed |
| `GET` | `/api/clustering/result` | Retrieve cached clustering output |
| `POST` | `/api/fahp/calculate` | Calculate FAHP weights from a flat comparison request |
| `POST` | `/api/fahp/calculate-hierarchy` | Calculate weights from the default or a supplied hierarchy |
| `POST` | `/api/vikor/calculate` | Calculate per-cluster strategy rankings |
| `POST` | `/api/vikor/global` | Calculate pure global VIKOR S/R/Q at `v=0.5`, `beta=0.0`; optional `session_id` reuses cached FAHP weights |
| `GET` | `/api/sensitivity/report` | Retrieve sensitivity results for a cluster |
| `GET` | `/api/export/excel` | Download the analysis as an Excel workbook |
| `GET` | `/api/export/json` | Download the analysis as JSON |
| `POST` | `/api/analysis/save` | Save a completed run to company history |
| `GET` | `/api/analysis/runs` | List saved runs for the caller's company |
| `GET` | `/api/analysis/runs/{run_id}` | Retrieve a saved run owned by the caller's company |
| `DELETE` | `/api/analysis/runs/{run_id}` | Delete a saved run owned by the caller's company |
| `GET` | `/health` | Check backend status |

### Pipeline request sequence

First, send the file to `/api/upload/preview` as multipart form data with a
single `file` field. The response lists the file's actual column names and
sample rows. Then upload it to `/api/upload`, using exact column names from
that response:

```bash
curl -X POST "http://localhost:8000/api/upload" \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@transactions.csv" \
  -F "customer_id_field=Customer_ID" \
  -F "date_field=Transaction_Date" \
  -F "amount_field=Transaction_Amount" \
  -F "transaction_id_field=Transaction_ID"
```

Use the returned `session_id` for each following step:

```bash
# Returns a job handle immediately, e.g. {"job_id": "...", "status": "running"}.
curl -X POST "http://localhost:8000/api/clustering/compare?session_id=$SESSION_ID" \
  -H "Authorization: Bearer $TOKEN"

# Poll until status is "completed"; the full legacy payload is then under "result".
curl "http://localhost:8000/api/clustering/status/$JOB_ID?session_id=$SESSION_ID" \
  -H "Authorization: Bearer $TOKEN"

# A browser tab that lost the job id can recover the running job for the session.
# Returns 404 with code "no_active_job" when nothing is running.
curl "http://localhost:8000/api/clustering/active?session_id=$SESSION_ID" \
  -H "Authorization: Bearer $TOKEN"

curl -X POST "http://localhost:8000/api/fahp/calculate-hierarchy?session_id=$SESSION_ID" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d "null"
curl -X POST "http://localhost:8000/api/vikor/calculate?session_id=$SESSION_ID" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d "null"
# Pure global VIKOR (v=0.5, beta=0.0). No session is required; pass
# ?session_id=$SESSION_ID only to reuse that session's cached FAHP weights.
curl -X POST "http://localhost:8000/api/vikor/global" \
  -H "Authorization: Bearer $TOKEN"
curl "http://localhost:8000/api/sensitivity/report?session_id=$SESSION_ID&cluster_index=0" \
  -H "Authorization: Bearer $TOKEN"
curl -o results.xlsx "http://localhost:8000/api/export/excel?session_id=$SESSION_ID" \
  -H "Authorization: Bearer $TOKEN"
```

## Data handling and persistence

- Uploaded transaction rows and intermediate per-customer values are held in
  the backend process's memory for the session. The default inactivity
  timeout is 30 minutes and is refreshed as the session is used.
- Analysis history persists derived results such as cluster centroids,
  customer counts, rankings, FAHP weights, and sensitivity metrics. It does
  not save raw transaction rows or customer IDs.
- SQLite also stores account and company records needed for authentication,
  company membership, and history ownership.
- The session store and the clustering job registry are process-local.
  Running multiple backend workers or instances without shared storage can
  cause later requests to reach a process that does not have the session or
  job. Keep clustering workers on a single instance, or move both stores to
  a shared backend (for example Redis) before scaling out.

These measures do not make the application suitable for real customer data
by themselves. Use only appropriately authorized data and configure
deployment security, access controls, backups, and retention in accordance
with applicable requirements.

## Project structure

```text
app/
  api/          FastAPI routes
  core/         Preprocessing, clustering, FAHP/SLSQP, VIKOR algorithms
  db/           Session store, SQLite access, default model metadata
  dependencies/ Authentication dependencies
  schemas/      Pydantic request and response models
  services/     Pipeline orchestration and export generation
  config.py     Environment configuration and validation
  main.py       App setup and router registration
tests/
  core/         Algorithm and numerical tests
requirements.txt
.env.example
```

## Tests

Run the backend test suite from `thesis-dss-backend/`:

```bash
pytest
```

The numerical core tests are in `tests/core/`; authentication and tenant
isolation tests are in `tests/test_auth_tenancy.py`.
