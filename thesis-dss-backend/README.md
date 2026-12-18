# Bank Marketing Strategy DSS — Backend

FastAPI backend for the academic bank marketing strategy decision support
system. It authenticates users with JWTs, accepts transaction data, runs the
customer segmentation and decision-analysis pipeline, and provides exports
and company-scoped analysis history.

The algorithms and default decision data implement the research scope
summarized in the [repository README](../README.md). This is a proof of
concept using simulated public transaction data and literature-synthesized
decision inputs, not a production banking service.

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

- Python 3.11 or later (local development has used 3.12; the Docker image and CI use 3.13)
- pip

Install the pinned runtime dependencies from [`requirements.txt`](requirements.txt).
For development and CI, install [`requirements-dev.txt`](requirements-dev.txt)
instead; it includes `requirements.txt` plus `pytest` and the HTTP test client
(these are not installed in the production image). `psycopg` for PostgreSQL is
already in `requirements.txt`; SQLite support is provided by Python's standard
library.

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
| `JWT_SECRET_KEY` | Required | Secret used to sign access tokens; minimum 32 characters in production and must not contain `change-me` |
| `JWT_EXPIRE_HOURS` | `24` | Access-token lifetime |
| `DATABASE_URL` | Empty (SQLite); required in production | PostgreSQL/Supabase connection string |
| `ANALYSIS_DB_PATH` | `./analysis_history.db` | SQLite analysis-history database path when `DATABASE_URL` is empty |
| `MAX_UPLOAD_MB` | `50` | Maximum uploaded file size in MB |
| `MAX_UPLOAD_ROWS` | `500000` | Maximum parsed rows in an upload |
| `UPLOAD_STAGING_TTL_MINUTES` | `30` | How long a parsed inspection result is cached before mapping |
| `UPLOAD_STAGING_MAX_ENTRIES` | `8` | Maximum cached parsed uploads per process |
| `CLUSTERING_K_MIN` | `3` | Minimum `k` searched by the elbow/silhouette sweep |
| `CLUSTERING_K_MAX` | `10` | Maximum `k` searched (also capped by customer count) |
| `CLUSTERING_K_SELECTION` | `silhouette` | Final `k` selection mode: `silhouette` or `elbow` |
| `CLUSTERING_N_INIT` | `10` | K-Means++ restarts per `k` |
| `CLUSTERING_PARALLEL_MODELS` | `true` | Evaluate RFM and LRFM concurrently |
| `SILHOUETTE_SAMPLE_SIZE` | `10000` | Customer cap before silhouette is estimated on a deterministic stratified sample; `0` disables sampling |
| `CLUSTERING_JOB_WORKERS` | `2` | Background worker threads for asynchronous clustering jobs; production compose sets `1` |
| `CLUSTERING_JOB_RETENTION_MINUTES` | `60` | Retention of finished clustering jobs for polling/recovery |
| `TRANSACTION_TYPE_VALUES` | `Purchase` | Default comma-separated transaction-type filter values |
| `TRANSACTION_TYPE_MODE` | `include` | Whether the filter keeps (`include`) or removes (`exclude`) listed types |

Configuration is validated at import time. In production, startup fails if
`JWT_SECRET_KEY` is weak, `DATABASE_URL` is missing, or `CORS_ORIGINS` contains
development-looking hosts or non-HTTPS origins. Configure origins for the
actual frontend deployment.

## Database

Without `DATABASE_URL` the API uses a local SQLite file and creates the
`companies`, `users`, and analysis-history tables at startup. With
`DATABASE_URL` set, it uses PostgreSQL (Supabase): the schema comes only from
the SQL migrations in `../supabase/migrations/`, and startup verifies that all
six tables exist. A missing migration makes the process fail at startup with
an explicit error.

The schema contains `companies`, `users`, `analysis_runs`,
`cluster_snapshots`, `ranking_snapshots`, and `fahp_weight_snapshots`. The
migration enables row-level security and revokes access from Supabase's
`anon`/`authenticated` API roles; only the FastAPI backend connects to
PostgreSQL, so the tables are not exposed through Supabase's auto-generated
REST API.

Apply migrations from the repository root (Supabase CLI defaults to the
**local** database, so `--remote` is required to target the linked project):

```bash
npx supabase login
npx supabase link --project-ref <project-ref>
npx supabase db push --remote --dry-run   # preview remote changes
npx supabase db push --remote             # apply to linked project
```

Never edit a migration that has already been applied. Add a new one with
`npx supabase migration new <name>`.

### Connection strings and poolers

Use the Supabase **Transaction pooler** (port `6543`) or **Session pooler**
(port `5432`) URI. Percent-encode special characters in the password (`@` ->
`%40`, `#` -> `%23`, etc.). The direct database host
(`db.<project-ref>.supabase.co`) is IPv6-only and may not resolve on
IPv4-only networks. The connection factory disables server-side prepared
statements (`prepare_threshold=None`), so both pooler modes work.

```dotenv
DATABASE_URL=postgresql://postgres.<project-ref>:<password>@<pooler-host>:6543/postgres?sslmode=require
```

### One-off SQLite import

[`scripts/migrate_sqlite_to_supabase.py`](scripts/migrate_sqlite_to_supabase.py)
copies an existing local `analysis_history.db` into the six PostgreSQL tables.
Apply the schema first, then run it from `thesis-dss-backend/` with the target
`DATABASE_URL` in `.env` (or pass `--database-url`). It refuses to overwrite a
non-empty target unless `--truncate` is given; `--dry-run` only compares row
counts.

```powershell
.\.venv\Scripts\python.exe scripts\migrate_sqlite_to_supabase.py --dry-run
.\.venv\Scripts\python.exe scripts\migrate_sqlite_to_supabase.py
```

Use `--truncate` only when intentionally replacing the target contents.

### PostgreSQL integration test

The Postgres integration test is opt-in and **wipes the target tables**; point
it only at a disposable database with the migrations applied. CI runs it
against a throwaway Postgres service:

```bash
TEST_DATABASE_URL=postgresql://... python -m pytest tests/test_postgres.py
```

In PowerShell:

```powershell
$env:TEST_DATABASE_URL = "postgresql://..."
python -m pytest tests/test_postgres.py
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

At startup the application either creates/verifies the configured database
schema (SQLite tables locally, or existing Supabase migrations in production)
and starts a background task that purges expired in-memory analysis sessions,
staged uploads, and clustering jobs. Run a single uvicorn worker: session,
staging, and job state live in process memory.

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
| `POST` | `/api/upload/inspect` | Parse an uploaded CSV/Excel once; return columns, profiles, preview, suggested mapping, and a `staging_id` |
| `POST` | `/api/upload/preview` | Backwards-compatible alias of `/api/upload/inspect` |
| `POST` | `/api/upload` | Map columns for a staged upload (or a file sent in the same request) and create an analysis session |
| `GET` | `/api/session/{session_id}` | Check session validity, expiry, and completed pipeline stages |
| `POST` | `/api/clustering/compare` | Start the RFM/LRFM comparison and return a `job_id` immediately |
| `GET` | `/api/clustering/active` | Resolve the pending/running job for a session (returns 404 `no_active_job` if none) |
| `GET` | `/api/clustering/status/{job_id}` | Poll the job; returns progress, then the full result once completed |
| `GET` | `/api/clustering/result` | Retrieve cached clustering output |
| `POST` | `/api/fahp/calculate` | Calculate FAHP weights from a flat comparison request |
| `POST` | `/api/fahp/calculate-hierarchy` | Calculate weights from the default hierarchy or a supplied custom tree |
| `GET` | `/api/fahp/result` | Retrieve cached hierarchical FAHP weights |
| `POST` | `/api/vikor/calculate` | Calculate per-cluster strategy rankings; `beta` query selects the cached `(v, beta)` scenario, optional body overrides model data |
| `GET` | `/api/vikor/result` | Retrieve cached VIKOR rankings |
| `POST` | `/api/vikor/global` | Calculate pure global VIKOR S/R/Q at `v=0.5`, `beta=0.0`; optional `session_id` reuses cached FAHP weights |
| `GET` | `/api/vikor/scenario` | Read one cached `(v, beta)` scenario ranking for one cluster |
| `GET` | `/api/vikor/scenario/all` | Read one cached `(v, beta)` scenario ranking across all clusters |
| `GET` | `/api/sensitivity/report` | Retrieve sensitivity results for a cluster; returns 404 `result_not_ready` until computed |
| `GET` | `/api/export/excel` | Download the analysis as an Excel workbook |
| `GET` | `/api/export/json` | Download the analysis as JSON |
| `POST` | `/api/analysis/save` | Save a completed run to company history |
| `GET` | `/api/analysis/runs` | List saved runs for the caller's company |
| `GET` | `/api/analysis/runs/{run_id}` | Retrieve a saved run owned by the caller's company |
| `DELETE` | `/api/analysis/runs/{run_id}` | Delete a saved run owned by the caller's company |
| `GET` | `/health` | Check backend status |

### Pipeline request sequence

First, send the file to `/api/upload/inspect` as multipart form data with a
single `file` field. The response contains the actual column names, per-column
profiles, sample rows, a suggested mapping, date-format detection, and a
`staging_id`. The parsed file is cached under that ID for
`UPLOAD_STAGING_TTL_MINUTES`, so confirming the mapping does not upload the
file a second time. Use exact column names from the inspect response:

```bash
# 1. Parse once and inspect columns.
curl -X POST "http://localhost:8000/api/upload/inspect" \
  -H "Authorization: Bearer $TOKEN" \
  -F "file=@transactions.csv"

# 2. Map columns using staging_id (recommended).
curl -X POST "http://localhost:8000/api/upload" \
  -H "Authorization: Bearer $TOKEN" \
  -F "staging_id=$STAGING_ID" \
  -F "customer_id_field=Customer_ID" \
  -F "date_field=Transaction_Date" \
  -F "amount_field=Transaction_Amount" \
  -F "transaction_id_field=Transaction_ID"
```

A legacy one-request path is still supported: omit `staging_id` and attach the
file directly to `/api/upload` with the same mapping fields. That reparses the
file in the upload request. Optional form fields include `date_format`,
`transaction_type_field`, and `transaction_type_values` (comma-separated).
Cleaning and feature construction run when clustering comparison starts, not
at upload time.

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
- Account and company records needed for authentication, company membership,
  and history ownership are stored in the configured database: Supabase
  PostgreSQL when `DATABASE_URL` is set, otherwise the local SQLite file.
  Passwords are stored only as bcrypt hashes.
- The session store, staged-upload cache, and clustering job registry are
  process-local. Running multiple backend workers or instances without shared
  storage can cause later requests to reach a process that does not have the
  session, staged upload, or job. Keep the backend at one uvicorn worker (the
  production image does), or move all three stores to a shared backend (for
  example Redis) before scaling out.

These measures do not make the application suitable for real customer data
by themselves. Use only appropriately authorized data and configure
deployment security, access controls, backups, and retention in accordance
with applicable requirements.

## Project structure

```text
app/
  api/          FastAPI routers (auth, company, upload, clustering, FAHP, VIKOR, sensitivity, export, analysis)
  core/
    auth/       Password hashing and JWT helpers
    preprocessing/ Transaction parsing, cleaning, and RFM/LRFM feature extraction
    clustering/ K-Means++, normalization, elbow method, silhouette score
    fahp/       TFN conversion, consistency, objectives/constraints, defuzzification, hierarchy
      slsqp/    From-scratch SLSQP: linear algebra, gradient, BFGS, QP subproblem, line search, solver
    vikor/      Decision matrix, compromise index, Euclidean fit, modified VIKOR, validation, sensitivity metrics
  db/           Database connection factory, SQLite/Postgres persistence, in-memory stores, metadata
  dependencies/ Authentication dependencies
  schemas/      Pydantic request and response models
  services/     Pipeline orchestration, clustering jobs, upload staging, export generation
  config.py     Environment configuration and validation
  main.py       App setup and router registration
scripts/
  migrate_sqlite_to_supabase.py   One-off SQLite -> Supabase import helper
tests/
  core/         Algorithm and numerical tests
  test_*.py     API, service, persistence, auth, and security tests
Dockerfile
requirements.txt
requirements-dev.txt
.env.example
```

The frontend, deployment stack, Supabase migrations, and workflows live in
their own top-level directories; see
[`project_folder_structure.md`](../project_folder_structure.md).

## Tests

Install test dependencies and run the backend suite from `thesis-dss-backend/`:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

The numerical core tests are in `tests/core/`; authentication and tenant
isolation tests are in `tests/test_auth_tenancy.py`; the opt-in PostgreSQL
suite is `tests/test_postgres.py` (see above). CI runs the test suite plus a
Docker build in `.github/workflows/backend-ci.yml`.
