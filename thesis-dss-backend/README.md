# Thesis DSS Backend

Backend for a Decision Support System (DSS) that segments bank customers
using **K-Means++** on **RFM/LRFM** features, weights marketing criteria
via **Fuzzy AHP**, and ranks marketing strategies per segment via
**Modified VIKOR**. Built with FastAPI, with a from-scratch algorithmic
core (no scikit-learn or scipy in the computation path).

## Table of Contents

- [Purpose](#purpose)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Setup](#setup)
- [Running the Server](#running-the-server)
- [Pipeline Walkthrough](#pipeline-walkthrough)
- [API Endpoints](#api-endpoints)
- [Data Persistence Model](#data-persistence-model)
- [Project Structure](#project-structure)
- [Design Decisions](#design-decisions)
- [Testing](#testing)
- [References](#references)

---

## Purpose

This backend powers an end-to-end pipeline:

```
Raw transaction file
   |
   v
[1] Data cleaning + aggregation per customer
   |
   v
[2] Feature extraction (RFM or LRFM)
   |
   v
[3] K-Means++ clustering (k selected via elbow method)
   |
   v
[4] Fuzzy AHP weighting (literature-synthesized matrices)
   |
   v
[5] Modified VIKOR ranking per cluster
   |
   v
[6] 121-scenario sensitivity sweep over (v, beta)
   |
   v
[7] Export to Excel/JSON + save to analysis history
```

The thesis deliberately scopes the system to **computation**, not
software security. No authentication is implemented; session IDs act
as ephemeral capability tokens.

---

## Architecture

Three-layer architecture with a strict separation between algorithm and
infrastructure:

```
+-----------------------------------------------------+
|  API layer (FastAPI routers)                        |
|  app/api/routes_*.py                                |
|  HTTP interface, request validation, session I/O    |
+--------------------------+--------------------------+
                           |
                           v
+--------------------------+--------------------------+
|  Service layer (orchestration)                      |
|  app/services/*_service.py                          |
|  HTTP-adjacent concerns; calls core; caches in      |
|  session_store.                                     |
+--------------------------+--------------------------+
                           |
                           v
+--------------------------+--------------------------+
|  Core layer (from-scratch algorithms)               |
|  app/core/{preprocessing, clustering, fahp, vikor}  |
|  Pure NumPy. No HTTP, no FastAPI, no Pydantic.      |
+-----------------------------------------------------+
```

The `core/` layer is the thesis contribution: every numerical primitive
(K-Means++ centroid init, elbow detection, silhouette score, LU
decomposition, BFGS, active-set QP, backtracking line search, SLSQP
master loop, VIKOR compromise index) is implemented from scratch.

---

## Requirements

- Python 3.11+ (tested on 3.12)
- pip / venv

Full list in `requirements.txt`:

```
fastapi==0.137.1
uvicorn[standard]==0.49.0
pydantic==2.13.4
python-multipart==0.0.32
pandas==3.0.3
openpyxl==3.1.5
numpy==2.4.6
python-dotenv==1.1.0
pytest==9.1.0
```

SQLite is part of the Python standard library (`sqlite3`); no extra
dependency is needed for the audit trail.

---

## Setup

```bash
# 1. Enter the backend directory
cd thesis-dss-backend

# 2. Create and activate a virtual environment
python -m venv venv

# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment
cp .env.example .env
# Edit .env if you need non-default CORS origins or timeout
```

### `.env` variables

| Variable | Default | Description |
|----------|---------|-------------|
| `APP_NAME` | `thesis-dss-backend` | App title in OpenAPI |
| `APP_VERSION` | `0.1.0` | Version string |
| `ENVIRONMENT` | `development` | `development` / `staging` / `production` |
| `CORS_ORIGINS` | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated allowed frontend origins |
| `SESSION_TIMEOUT_MINUTES` | `30` | Inactivity timeout for in-memory sessions |
| `ANALYSIS_DB_PATH` | `./analysis_history.db` | SQLite file for the audit trail |

In `production`, CORS validation refuses any origin that looks like a
development host (`localhost`, `127.0.0.1`, `0.0.0.0`) or lacks `https://`.

---

## Running the Server

```bash
uvicorn app.main:app --reload
```

Server starts at `http://127.0.0.1:8000`.

- Interactive API docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/health`

On startup the app creates `analysis_history.db` if missing and
schedules a background sweep that purges expired sessions every 5
minutes.

---

## Pipeline Walkthrough

Every analysis begins with an upload and produces a session ID. All
subsequent calls reference that session. Example with `curl`:

```bash
# 1. Upload transaction file -> get session_id
curl -X POST http://localhost:8000/api/upload \
  -F "file=@spending_data.csv" \
  -F "customer_id_field=Customer ID" \
  -F "date_field=Transaction Date" \
  -F "amount_field=Transaction Amount"

# 2. Run RFM vs LRFM clustering competition
curl -X POST "http://localhost:8000/api/clustering/compare?session_id=<SID>"

# 3. Compute FAHP weights (default literature hierarchy)
curl -X POST "http://localhost:8000/api/fahp/calculate-hierarchy?session_id=<SID>"

# 4. Run modified VIKOR with 121-scenario sensitivity sweep
curl -X POST "http://localhost:8000/api/vikor/calculate?session_id=<SID>"

# 5. Fetch sensitivity heatmap for one cluster
curl "http://localhost:8000/api/sensitivity/report?session_id=<SID>&cluster_index=0"

# 6. Export results
curl -o result.xlsx "http://localhost:8000/api/export/excel?session_id=<SID>"
curl -o result.json "http://localhost:8000/api/export/json?session_id=<SID>"

# 7. Persist to longitudinal history (aggregate-only, no PII)
curl -X POST "http://localhost:8000/api/analysis/save?session_id=<SID>&company_name=Bank%20ABC&notes=Q4%202025"
```

---

## API Endpoints

All endpoints are unauthenticated. See [Design Decisions](#design-decisions).

### Upload

| Method | Path | Params | Body |
|--------|------|--------|------|
| POST | `/api/upload` | -- | multipart: `file`, `customer_id_field`, `date_field`, `amount_field` |

Returns `session_id`. Session lives in memory for 30 minutes.

### Clustering

| Method | Path | Params |
|--------|------|--------|
| POST | `/api/clustering/compare` | `session_id` |
| GET | `/api/clustering/result` | `session_id` |

Runs the RFM vs LRFM competition and caches the winner's
centroids/labels in the session.

### Fuzzy AHP

| Method | Path | Params | Body |
|--------|------|--------|------|
| POST | `/api/fahp/calculate` | `session_id` | flat pairwise comparisons |
| POST | `/api/fahp/calculate-hierarchy` | `session_id` | recursive criteria tree (optional) |

The default tree from `metadata_repo.FAHP_HIERARCHY_ROOT` is used if
body is omitted. Consistency is checked via Saaty CR on the **crisp
input** before TFN conversion (see Design Decisions).

### VIKOR

| Method | Path | Params | Body |
|--------|------|--------|------|
| POST | `/api/vikor/calculate` | `session_id` | optional custom decision matrix, criteria types, target vectors, alternative labels |

Defaults come from `metadata_repo`. A custom decision matrix requires
caller-supplied column ordering.

### Sensitivity

| Method | Path | Params |
|--------|------|--------|
| GET | `/api/sensitivity/report` | `session_id`, `cluster_index` |

Reuses the 121-scenario cache written by `/api/vikor/calculate`.

### Export

| Method | Path | Params |
|--------|------|--------|
| GET | `/api/export/excel` | `session_id` |
| GET | `/api/export/json` | `session_id` |

Excel export produces six sheets, each wrapped as a real Excel Table
(`tbl_*`) for Power BI / Tableau star-schema detection:

- `01_dim_cluster`
- `02_dim_alternative`
- `03_vikor_rankings`
- `04_vikor_strategy_distances`
- `05_sensitivity_grid`
- `06_fahp_weights`

### Analysis History (SQLite audit trail)

| Method | Path | Params |
|--------|------|--------|
| POST | `/api/analysis/save` | `session_id`, `company_name`, `notes` (optional) |
| GET | `/api/analysis/companies` | -- |
| GET | `/api/analysis/runs` | `company_id` (optional) |
| GET | `/api/analysis/runs/{run_id}` | -- |
| DELETE | `/api/analysis/runs/{run_id}` | -- |
| DELETE | `/api/analysis/companies/{company_id}` | -- |

See [Data Persistence Model](#data-persistence-model) for what is and
is not stored.

---

## Data Persistence Model

Two stores, with a strict privacy boundary.

### In-memory (`session_store.py`)

- Raw uploaded records
- Intermediate arrays (RFM matrices, labels, centroids)
- Per-cluster sensitivity reports (121 scenarios each)
- TTL: 30 minutes from last access; purged lazily and via background sweep

**Contains PII.** Never written to disk.

### SQLite (`analysis_history.db`)

- Company master table (`companies`)
- Run metadata (`analysis_runs`)
- Per-cluster centroids and TRS metrics (`cluster_snapshots`)
- Strategy rankings per cluster (`ranking_snapshots`)
- FAHP weights (`fahp_weight_snapshots`)

**Contains only aggregate / derived data.** No PII. This preserves
compliance with UU Perlindungan Data Pribadi (Pasal 65 ayat 2) and the
GDPR data-minimization principle cited in the proposal.

---

## Project Structure

```
thesis-dss-backend/
|
+-- app/
|   +-- main.py                  # FastAPI entry point
|   +-- config.py                # Settings loaded from .env
|   +-- api/                     # Routers
|   |   +-- routes_upload.py
|   |   +-- routes_clustering.py
|   |   +-- routes_fahp.py
|   |   +-- routes_vikor.py
|   |   +-- routes_sensitivity.py
|   |   +-- routes_export.py
|   |   +-- routes_analysis.py
|   +-- schemas/                 # Pydantic request/response models
|   +-- services/                # Orchestration layer
|   |   +-- upload_service.py
|   |   +-- clustering_service.py
|   |   +-- fahp_service.py
|   |   +-- vikor_service.py
|   |   +-- sensitivity_service.py
|   |   +-- export_service.py
|   +-- core/                    # From-scratch algorithms
|   |   +-- preprocessing/
|   |   +-- clustering/
|   |   +-- fahp/
|   |   |   +-- slsqp/           # Custom SLSQP solver (6 phases)
|   |   +-- vikor/
|   +-- db/
|   |   +-- session_store.py     # In-memory session store
|   |   +-- analysis_db.py       # SQLite audit trail
|   |   +-- metadata_repo.py     # Literature-synthesized constants
|   +-- utils/
+-- tests/
|   +-- core/
+-- requirements.txt
+-- .env.example
+-- README.md
```

---

## Design Decisions

### Why in-memory for raw data?

The proposal's Batasan Masalah point 1 cites bank secrecy regulation
(UU No. 10/1998) and personal data protection regulation (UU No.
27/2022). The safest interpretation is that customer-identifying data
never touches disk. Raw records live only in RAM and are purged after
the TTL. Users who want to keep results download the Excel or JSON
export, which contains only aggregated centroids and metrics.

### Why SQLite for history?

The use case "same company, six months later, compare to the previous
run" requires persistence beyond a single session. The audit trail
stores only aggregate data (centroids, cluster sizes, TRS, rankings,
FAHP weights), which cannot be re-identified to any individual
customer. Company names are stored in a normalized master table
(`UNIQUE COLLATE NOCASE`) to prevent typo-driven duplicates.

### Why Saaty CR on the crisp input, not the TFN matrices?

The Modified Fuzzy LLSM approach requires a consistency gate before
optimization. Standard FAHP practice (Buckley 1985; Csutora & Buckley
2001) checks CR on the crisp pairwise matrix, then fuzzifies. Checking
on TFN-defuzzified matrices is incorrect because Center of Area does
not preserve crisp values: `CoA(intensity 3) = 1.5`, not 3, and
`CoA(1/u, 1/m, 1/l) != 1 / CoA(l, m, u)`. A perfectly consistent
input can spuriously fail under the roundtrip.

### Why tie-break in favor of RFM?

Occam's razor. If the 3-dimensional RFM model and the 4-dimensional
LRFM model achieve the same silhouette score, the extra Length
dimension in LRFM adds no discriminative power and should not be kept.

### Why no authentication?

Deliberate scope decision. The proposal defines the thesis contribution
as computation, not software engineering or security. Session IDs are
UUID v4 (not guessable) and act as ephemeral capability tokens; they
are not intended as multi-tenant auth. Adding OAuth2 or JWT would be
required for a production deployment and is out of scope for the
thesis. The limitation is documented in the Bab Batasan Masalah.

---

## Testing

Unit tests for the core layer live in `tests/core/`. They are pure
numerical assertions: no HTTP, no FastAPI.

```bash
pytest tests/
```

`test.py` at the repo root is a convenience script that runs
`run_full_pipeline()` directly (without going through HTTP). Useful for
verifying the FAHP hierarchy end-to-end in isolation.

---

## References

- Saaty, T. L. (1977). A scaling method for priorities in hierarchical
  structures. *Journal of Mathematical Psychology*, 15(3), 234-281.
- Buckley, J. J. (1985). Fuzzy hierarchical analysis. *Fuzzy Sets and
  Systems*, 17(3), 233-247.
- Csutora, R., & Buckley, J. J. (2001). Fuzzy hierarchical analysis:
  The Lambda-Max method. *Fuzzy Sets and Systems*, 120(2), 181-195.
- Wang, Y.-M., Luo, Y., & Hua, Z. (2008). On the extent analysis
  method for fuzzy AHP and its applications. *European Journal of
  Operational Research*, 186(2), 735-747.
- Opricovic, S., & Tzeng, G.-H. (2004). Compromise solution by MCDM
  methods: A comparative analysis of VIKOR and TOPSIS. *European
  Journal of Operational Research*, 156(2), 445-455.
- Bulmer, M. G. (1979). *Principles of Statistics*. Dover Publications.
- Han, J., Kamber, M., & Pei, J. (2011). *Data Mining: Concepts and
  Techniques* (3rd ed.). Morgan Kaufmann.