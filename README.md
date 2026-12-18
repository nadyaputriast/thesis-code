# Bank Marketing Strategy Decision Support System

An academic decision support system (DSS) that turns customer transaction
history into customer segments and segment-specific marketing strategy
rankings. The project combines transaction preprocessing, RFM/LRFM comparison
with K-Means++, hierarchical Fuzzy AHP (FAHP) criteria weighting, and a
cluster-aware modified VIKOR ranking pipeline.

The system is the software implementation of the thesis proposal
*Implementation of a Decision Support System for Bank Marketing Strategy
Recommendations Based on Customer Segmentation Using K-Means++ and Fuzzy
AHP-VIKOR*. It is a proof of concept: the default decision criteria, pairwise
comparisons, strategy profiles, and decision matrix are synthesized from
literature rather than elicited from a particular bank's decision makers.
Results therefore depend on the data and assumptions supplied to the system
and should not be treated as universal banking recommendations.

## Technology stack

| Layer | Implementation |
| --- | --- |
| Frontend | React + TypeScript + Vite, deployed to Vercel |
| Backend | FastAPI (Python 3.13), Docker image deployed to a VPS behind Caddy HTTPS |
| Database | Supabase PostgreSQL in production; local SQLite fallback for development and tests |
| CI/CD | GitHub Actions: backend CI + deploy, frontend CI + deploy |
| Database migrations | SQL files under `supabase/migrations/`, applied with Supabase CLI |

## Research scope

The proposal investigates two connected questions:

1. Compare RFM and LRFM customer representations using K-Means++ and
   silhouette score, then use the stronger representation for the subsequent
   decision pipeline.
2. Produce marketing strategy priorities per customer cluster using
   literature-based FAHP weights and modified VIKOR, and evaluate ranking
   stability over 121 combinations of the compromise and cluster-integration
   parameters.

The proposal describes a 100,000-record public simulated banking dataset.
RFM uses recency, frequency, and monetary value; LRFM adds the length of the
customer's transaction history. The decision model uses five top-level
criteria, five subcriteria, and six marketing strategy alternatives. These
defaults and their ordering are defined in the backend's
[`metadata_repo.py`](./thesis-dss-backend/app/db/metadata_repo.py).

## Notebook experiment (Bab 4)

All experimental numbers in this README are taken from [`outputs_summary.md`](outputs_summary.md), which was generated from the stored outputs of `thesis-dss-backend/app/notebook/notebook.ipynb`. Metrics not printed by the actual run are marked `[BELUM TERSEDIA]`.

### 1. Experiment flow and notebook map

| Bab 4 stage | Notebook section | Main delivered output |
|---|---|---|
| 4.1.1 Data collection and purchase filtering | 4.1.1 | Raw shape `(100000, 10)`, `Purchase` filter to `33281` rows (`33.28%`) |
| 4.1.2 Customer aggregation and RFM/LRFM extraction | 4.1.2 | `8778` unique customers, mean `3.79` transactions/customer |
| 4.1.3 Outlier handling and standardization | 4.1.3 | Conditional log, IQR capping, Z-score for RFM and LRFM |
| 4.2.1 Optimal cluster count | 4.2.1 | Elbow and silhouette; silhouette optimum at `k = 3` for both models |
| 4.2.2 Segmentation quality comparison | 4.2.2 | RFM selected: silhouette `0.3587` vs LRFM `0.3005` |
| 4.2.3 Customer profile characteristics | 4.2.3 | RFM `k = 3` centroids, segment labels, and sizes |
| 4.3.1 FAHP weighting | 4.3.1 | Consistency checks and 8 global leaf-criterion weights |
| 4.3.2 Global VIKOR | 4.3.2 | Global `S`, `R`, `Q` for the six strategies (`v = 0.5`, `β = 0`) |
| 4.3.3 Modified VIKOR integration | 4.3.3 | Target vectors, `D_norm`, `Q'`, Rank-1 shifts over `β`, compromise sets |
| 4.3.4 Recommendations | 4.3.4 | Main recommendation per segment at `β = 0.8` |
| 4.4.1 Compromise validation | 4.4.1 | 12 scenarios (`k = 3 × β`) and `DQ = 0.20` validation |
| 4.4.2 Sensitivity analysis | 4.4.2 | 121 scenarios, TRS, Rank-1 heatmap, Spearman `ρ` |

**Notebook files**

- `thesis-dss-backend/app/notebook/notebook.py` — `py:percent` source of truth.
- `thesis-dss-backend/app/notebook/notebook.ipynb` — executable notebook with stored outputs from the actual run.
- `outputs_summary.md` — numeric extraction from those stored outputs; cited throughout this README.
- `thesis-dss-backend/outline_bab_4_laporan_ta.md` — Bab 4 outline used to order and scope the sections.

### 2. Prerequisites and reproduction

**Dataset**

- Place `spending_data.csv` at the repository root, next to the `thesis-dss-backend/` folder. The setup check expects this exact location and reads the file (`8.50 MB` in the actual run).
- The dataset is required locally and is not downloaded by the current notebook.

**Local reproduction (recommended, matches the stored run)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r thesis-dss-backend\requirements.txt
pip install jupyter matplotlib seaborn scikit-learn scipy
python -m jupyter notebook thesis-dss-backend\app\notebook\notebook.ipynb
```

Run all cells from top to bottom. Start Jupyter from the repository root, or any descendant directory: the first code cell walks up parent folders until it finds the folder containing both `spending_data.csv` and `thesis-dss-backend/`, changes into that root, and adds `thesis-dss-backend/` to `sys.path`. If either is missing, it raises `FileNotFoundError` — do not move the dataset into `app/notebook/`.

The current notebook does not import `google.colab`, `kaggle`, or `subprocess`, does not clone a repository, and does not read any secrets. It uses only local paths and starts from the local dataset.

**Colab/Secrets note (for a Colab-adapted copy only)**

The local notebook does not require these tokens. If you adapt it back to Google Colab, store credentials in **Colab Secrets** (key icon in the left sidebar) instead of hard-coding them in cells:

| Secret | Purpose |
|---|---|
| `GITHUB_TOKEN` | Clone a private GitHub repository (if the repo/notebook is not already present) |
| `KAGGLE_USERNAME` | Kaggle API authentication for downloading the dataset |
| `KAGGLE_KEY` | Kaggle API key or token paired with `KAGGLE_USERNAME` |

Read them with `userdata.get(...)` from `google.colab`; never commit tokens or paste them into notebook cells. The current notebook's setup cells document that the clone/Kaggle-download path has been removed in favour of local files.

### 3. Key results summary

#### 3.1 Preprocessing (4.1)

| Metric | Value |
|---|---:|
| Raw shape | `(100000, 10)` |
| Missing values (all columns) / duplicate `Transaction ID` / invalid dates | `0` / `0` / `0` |
| Transaction date range | `2024-01-01` to `2024-07-30` |
| Purchase rows kept | `33281` (`33.28%`) |
| Unique customers with Purchase | `8778` |
| Transactions per customer (mean / median / min / max) | `3.79` / `4.0` / `1` / `12` |
| Capped cells | RFM `307` of `26334` (`1.166%`); LRFM `307` of `35112` (`0.874%`) |

#### 3.2 Clustering: `k = 3` vs `k = 6` (4.2)

| k | RFM silhouette | LRFM silhouette |
|---:|---:|---:|
| 3 | 0.3587 | 0.3005 |
| 6 | 0.2932 | 0.2833 |

- Silhouette optimum: `k = 3` for both RFM and LRFM. Elbow optimum: RFM `6`, LRFM `5`.
- Selected model: **RFM, `k = 3`** — silhouette `0.3587` vs LRFM `0.3005` (difference `0.0583`).
- Relative silhouette advantage in percent: `[BELUM TERSEDIA]` (not printed in the actual output).
- `k = 6` cluster centroid/profile: `[BELUM TERSEDIA]` — only the `k = 6` silhouette above is available; the notebook's profile section is `k = 3`.

RFM `k = 3` segments:

| Cluster | Segmen | Size | Size (%) | Recency | Frequency | Monetary |
|---:|---|---:|---:|---:|---:|---:|
| 0 | New / Promising | 2037 | 23.21 | 8.11 | 3.63 | 8571.22 |
| 1 | Lost / At-Risk | 4083 | 46.51 | 70.29 | 2.51 | 5865.32 |
| 2 | Champions | 2658 | 30.28 | 25.53 | 5.86 | 15569.69 |

#### 3.3 FAHP weights (4.3.1)

Consistency: main criteria `CR = 0.0765`; risk sub-criteria `CR = 0.0332`; relationship sub-criteria trivially consistent (`n = 2`, `RI = 0`, `CR = 0`). Main-criterion weights: Risiko `0.3620`, Hubungan `0.2818`, Keuntungan `0.1719`, Biaya `0.1040`, Kemudahan `0.0804`.

| Criterion | Main weight | Global leaf weight |
|---|---:|---:|
| Keuntungan | 0.1719 | 0.1719 |
| Biaya | 0.1040 | 0.1040 |
| Kemudahan | 0.0804 | 0.0804 |
| Risiko → Finansial | — | 0.0742 |
| Risiko → Operasional | — | 0.1729 |
| Risiko → Reputasi | — | 0.1148 |
| Hubungan → Nilai Eksklusif | — | 0.0816 |
| Hubungan → Retensi Nasabah | — | 0.2001 |
| **Global total** | — | **1.0000** |

#### 3.4 Global VIKOR (4.3.2, `v = 0.5`, `β = 0`)

| Strategy | S | R | Q |
|---|---:|---:|---:|
| Program Retensi Nasabah | 0.2100 | 0.0692 | 0.0303 |
| Pemasaran Digital dan Akuisisi | 0.7521 | 0.1601 | 0.8107 |
| Cross Selling dan Up Selling | 0.1720 | 0.0801 | 0.0415 |
| Kampanye Aktifkan Kembali | 0.5629 | 0.2001 | 0.8123 |
| Kemitraan Strategis | 0.7978 | 0.1729 | 0.8962 |
| Layanan Premium | 0.5053 | 0.1375 | 0.5271 |

Minimum `S`: Cross Selling dan Up Selling. Minimum `R`: Program Retensi Nasabah.

#### 3.5 Modified VIKOR, recommendations, and flip (4.3.3–4.3.4, `v = 0.5`, `β = 0.8`)

| Cluster | Segmen | Rekomendasi utama | `Q'` utama | Gap `Q'(A2)-Q'(A1)` | #Alternatif kompromi | Compromise set |
|---:|---|---|---:|---:|---:|---|
| 0 | New / Promising | Retensi | 0.3470 | 0.0151 | 5 | Retensi, CrossSell, Kemitraan, Pemasaran, Premium |
| 1 | Lost / At-Risk | Pemasaran | 0.3801 | 0.0226 | 5 | Pemasaran, Retensi, CrossSell, Kemitraan, Kampanye |
| 2 | Champions | Retensi | 0.2108 | 0.0229 | 4 | Retensi, CrossSell, Kemitraan, Premium |

Rank-1 shifts across `β`:

| Cluster | Segmen | β = 0.0 | β = 0.5 | β = 0.8 | β = 1.0 |
|---:|---|---|---|---|---|
| 0 | New / Promising | Retensi | Retensi | Retensi | Kemitraan |
| 1 | Lost / At-Risk | Retensi | Retensi | Pemasaran | Pemasaran |
| 2 | Champions | Retensi | Retensi | Retensi | Kemitraan |

- Explicit numeric flip threshold `β*` (bisection/analytic flip mechanism): `[BELUM TERSEDIA]` — not printed by the current notebook. The Rank-1 shift table above is the available evidence of rank changes.

#### 3.6 Compromise validation (4.4.1, 12 scenarios)

- `DQ = 0.20`; every scenario is classified `Himpunan`, none is a single compromise solution.
- Single-solution count: `0 dari 3` clusters for each `β` (`0.0`, `0.5`, `0.8`, `1.0`).
- Gap range across 12 scenarios: minimum `0.0112`, maximum `0.0873`.

| β | Cluster 0 | Cluster 1 | Cluster 2 |
|---:|---:|---:|---:|
| 0.0 | 2 | 2 | 2 |
| 0.5 | 2 | 2 | 2 |
| 0.8 | 5 | 5 | 4 |
| 1.0 | 5 | 3 | 4 |

Number of alternatives in the compromise set per `β`.

#### 3.7 Sensitivity: TRS and Spearman (4.4.2, 121 scenarios)

| Cluster | Segmen | TRS_full (%) | TRS_unique (%) | Status TRS | Spearman ρ avg | ρ min |
|---:|---|---:|---:|---|---:|---:|
| 0 | New / Promising | 65.29 | 71.17 | Stabil | 0.693 | -0.143 |
| 1 | Lost / At-Risk | 47.11 | 51.35 | Cukup | 0.503 | -0.600 |
| 2 | Champions | 67.77 | 73.87 | Stabil | 0.744 | 0.143 |

- Size-weighted TRS: `TRS_full = 57.58%`, `TRS_unique = 62.77%`, minimum `TRS_full = 47.11%`, maximum `TRS_full = 67.77%`.
- Full Rank-1 distribution for Cluster 1: `[BELUM TERSEDIA]` (printed row was truncated); Cluster 0: Retensi `79`, CrossSell `31`, Kemitraan `11`; Cluster 2: Retensi `82`, CrossSell `28`, Kemitraan `11`.
- `β*` flip threshold values: `[BELUM TERSEDIA]`.

## Application workflow

1. Register or sign in. Registration can create a company or join one using
   its invite code.
2. Upload a CSV or Excel transaction file (up to 50 MB). The backend profiles
   the columns once and suggests a mapping; confirm the customer ID,
   transaction date, and transaction amount columns. Transaction ID, date
   format, and transaction type columns are optional.
3. Compare RFM and LRFM clustering results. The comparison runs as an
   asynchronous backend job: the page polls progress and can reattach to the
   active job after a refresh or in a new tab.
4. Calculate hierarchical FAHP weights from the configured hierarchy or a
   custom one.
5. Calculate Modified VIKOR marketing strategy rankings for each cluster.
6. Inspect the sensitivity report (121 combinations of `v` and `beta`) and
   export results to Excel or JSON.
7. Optionally save completed aggregate results to company analysis history.

## Repository layout

| Path | Description |
| --- | --- |
| [`thesis-dss-backend/`](./thesis-dss-backend/) | FastAPI API, processing and decision algorithms, authentication, and persistence |
| [`thesis-dss-backend/app/notebook/notebook.ipynb`](./thesis-dss-backend/app/notebook/notebook.ipynb) | Executed Bab 4 experiment notebook with stored outputs; source is `notebook.py` in the same folder |
| [`outputs_summary.md`](./outputs_summary.md) | Extract of numeric results from the stored notebook outputs; source of truth for the summary tables above |
| [`thesis-dss-frontend/`](./thesis-dss-frontend/) | React + Vite user interface |
| [`deploy/`](./deploy/) | Docker Compose stack (API + Caddy), server setup script, environment templates |
| [`supabase/`](./supabase/) | Supabase project config and PostgreSQL schema migrations |
| [`.github/workflows/`](./.github/workflows/) | CI and deployment workflows for both applications |
| [`docs/DEPLOYMENT.md`](./docs/DEPLOYMENT.md) | Production deployment guide (Supabase, VPS, GitHub, Vercel) |
| [`project_folder_structure.md`](./project_folder_structure.md) | Annotated repository structure |

The thesis proposal PDF is not stored in this repository. The executed Bab 4
notebook is stored under `thesis-dss-backend/app/notebook/`; its numeric
summary `outputs_summary.md` is at the repository root. The dataset
`spending_data.csv` must be placed at the repository root before running the
notebook.

## Run locally

Run the backend and frontend in separate terminals. Follow their READMEs for
environment setup:

- [Backend setup and API documentation](./thesis-dss-backend/README.md)
- [Frontend setup and routes](./thesis-dss-frontend/README.md)
- [Production deployment](./docs/DEPLOYMENT.md)

By default, the backend listens on `http://localhost:8000` and the Vite
development server listens on `http://localhost:5173`. Open
`http://localhost:5173`; signed-out users are redirected to `/login`.
Local development uses SQLite unless `DATABASE_URL` is set; production
requires Supabase PostgreSQL. Apply migrations to Supabase before deploying
backend code that depends on schema changes (see the deployment guide).

## Privacy and limitations

- Uploaded transaction data and per-customer intermediate values are held in
  backend process memory for the configured session inactivity period
  (30 minutes by default); they are not written to the analysis-history
  snapshots.
- Company and user account records plus derived, aggregate analysis snapshots
  are persisted. In production (`DATABASE_URL` set) they are stored in Supabase
  PostgreSQL; without `DATABASE_URL`, local development and tests use the
  SQLite file `analysis_history.db`. The persisted snapshots contain derived
  results (centroids, counts, rankings, weights, sensitivity metrics), not raw
  transaction rows or customer IDs.
- The in-memory session store, staged uploads, and clustering job registry are
  process-local. A multi-worker or multi-instance deployment needs shared
  storage before it can safely handle requests across workers; the production
  image deliberately runs one uvicorn worker.
- The proposal uses simulated public data and literature-synthesized decision
  inputs. Validate the criteria, strategy profiles, and outputs before any
  real-world use.
- This thesis application is not a production-hardened banking system. Protect
  it appropriately, configure secrets and HTTPS, and comply with applicable
  data protection and bank-secrecy requirements before handling real customer
  information.
