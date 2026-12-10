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

## Application workflow

1. Register or sign in. Registration can create a company or join one using
   its invite code.
2. Upload a CSV or Excel transaction file and map the customer ID, transaction
   date, and transaction amount columns. A transaction ID column is optional.
3. Compare RFM and LRFM clustering results.
4. Calculate hierarchical FAHP weights from the configured criteria.
5. Calculate Modified VIKOR marketing strategy rankings for each cluster.
6. Inspect the sensitivity report and export results to Excel or JSON.
7. Optionally save completed aggregate results to company analysis history.

## Repository layout

| Path | Description |
| --- | --- |
| [`thesis-dss-backend/`](./thesis-dss-backend/) | FastAPI API, processing and decision algorithms, authentication, and persistence |
| [`thesis-dss-frontend/`](./thesis-dss-frontend/) | React + Vite user interface |
| [`Proposal TA_Putu Nadya Putri Astina (each chapter).pdf`](<./Proposal TA_Putu Nadya Putri Astina (each chapter).pdf>) | Thesis proposal that defines the research scope and default model |

## Run locally

Run the backend and frontend in separate terminals. Follow their READMEs for
environment setup:

- [Backend setup and API documentation](./thesis-dss-backend/README.md)
- [Frontend setup and routes](./thesis-dss-frontend/README.md)

By default, the backend listens on `http://localhost:8000` and the Vite
development server listens on `http://localhost:5173`. Open
`http://localhost:5173`; signed-out users are redirected to `/login`.

## Privacy and limitations

- Uploaded transaction data and per-customer intermediate values are held in
  backend process memory for the configured session inactivity period
  (30 minutes by default); they are not written to the analysis-history
  snapshots.
- SQLite stores company and user account information plus derived, aggregate
  analysis snapshots. Read the backend README for details and configuration.
- The in-memory session store is process-local. A multi-worker or
  multi-instance deployment needs shared session storage before it can safely
  handle requests across workers.
- The proposal uses simulated public data and literature-synthesized decision
  inputs. Validate the criteria, strategy profiles, and outputs before any
  real-world use.
- This thesis application is not a production-hardened banking system. Protect
  it appropriately, configure secrets and HTTPS, and comply with applicable
  data protection and bank-secrecy requirements before handling real customer
  information.
