# Bank Marketing Strategy DSS — Frontend

React and TypeScript single-page application for the academic bank marketing
strategy decision support system. It provides sign-in and registration, the
analysis workflow, company settings, exports, and saved analysis history.

The frontend calls the FastAPI backend described in
[`../thesis-dss-backend/README.md`](../thesis-dss-backend/README.md).

## Requirements

- Node.js 20.19+ or 22.12+
- npm
- The DSS backend running locally, unless using a configured remote API

## Install and run

From `thesis-dss-frontend/`:

```bash
npm install
npm run dev
```

Open <http://localhost:5173>. Signed-out users are redirected to `/login`;
after signing in or registering, the app opens `/upload`.

The Vite development server proxies `/api` requests to
`http://localhost:8000` by default. Start the backend separately; see its
[setup instructions](../thesis-dss-backend/README.md#local-setup).

### Optional API URL

For a backend hosted somewhere other than the Vite proxy target, create a
`.env.local` file in this directory and set:

```dotenv
VITE_API_BASE_URL=https://your-backend.example.com
```

Leave this unset (or empty) for local development with the built-in `/api`
proxy. `.env.local` overrides `.env` and is ignored by Git. `VITE_API_BASE_URL`
is read at build time, so restart the Vite development server after changing
it; in production it is configured as a Vercel environment variable. Use the
backend API origin without a trailing slash.

## Application routes

| Route | Page |
| --- | --- |
| `/login` | Sign in or register; registration can create a company or join one |
| `/upload` | Upload a CSV/Excel transaction file and map its columns |
| `/clustering` | Compare RFM and LRFM segmentation |
| `/fahp` | Calculate the configured hierarchical FAHP criteria weights |
| `/vikor` | Rank marketing strategies for each customer cluster |
| `/sensitivity` | Inspect ranking sensitivity for a selected cluster |
| `/export` | Download results and save a completed analysis |
| `/history` | Browse, inspect, and delete company analysis runs |
| `/settings` | View company details, join code, and member list |

All routes other than `/login` require an access token. The workflow requires
a current analysis session, created by uploading a transaction file, for
pipeline operations.

## Frontend workflow and API

The page sequence is:

1. Select a CSV or Excel (`.csv`, `.xlsx`, or `.xls`) transaction file up to
   50 MB and read its headers. Map customer ID, transaction date, and
   transaction amount using dropdowns populated from the file; transaction ID
   is optional. At least 10 customers must remain after preprocessing for
   clustering.
2. Run the clustering comparison.
3. Calculate FAHP weights.
4. Calculate VIKOR rankings.
5. Review sensitivity results, export to Excel/JSON, or save the completed run
   to history.

The shared API client adds the JWT Bearer token, sends the current session ID
where needed, handles API errors, and downloads export files. Authentication
and session values are stored in browser `localStorage` so the user can
navigate between workflow pages. The current upload file, column mapping,
and raw preview are kept in app memory so they remain available while moving
between routes; they are not written to browser storage and are cleared when
the app is reloaded or signed out. Session identifiers are used internally
for API requests but are not displayed in the interface.

Clustering runs as an asynchronous backend job. The page polls the job status
and keeps the opaque job id in `sessionStorage` (keyed by session) so a page
refresh can resume monitoring the same run. Only the job id is stored there;
the uploaded dataset, results, and customer values are never written to
browser storage. When a new tab has no stored job id, the page asks
`GET /api/clustering/active` for the pending/running job belonging to that
session and attaches to it automatically. Transient start or polling failures
(offline, timeout, 5xx) are retried with capped exponential backoff, and the
page checks again immediately when the browser comes back online or the tab
becomes visible. If the backend is unreachable for longer than the polling
retry window, the job id is retained and the user can refresh or retry without
starting a duplicate backend job; the start endpoint reuses an active job for
the same session.

## Useful commands

```bash
npm run lint
npm test
npm run test:watch
npm run test:coverage
npm run build
npm run preview
```

- `npm run lint` checks the frontend with ESLint.
- `npm test` runs the Vitest suite once (jsdom environment); `test:watch` and
  `test:coverage` are the interactive and coverage variants.
- `npm run build` runs the TypeScript project build and creates the Vite
  production bundle in `dist/`.
- `npm run preview` serves the built bundle locally for a production-build
  check.

Tests stub `fetch` with relative `/api/...` paths. `vitest.config.ts` sets a
separate `envDir` (`src/test`) so a developer's local `.env`/`.env.local`
cannot leak `VITE_API_BASE_URL` into the test run and make requests absolute.
The CI workflow (`.github/workflows/frontend-ci.yml`) runs lint (currently
non-blocking due to known pre-existing warnings), tests, and a production
build with a placeholder API URL.

## Main source layout

```text
src/
  assets/                   Static images
  components/
    clustering/             SegmentDashboard (cluster/profile visualizations)
    common/                 PipelineProgress, PipelineStepper, shared workflow UI
    layout/                 AppLayout, ThemeProvider, UploadWorkflowProvider, upload workflow state
    ui/                     UI primitives (avatar, button, dropdown-menu, tooltip)
  lib/                      API client, auth helpers, criteria/segment helpers, busy lock
  pages/                    Login and DSS workflow pages (+ colocated *.test.tsx files)
  test/                     Vitest setup and test-only environment directory
  App.tsx                   Route definitions and authentication guard
  App.css, index.css        Application and Tailwind styles
  main.tsx                  React entry point, BrowserRouter, ThemeProvider
```

## Configuration and deployment notes

- The default local API proxy target is configured in `vite.config.ts`
  (`/api` -> `http://localhost:8000`).
- `VITE_API_BASE_URL` is a build-time public URL, not a place for secrets.
- Configure the backend's `CORS_ORIGINS` to allow the deployed frontend
  origin exactly; production rejects non-HTTPS or localhost origins.
- The frontend stores JWTs in browser `localStorage`. This is a practical
  thesis-app choice, not a substitute for a production security review.
- Serve the production build over HTTPS and use a backend configured for the
  production environment before handling sensitive information.
- Production deployment is handled by `.github/workflows/frontend-deploy.yml`
  and Vercel; see [`docs/DEPLOYMENT.md`](../docs/DEPLOYMENT.md).
