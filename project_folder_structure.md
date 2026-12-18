# Struktur Folder — Backend (FastAPI) & Frontend (React + Vite)

Repo ini berisi dua aplikasi dalam satu monorepo:

- `thesis-dss-backend/` — API FastAPI (Python 3.13), algoritma clustering/FAHP/VIKOR, autentikasi, dan persistensi.
- `thesis-dss-frontend/` — SPA React 19 + TypeScript + Vite (bukan Next.js), memakai React Router, TanStack Query, Tailwind CSS v4, dan Recharts.

Arsitektur backend berlapis: **routers → services → core**, dengan pemisahan tegas antara algoritma numerik "from scratch" di `core/` dan infrastruktur HTTP/persistensi di `api/`, `services/`, dan `db/`.

> **Catatan:** Dokumen ini menggambarkan struktur aktual repo. File proposal PDF dan notebook eksplorasi tidak disimpan di repo ini.

---

## Root repo

```text
Thesis Code/
├── .github/workflows/          # CI/CD GitHub Actions
│   ├── backend-ci.yml          # test backend, Postgres integration, Docker build
│   ├── backend-deploy.yml      # build image -> GHCR -> deploy ke VPS
│   ├── frontend-ci.yml         # lint, test, build frontend
│   └── frontend-deploy.yml     # build & deploy frontend ke Vercel
├── deploy/
│   ├── docker-compose.yml      # service api + Caddy
│   ├── Caddyfile               # reverse proxy HTTPS
│   ├── setup-server.sh         # bootstrap VPS (Docker, swap, user deploy, firewall)
│   ├── .env.example            # BACKEND_IMAGE, API_DOMAIN
│   └── app.env.example         # environment runtime backend production
├── docs/
│   └── DEPLOYMENT.md           # panduan deploy Supabase/VPS/GitHub/Vercel
├── supabase/
│   ├── config.toml             # konfigurasi project Supabase CLI
│   └── migrations/
│       └── 20261217000000_initial_schema.sql
├── thesis-dss-backend/
├── thesis-dss-frontend/
├── README.md
└── project_folder_structure.md
```

`kaggle.json`, `spending_data.csv`, file `.env` lokal, `venv/`, `node_modules/`, dan `dist/` adalah artefak lokal yang di-ignore dan tidak boleh di-commit.

---

## Repo 1: Backend (`thesis-dss-backend/`)

```text
thesis-dss-backend/
├── app/
│   ├── main.py                     # Entry point FastAPI, lifespan, CORS, registrasi router
│   ├── config.py                   # Settings dari env + validasi saat import
│   │
│   ├── api/                        # LAYER: HTTP routers (tipis, tanpa algoritma)
│   │   ├── errors.py               # ApiError, handler error, cek akses session
│   │   ├── routes_auth.py          # /api/auth (register, login, me)
│   │   ├── routes_company.py       # /api/company (profil, anggota)
│   │   ├── routes_upload.py        # /api/upload/inspect, /api/upload, /api/session
│   │   ├── routes_clustering.py    # /api/clustering (compare async, status, active, result)
│   │   ├── routes_fahp.py          # /api/fahp (calculate, calculate-hierarchy, result)
│   │   ├── routes_vikor.py         # /api/vikor (calculate, global, result, scenario)
│   │   ├── routes_sensitivity.py   # /api/sensitivity/report
│   │   ├── routes_export.py        # /api/export (excel, json)
│   │   └── routes_analysis.py      # /api/analysis (save, runs, detail, delete)
│   │
│   ├── schemas/                    # LAYER: model Pydantic request/response
│   │   ├── auth_schema.py
│   │   ├── clustering_schema.py
│   │   ├── fahp_schema.py
│   │   ├── sensitivity_schema.py
│   │   ├── upload_schema.py
│   │   └── vikor_schema.py
│   │
│   ├── services/                   # LAYER: orkestrasi (memanggil core + session/db)
│   │   ├── upload_service.py       # parse/inspect file, staging, mapping kolom -> session
│   │   ├── clustering_service.py   # pipeline RFM vs LRFM, K-Means++, silhouette
│   │   ├── clustering_job_service.py # job async untuk clustering (polling & recovery)
│   │   ├── fahp_service.py         # orkestrasi TFN, consistency, SLSQP, bobot hierarki
│   │   ├── pipeline_service.py     # helper pipeline bersama antar-service
│   │   ├── vikor_service.py        # matriks keputusan, modified VIKOR, skenario (v, beta)
│   │   ├── sensitivity_service.py  # laporan sensitivitas 121 kombinasi
│   │   └── export_service.py       # generate workbook Excel/JSON
│   │
│   ├── core/                       # LAYER: algoritma murni (tanpa FastAPI/DB)
│   │   ├── auth/
│   │   │   └── security.py         # bcrypt hashing, JWT encode/decode
│   │   ├── preprocessing/
│   │   │   ├── data_cleaning.py    # validasi, deduplikasi, filtering transaksi
│   │   │   ├── date_parsing.py     # parsing tanggal dan format
│   │   │   └── feature_extraction.py # agregasi per customer, RFM & LRFM
│   │   ├── clustering/
│   │   │   ├── kmeans_pp.py        # K-Means++ from scratch (init, assign, update, fit)
│   │   │   ├── elbow_method.py     # WCSS, pencarian range k, deteksi elbow
│   │   │   ├── silhouette_score.py # silhouette per sample/score + estimasi sampling
│   │   │   └── normalization.py    # Z-score / Min-Max + inverse transform
│   │   ├── fahp/
│   │   │   ├── tfn_conversion.py   # skala linguistik/intensitas -> TFN, reciprocal
│   │   │   ├── consistency_check.py # defuzzifikasi crisp, CR, validasi konsistensi
│   │   │   ├── objective_function.py # fungsi objektif Modified Fuzzy LLSM
│   │   │   ├── constraints.py      # 5 constraint FAHP (equality/inequality)
│   │   │   ├── defuzzification.py  # Center of Area + normalisasi bobot
│   │   │   ├── hierarchical_weights.py # agregasi bobot lintas level hierarki
│   │   │   └── slsqp/              # solver custom, dipisah agar mudah diaudit
│   │   │       ├── linarg_core.py  # LU decomposition + forward/back substitution
│   │   │       ├── gradient.py     # numerical gradient (central difference)
│   │   │       ├── bfgs.py         # BFGS Hessian update
│   │   │       ├── qp_subproblem.py # equality QP + active-set QP subproblem
│   │   │       ├── line_search.py  # backtracking Armijo + merit function
│   │   │       └── solver.py       # master loop solve_slsqp()
│   │   └── vikor/
│   │       ├── decision_matrix.py  # matriks keputusan, normalisasi, f*/f-
│   │       ├── compromise_index.py # S_i, R_i, Q_i, ranking
│   │       ├── euclidean_distance.py # jarak Euclidean ternormalisasi ke centroid
│   │       ├── modified_vikor.py   # integrasi fitness cluster, Q'_i, validasi
│   │       ├── validation.py       # acceptable advantage & stability
│   │       └── sensitivity_metric.py # TRS, Spearman, evaluasi stabilitas
│   │
│   ├── db/
│   │   ├── connection.py           # factory koneksi: SQLite atau PostgreSQL (psycopg)
│   │   ├── analysis_db.py          # schema/query companies, analysis_runs, snapshots
│   │   ├── user_db.py              # schema/query users, autentikasi
│   │   ├── metadata_repo.py        # kriteria, alternatif, matriks default dari literatur
│   │   ├── session_store.py        # session analisis in-memory + TTL
│   │   ├── staging_store.py        # cache hasil inspect upload in-memory + TTL
│   │   └── clustering_job_store.py # registry job clustering in-memory
│   │
│   └── dependencies/
│       └── auth.py                 # dependency get_current_user (Bearer JWT)
│
├── scripts/
│   └── migrate_sqlite_to_supabase.py  # import sekali jalan SQLite -> Supabase
├── tests/
│   ├── conftest.py
│   ├── test_*.py                   # API, service, auth/tenant, DB, security
│   └── core/
│       └── test_*.py               # numerical tests: clustering, FAHP, SLSQP, VIKOR
├── Dockerfile                      # image production, satu worker uvicorn
├── requirements.txt                # dependency runtime (termasuk psycopg)
├── requirements-dev.txt            # runtime + pytest + HTTP test client
├── .env.example
├── backend_roadmap_implementation.md  # status implementasi backend & frontend
├── slsqp_implementation_roadmap.md    # spesifikasi + status solver SLSQP
└── README.md
```

### Kenapa `core/` dipisah dari `services/` dan `api/`

- `api/` hanya menangani HTTP: validasi request, dependency auth, pemanggilan service, dan format error.
- `services/` mengurus orkestrasi: mengambil data dari session/database, memanggil `core/`, menyimpan hasil ke session, dan menyusun response.
- `core/` tidak tahu apa-apa soal HTTP, FastAPI, atau database. Input/output berupa array, matriks, dan struktur Python murni. Ini membuat algoritma bisa ditest terisolasi di `tests/core/` dan mudah ditunjukkan sebagai kontribusi "from scratch".

Pemisahan `core/fahp/slsqp/` per fase (linear algebra, gradient, BFGS, QP subproblem, line search, solver) sengaja dibuat agar setiap tahap solver bisa ditelusuri dan diuji sendiri.

### Database dan session store

- `DATABASE_URL` kosong → SQLite lokal (`ANALYSIS_DB_PATH`), tabel dibuat otomatis saat startup. Cocok untuk development/test.
- `DATABASE_URL` terisi → PostgreSQL/Supabase. Schema hanya berasal dari `supabase/migrations/`; aplikasi tidak membuat tabel dan akan gagal startup jika migrasi belum diterapkan.
- Query di `db/` ditulis dengan placeholder `?`; wrapper Postgres (`connection.py`) mengubahnya ke `%s`.
- Session analisis, staging upload, dan job clustering disimpan **in-memory per proses**. Production sengaja memakai satu worker uvicorn. Jangan menaikkan worker tanpa memindahkan ketiga store tersebut ke penyimpanan bersama.
- Jika mengubah schema, perbarui DDL SQLite di kode `db/` **dan** tambahkan migrasi baru di `supabase/migrations/`; jangan edit migrasi yang sudah pernah diterapkan.

### Alur pipeline backend

1. `POST /api/upload/inspect` mem-parse file sekali, membuat `staging_id`, dan mengembalikan profil kolom.
2. `POST /api/upload` memetakan kolom berdasarkan `staging_id`, membuat `session_id`; cleaning/feature extraction belum dijalankan.
3. `POST /api/clustering/compare` menjalankan job async; hasil diambil lewat `/status/{job_id}` atau `/active`.
4. `POST /api/fahp/calculate-hierarchy` menghitung bobot FAHP (default atau tree custom).
5. `POST /api/vikor/calculate` menghitung ranking per cluster; `GET /api/vikor/scenario` membaca skenario `(v, beta)` dari cache.
6. `GET /api/sensitivity/report` mengembalikan laporan sensitivitas; `GET /api/export/excel|json` mengunduh hasil.
7. `POST /api/analysis/save` menyimpan snapshot agregat ke riwayat perusahaan.

---

## Repo 2: Frontend (`thesis-dss-frontend/`)

```text
thesis-dss-frontend/
├── src/
│   ├── App.tsx                     # Route React Router + RequireAuth guard
│   ├── main.tsx                    # Entry React, BrowserRouter, ThemeProvider
│   ├── App.css
│   ├── index.css                   # Tailwind CSS v4 + tema
│   ├── assets/                     # Gambar statis
│   ├── components/
│   │   ├── clustering/
│   │   │   └── SegmentDashboard.tsx
│   │   ├── common/
│   │   │   ├── PipelineProgress.tsx
│   │   │   ├── PipelineStepper.tsx
│   │   │   └── WorkflowUI.tsx      # PageHeading, Panel, DataTable, form controls, dll.
│   │   ├── layout/
│   │   │   ├── AppLayout.tsx       # Layout aplikasi terautentikasi + navigasi
│   │   │   ├── ThemeProvider.tsx   # light/dark theme
│   │   │   ├── UploadWorkflowProvider.tsx # state upload/mapping/preview lintas halaman
│   │   │   └── uploadWorkflow.ts
│   │   └── ui/                     # Primitive UI (avatar, button, dropdown-menu, tooltip)
│   ├── lib/
│   │   ├── api.ts                  # fetch wrapper, token, error, timeout, tipe API
│   │   ├── auth.ts                 # simpan/baca/hapus token
│   │   ├── busy.ts                 # busy lock navigasi
│   │   ├── criteria.ts             # helper kriteria FAHP
│   │   └── segments.ts             # helper tampilan segmen/cluster
│   ├── pages/
│   │   ├── LoginPage.tsx           # login/register + buat/gabung perusahaan
│   │   ├── UploadPage.tsx          # upload, inspect, mapping kolom, mulai clustering
│   │   ├── ClusteringPage.tsx      # polling job, komparasi RFM/LRFM, EDA
│   │   ├── FahpPage.tsx            # editor hierarki, perbandingan, bobot, CR
│   │   ├── VikorPage.tsx           # ranking strategi per cluster + skenario
│   │   ├── SensitivityPage.tsx     # heatmap sensitivitas
│   │   ├── ExportPage.tsx          # unduh Excel/JSON + simpan ke riwayat
│   │   ├── HistoryPage.tsx         # daftar/detail/hapus run tersimpan
│   │   └── CompanySettingsPage.tsx # info perusahaan, kode join, anggota
│   └── test/
│       └── setup.ts                # setup Vitest/jsdom, mock ResizeObserver dll.
├── public/
├── index.html
├── package.json
├── package-lock.json
├── vite.config.ts                  # alias @, plugin React/Tailwind, proxy /api
├── vitest.config.ts                # envDir test terisolasi, timeout, coverage
├── eslint.config.js
├── tsconfig.json / tsconfig.app.json / tsconfig.node.json
├── vercel.json
├── components.json                 # konfigurasi komponen gaya shadcn
├── .env.example                    # VITE_API_BASE_URL=
└── README.md
```

Test diletakkan berdampingan dengan file yang diuji (`*.test.ts` / `*.test.tsx`), misalnya `ClusteringPage.test.tsx`, `FahpPage.test.tsx`, `UploadPage.test.tsx`, dan `src/lib/api.test.ts`.

### Catatan frontend

- Routing memakai `react-router-dom` di `src/App.tsx`; tidak ada folder `app/` atau `pages/` berbasis file seperti Next.js.
- `vite.config.ts` mem-proxy `/api` ke `http://localhost:8000` untuk development. Untuk backend remote, set `VITE_API_BASE_URL` di `.env.local` (atau environment Vercel).
- `vitest.config.ts` memakai `envDir` terpisah (`src/test`) supaya `.env` lokal developer tidak bocor ke test run.
- State upload (file, mapping, preview) disimpan di provider React dan tidak ditulis ke browser storage. Hanya token, data user, `session_id`, dan job id clustering (di `sessionStorage`) yang disimpan di browser.
- Axios ada di dependency, tetapi wrapper API utama memakai `fetch` di `src/lib/api.ts`.

---

## Ringkasan deployment

- **Backend** dibangun sebagai image Docker di GitHub Actions, dipush ke GHCR, lalu dijalankan di VPS dengan `deploy/docker-compose.yml` (API + Caddy). Domain HTTPS saat ini: `https://thesis-dss-nadya.duckdns.org`.
- **Frontend** dibangun dan dideploy ke Vercel oleh `.github/workflows/frontend-deploy.yml`; `VITE_API_BASE_URL` diisi origin backend.
- **Database** production adalah Supabase PostgreSQL. Terapkan migrasi remote dari root repo dengan `npx supabase db push --remote` sebelum push kode yang membutuhkan schema baru.
- Detail langkah, secret, `VPS_KNOWN_HOSTS`, pooler, dan troubleshooting ada di [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).
