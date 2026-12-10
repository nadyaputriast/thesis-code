# Struktur Folder — Backend (FastAPI) & Frontend (Next.js)

Dua repo terpisah, backend pakai layered architecture (routers → services → core), dengan pemisahan tegas antara **algoritma "from scratch"** (clustering, FAHP solver custom, VIKOR) dan **infrastruktur generik** (routing, schema, DB/session).

> **Catatan revisi:** Nomor persamaan di seluruh dokumen ini telah disinkronkan ulang dengan `Proposal_TA_Revisi_Putu_Nadya_Putri_Astina.pdf` (versi revisi). Draft folder ini awalnya ditulis sebelum proposal direvisi, sehingga sejumlah nomor persamaan bergeser (mis. fungsi objektif FAHP dulu dianggap Eq 6.12, ternyata di proposal revisi adalah Eq 6.13). File source code sudah benar secara matematis di semua tempat; masalahnya murni di sitasi nomor persamaan pada dokumen perencanaan ini.

---

## Repo 1: Backend (FastAPI)

```
dss-marketing-backend/
│
├── app/
│   ├── main.py                      # Entry point FastAPI, registrasi router
│   ├── config.py                    # Settings (env vars, session timeout, dll)
│   │
│   ├── api/                         # LAYER: Routers (HTTP interface only)
│   │   ├── __init__.py
│   │   ├── routes_upload.py         # Endpoint upload CSV/Excel transaksi
│   │   ├── routes_clustering.py     # Endpoint trigger clustering & lihat hasil
│   │   ├── routes_fahp.py           # Endpoint input kuesioner pakar & lihat bobot
│   │   ├── routes_vikor.py          # Endpoint ranking strategi per cluster
│   │   ├── routes_sensitivity.py    # Endpoint analisis sensitivitas (121 kombinasi)
│   │   └── routes_export.py         # Endpoint export CSV/Excel/JSON
│   │
│   ├── schemas/                     # LAYER: Pydantic request/response models
│   │   ├── __init__.py
│   │   ├── upload_schema.py
│   │   ├── clustering_schema.py
│   │   ├── fahp_schema.py
│   │   ├── vikor_schema.py
│   │   └── sensitivity_schema.py
│   │
│   ├── services/                    # LAYER: Business logic / orchestration
│   │   │                            # (memanggil modul "core", tidak berisi
│   │   │                            #  algoritma itu sendiri)
│   │   ├── __init__.py
│   │   ├── upload_service.py        # Orkestrasi: terima file → panggil preprocessing
│   │   ├── clustering_service.py    # Orkestrasi: panggil core/clustering, simpan hasil sesi
│   │   ├── fahp_service.py          # Orkestrasi: terima kuesioner → panggil core/fahp/slsqp/solver.py
│   │   ├── vikor_service.py         # Orkestrasi: panggil core/vikor, gabung dgn Euclidean fit
│   │   ├── sensitivity_service.py   # Orkestrasi: cache-first lookup dari stability_report yang
│   │   │                            # sudah dihitung vikor_service.py (session_store), fallback ke
│   │   │                            # sweep 121 kombinasi (v, β) sendiri kalau belum ada cache
│   │   └── export_service.py
│   │
│   ├── core/                        # LAYER: "From scratch" algorithms
│   │   │                            # (murni logika matematis, TIDAK tahu
│   │   │                            #  apa-apa soal HTTP/FastAPI)
│   │   │
│   │   ├── preprocessing/
│   │   │   ├── __init__.py
│   │   │   ├── data_cleaning.py     # Eliminasi anomali, duplikat
│   │   │   └── feature_extraction.py # Ekstraksi RFM & LRFM dari raw transaksi
│   │   │
│   │   ├── clustering/
│   │   │   ├── __init__.py
│   │   │   ├── kmeans_pp.py         # K-Means++ dari nol (smart init + Euclidean, persamaan 6.1)
│   │   │   ├── elbow_method.py      # WCSS (persamaan 6.2) & elbow point detection
│   │   │   ├── silhouette_score.py  # Silhouette score dari nol (persamaan 6.3)
│   │   │   └── normalization.py     # Z-score, inverse transform, Min-Max
│   │   │
│   │   ├── fahp/
│   │   │   ├── __init__.py
│   │   │   ├── tfn_conversion.py    # Konversi linguistik → Triangular Fuzzy Number (persamaan 6.4-6.5, Tabel 6.1)
│   │   │   ├── consistency_check.py # Defuzzifikasi CoA (6.6), Geometric Mean CR (6.7-6.12), Tabel 6.2
│   │   │   ├── objective_function.py # Persamaan 6.13 (Wang et al., Modified Fuzzy LLSM)
│   │   │   ├── constraints.py       # 5 constraint, persamaan 6.14
│   │   │   ├── slsqp/               # Solver custom — modul terpisah, supaya
│   │   │   │   ├── __init__.py      # mudah ditunjukkan sebagai bagian "from scratch"
│   │   │   │   ├── linalg_core.py   # Fase 1: LU decomposition, forward/back substitution
│   │   │   │   ├── gradient.py      # Fase 2.1: numerical_gradient (central difference)
│   │   │   │   ├── bfgs.py          # Fase 2.2: BFGS Hessian update
│   │   │   │   ├── qp_subproblem.py # Fase 3: active-set QP solver
│   │   │   │   ├── line_search.py   # Fase 4: backtracking + Armijo
│   │   │   │   └── solver.py        # Fase 5: master loop, entry point solve_slsqp()
│   │   │   ├── hierarchical_weights.py # Bobot global lintas level hierarki, persamaan 6.15
│   │   │   │                        # (hanya diperlukan jika struktur kriteria punya subkriteria)
│   │   │   └── defuzzification.py   # Center of Area (CoA), setara persamaan 6.6, normalisasi bobot akhir
│   │   │
│   │   └── vikor/
│   │       ├── __init__.py
│   │       ├── decision_matrix.py   # Konstruksi matriks X (persamaan 6.16), ekstraksi f*, f- (persamaan 6.17-6.18)
│   │       ├── compromise_index.py  # Hitung S_i, R_i, Q_i (persamaan 6.19-6.21)
│   │       ├── validation.py        # Acceptable advantage & stability check (persamaan 6.25)
│   │       ├── euclidean_distance.py # Dnorm(Vi,Cc), jarak Euclidean ternormalisasi (persamaan 6.23-6.24)
│   │       │                        # -- BUKAN cosine similarity. Draft awal folder ini pernah
│   │       │                        #    menyebut "cosine_similarity.py", itu keliru: proposal
│   │       │                        #    revisi eksplisit memakai Euclidean distance, bukan cosine.
│   │       ├── modified_vikor.py    # Integrasi Q'_i|C (persamaan 6.22)
│   │       └── sensitivity_metric.py # TRS (persamaan 6.26) & Spearman's Rank Correlation (persamaan 6.27)
│   │
│   ├── db/                          # LAYER: Persistence (metadata only, in-memory utama)
│   │   ├── __init__.py
│   │   ├── session_store.py         # In-memory session storage (RAM, auto-cleared, TTL 30 menit)
│   │   └── metadata_repo.py         # Load kriteria/alternatif default dari config
│   │
│   └── utils/
│       ├── __init__.py
│       └── validators.py
│
├── tests/                           # Unit test untuk modul core (validasi numerik)
│   ├── core/
│   │   ├── test_kmeans_pp.py
│   │   ├── test_silhouette.py
│   │   ├── test_fahp_consistency.py
│   │   ├── test_slsqp_linalg.py     # Validasi LU decomposition (checkpoint Fase 1)
│   │   ├── test_slsqp_solver.py     # Validasi Hock-Schittkowski test suite (checkpoint Fase 3)
│   │   └── test_vikor.py
│   └── conftest.py
│
├── requirements.txt
├── .env.example
└── README.md
```

### Kenapa `core/fahp/slsqp/` dipisah jadi sub-folder sendiri

Ini supaya **kontribusi "from scratch" terlihat jelas dan terpisah** dari kode infrastruktur (routing, schema). Kalau dosen/penguji mau cek "mana yang benar-benar custom", mereka tinggal buka `app/core/` — semua isinya murni algoritma matematis tanpa dependency ke FastAPI sama sekali (bisa dites berdiri sendiri, lihat folder `tests/core/`).

Pemisahan modul di dalam `slsqp/` (linalg_core, gradient, bfgs, qp_subproblem, line_search, solver) **mengikuti pembagian fase di roadmap SLSQP** — jadi progress per fase bisa langsung dipetakan ke file yang dikerjakan, dan kalau sewaktu-waktu butuh diskusi spesifik soal satu fase, tinggal tunjuk satu file.

### Catatan soal `services/` vs `core/`

- `services/` — tahu soal "request datang, panggil core, simpan ke session, return response". Boleh pakai FastAPI dependency injection, boleh pakai Pydantic model.
- `core/` — TIDAK tahu apa-apa soal HTTP. Cuma fungsi Python murni: input array/matriks, output array/matriks. Ini yang membuatnya mudah ditest terisolasi dan mudah "ditunjukkan" sebagai murni algoritma, terpisah dari rekayasa software (sesuai arahan dosen: fokus computation, bukan RPL).

---

## Repo 2: Frontend (Next.js)

```
dss-marketing-frontend/
│
├── app/                              # Next.js App Router
│   ├── layout.tsx
│   ├── page.tsx                      # Landing/dashboard utama
│   │
│   ├── upload/
│   │   └── page.tsx                  # Halaman upload transaksi
│   │
│   ├── clustering/
│   │   └── page.tsx                  # Visualisasi komparasi RFM vs LRFM, Silhouette Score
│   │
│   ├── fahp/
│   │   └── page.tsx                  # Form kuesioner pakar, hasil bobot kriteria
│   │
│   ├── vikor/
│   │   └── page.tsx                  # Ranking strategi per cluster
│   │
│   ├── sensitivity/
│   │   └── page.tsx                  # Dashboard heatmap sensitivitas (v, β)
│   │
│   └── export/
│       └── page.tsx
│
├── components/
│   ├── charts/                       # Komponen chart (recharts/chart.js)
│   │   ├── SilhouetteChart.tsx
│   │   ├── ClusterScatterPlot.tsx
│   │   ├── RankingBarChart.tsx
│   │   └── SensitivityHeatmap.tsx
│   ├── forms/
│   │   ├── UploadForm.tsx
│   │   └── ExpertQuestionnaireForm.tsx
│   └── ui/                           # Komponen generik (button, card, table, dll)
│
├── lib/
│   ├── api.ts                        # Fungsi pemanggil REST API ke backend
│   └── types.ts                      # TypeScript types (sinkron dgn Pydantic schema BE)
│
├── public/
├── package.json
├── tsconfig.json
└── README.md
```

---

## Apakah aman pakai FastAPI + Next.js?

Ya, ini kombinasi yang umum dan sudah konsisten dengan yang disebut di proposal_3 (bagian 7.4.3, Gambar 7.6 — Arsitektur Sistem). Beberapa hal yang perlu dipastikan:

1. **CORS** — karena 2 repo/2 origin berbeda (FE di domain/port beda dari BE), FastAPI perlu konfigurasi `CORSMiddleware` supaya Next.js bisa fetch API tanpa diblokir browser.
2. **Environment variable untuk API base URL** — di Next.js, simpan URL backend di `.env.local` (misal `NEXT_PUBLIC_API_URL`), supaya gampang ganti saat deploy (development vs production beda host).
3. **Session/in-memory state** — karena proposal_3 menyebutkan pemrosesan in-memory (bukan database permanen, sesuai prinsip GDPR yang disebut di 7.4.1), pastikan `session_store.py` di backend punya mekanisme cleanup otomatis (timeout 30 menit, sesuai yang sudah disebut di proposal) supaya gak ada memory leak kalau banyak sesi menumpuk.