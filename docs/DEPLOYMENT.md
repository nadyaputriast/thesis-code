# Deployment

```
Browser ──> Vercel (frontend)  ──> https://<nama>.duckdns.org ──> Caddy ──> FastAPI (Docker, VPS Sumopod)
                                                                              └──> Supabase Postgres
```

Urutan pengerjaan: Supabase (sudah) → VPS → GitHub → Vercel → push ke `main`.

## 1. VPS

1. Beli VPS, pilih **Ubuntu 24.04** (atau 22.04). Catat IP publiknya.
2. Di laptop, buat SSH key khusus deploy (tanpa passphrase, hanya untuk CI):
   ```bash
   ssh-keygen -t ed25519 -f dss-deploy -N "" -C "github-actions-deploy"
   ```
   Hasilnya `dss-deploy` (private) dan `dss-deploy.pub` (public). Jangan commit keduanya.
3. Login ke VPS sebagai root, upload dan jalankan skrip setup:
   ```bash
   scp deploy/setup-server.sh root@<IP>:/root/
   ssh root@<IP> 'bash /root/setup-server.sh "'"$(cat dss-deploy.pub)"'"'
   ```
   Skrip memasang Docker, swap 2 GB, firewall (22/80/443), fail2ban, dan user `deploy`.
4. Tes login: `ssh -i dss-deploy deploy@<IP> docker ps`.

## 2. Domain gratis (DuckDNS)

Buat subdomain di duckdns.org (mis. `dss-nadya`), arahkan ke IP VPS. Hasilnya `dss-nadya.duckdns.org`.
Port 80 dan 443 harus terbuka agar Caddy bisa mengambil sertifikat HTTPS.

## 3. File konfigurasi di server

Sebagai user `deploy`, di `/opt/thesis-dss/`:

```bash
cd /opt/thesis-dss
nano .env       # isi dari deploy/.env.example
nano app.env    # isi dari deploy/app.env.example
chmod 600 app.env
```

- `.env`: `BACKEND_IMAGE` dan `API_DOMAIN`.
- `app.env`: `JWT_SECRET_KEY`, `DATABASE_URL` (Supabase transaction pooler, port 6543), `CORS_ORIGINS` (URL Vercel kamu, https saja).

## 4. GitHub

Settings → Environments → buat environment **production** (opsional: aktifkan required reviewers).

Secrets (Settings → Secrets and variables → Actions), semuanya di environment `production`:

| Nama | Isi |
|---|---|
| `VPS_HOST` | IP VPS |
| `VPS_USER` | `deploy` |
| `VPS_PORT` | `22` (boleh kosong) |
| `VPS_SSH_KEY` | isi file `dss-deploy` (private key) |
| `VPS_KNOWN_HOSTS` | output `ssh-keyscan -t ed25519 <IP>` |
| `VERCEL_TOKEN` | Vercel → Account Settings → Tokens |
| `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID` | dari `.vercel/project.json` (langkah 5) |

Variable: `API_URL` = `https://dss-nadya.duckdns.org` (dipakai untuk health check setelah deploy).

## 5. Vercel

```bash
cd thesis-dss-frontend
npx vercel@69.5.0 link        # buat project baru; JANGAN hubungkan ke Git
cat .vercel/project.json      # orgId dan projectId untuk GitHub Secrets
```

- Di dashboard project: **Root Directory dikosongkan** (CLI dijalankan dari folder frontend).
- Settings → Environment Variables (Production): `VITE_API_BASE_URL` = `https://dss-nadya.duckdns.org` (tanpa slash di akhir).
- Karena project tidak terhubung ke Git, deploy hanya lewat workflow GitHub, jadi tidak ada deploy ganda.

## 6. Deploy

Push ke `main`. Workflow berjalan otomatis berdasarkan folder yang berubah:

- `thesis-dss-backend/**`, `deploy/**`, `supabase/**` → **Backend Deploy** (test → build image → push ke GHCR → SSH ke VPS → health check).
- `thesis-dss-frontend/**` → **Frontend Deploy** (lint/test/build → Vercel).

Deploy pertama bisa dipicu manual dari tab Actions (`workflow_dispatch`).
Setelah URL Vercel final, pastikan `CORS_ORIGINS` di `app.env` sama persis, lalu `docker compose up -d` di server.

## Migrasi database

Tidak otomatis, sengaja. Dari laptop: `npx supabase db push`. Lakukan sebelum deploy kode yang membutuhkan tabel/kolom baru.

## Operasional

```bash
cd /opt/thesis-dss
docker compose logs -f api        # log backend
docker compose ps                 # status
IMAGE_TAG=<commit-sha-lama> docker compose up -d   # rollback ke image lama
```

- Restart backend **menghapus semua session** analisis yang sedang berjalan (disimpan di RAM). Jangan deploy saat demo atau sidang.
- Satu worker uvicorn itu disengaja; jangan dinaikkan.
- Image di GHCR bersifat private secara default. Login `docker login ghcr.io` di server dilakukan otomatis oleh workflow dengan token sementara.

## Belum teruji

Yang sudah dites: test backend dan frontend, backend dalam mode production, validasi sintaks compose dan workflow. Yang belum bisa dites tanpa server/akun kamu: build image Docker, sertifikat Caddy, SSH deploy, dan Vercel.
