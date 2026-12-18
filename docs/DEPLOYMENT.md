# Panduan Deployment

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

Buat subdomain di duckdns.org (untuk project ini: `thesis-dss-nadya`), arahkan ke IP VPS. Hasilnya `thesis-dss-nadya.duckdns.org`.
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
- `app.env`: `JWT_SECRET_KEY`, `DATABASE_URL`, `CORS_ORIGINS` (URL Vercel kamu, `https://` saja), dan opsional `CLUSTERING_JOB_WORKERS=1`.

Catatan `DATABASE_URL`:

- Ambil dari Supabase **Connect** → Transaction pooler (port `6543`) atau Session pooler (port `5432`). Keduanya kompatibel karena backend memakai `prepare_threshold=None` (tanpa prepared statement server-side).
- Encode karakter khusus di password (`@` → `%40`, `#` → `%23`, dst.).
- Jangan pakai direct host `db.<project-ref>.supabase.co`; host itu hanya IPv6 dan bisa gagal di-resolve.
- Di production `app.env.example` memakai transaction pooler port `6543`:
  `postgresql://postgres.<project-ref>:<password>@<pooler-host>:6543/postgres?sslmode=require`.

## 4. GitHub

Settings → Environments → buat environment **production** (opsional: aktifkan required reviewers).

Secrets (Settings → Secrets and variables → Actions), semuanya di environment `production`:

| Nama | Isi |
|---|---|
| `VPS_HOST` | IP VPS |
| `VPS_USER` | `deploy` |
| `VPS_PORT` | `22` (boleh kosong) |
| `VPS_SSH_KEY` | isi lengkap file private key `dss-deploy` (termasuk baris `BEGIN`/`END`) |
| `VPS_KNOWN_HOSTS` | satu baris known_hosts untuk IP VPS: `<IP> ssh-ed25519 AAAA...` (lihat panduan di bawah) |
| `VERCEL_TOKEN` | Vercel → Account Settings → Tokens |
| `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID` | dari `.vercel/project.json` (langkah 5) |

Variable: `API_URL` = `https://thesis-dss-nadya.duckdns.org` (dipakai untuk health check setelah deploy).

### Mengisi `VPS_KNOWN_HOSTS` dengan benar

Nilai secret adalah **satu baris known_hosts**, bukan fingerprint saja dan bukan private key. Workflow menulis secret ini apa adanya ke `~/.ssh/known_hosts`, lalu `scp`/`ssh` mencocokkan host key server dengan baris tersebut.

Di Linux/macOS/WSL:

```bash
ssh-keyscan -p 22 -t ed25519 <IP> > known_hosts_vps
cat known_hosts_vps
ssh-keygen -lf known_hosts_vps    # cek fingerprint
```

Di Windows, `ssh-keyscan` bawaan OpenSSH 9.5 bisa gagal dengan error KEX `sntrup761x25519-sha512@openssh.com` atau menghasilkan output kosong. Jangan menganggap output kosong sebagai host tidak punya key. Gunakan salah satu cara berikut:

```powershell
# Opsi 1: jalankan ssh-keyscan versi Alpine lewat Docker
docker run --rm alpine:3.20 sh -c "apk add --no-cache openssh-client >/dev/null && ssh-keyscan -p 22 -t ed25519 <IP>"
```

```bash
# Opsi 2: ambil public host key langsung dari VPS (login sebagai root),
# lalu tempel dengan format "<IP> <isi file>"
cat /etc/ssh/ssh_host_ed25519_key.pub
```

Verifikasi fingerprint sebelum menyimpan secret (harus sama dengan fingerprint server):

```bash
ssh-keygen -lf known_hosts_vps
```

Untuk VPS saat ini (`149.41.194.83`), baris known_hosts yang sudah diverifikasi adalah:

```text
149.41.194.83 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIDwsGL3hlGDanrxQk9THePl125Y0hhrh0X2eeQNSfKZ9
```

Fingerprint-nya `SHA256:T5TzhHB7uLAG5b/z4JIzX+nXEEXawHSUNoMsjg3grsI`. Baris ini hanya berlaku untuk VPS tersebut; buat ulang jika VPS di-install ulang atau host key-nya diganti. Jangan menyimpan private key di dokumen atau repo.

## 5. Vercel

```bash
cd thesis-dss-frontend
npx vercel@69.5.0 link        # buat project baru; JANGAN hubungkan ke Git
cat .vercel/project.json      # orgId dan projectId untuk GitHub Secrets
```

- Di dashboard project: **Root Directory dikosongkan** (CLI dijalankan dari folder frontend).
- Settings → Environment Variables (Production): `VITE_API_BASE_URL` = `https://thesis-dss-nadya.duckdns.org` (tanpa slash di akhir).
- Karena project tidak terhubung ke Git, deploy hanya lewat workflow GitHub, jadi tidak ada deploy ganda.

## 6. Deploy

Push ke `main`. Workflow berjalan otomatis berdasarkan folder yang berubah:

- `thesis-dss-backend/**`, `deploy/**`, `supabase/**` → **Backend Deploy** (test → build image → push ke GHCR → SSH ke VPS → health check).
- `thesis-dss-frontend/**` → **Frontend Deploy** (lint/test/build → Vercel).

Deploy pertama bisa dipicu manual dari tab Actions (`workflow_dispatch`).
Setelah URL Vercel final, pastikan `CORS_ORIGINS` di `app.env` sama persis, lalu `docker compose up -d` di server.

## Migrasi database

Tidak otomatis, sengaja. Supabase CLI versi ini menjadikan database **local** sebagai target default, jadi dari root repo jalankan:

```bash
npx supabase login
npx supabase link --project-ref <project-ref>
npx supabase db push --remote --dry-run   # preview
npx supabase db push --remote             # apply ke project Supabase
```

Lakukan migrasi **sebelum** push kode backend yang membutuhkan tabel/kolom baru. Backend production memverifikasi enam tabel (`companies`, `users`, `analysis_runs`, `cluster_snapshots`, `ranking_snapshots`, `fahp_weight_snapshots`) saat startup dan sengaja gagal start jika migrasi belum diterapkan. Push perubahan `supabase/**` memicu workflow deploy backend, tetapi tidak menjalankan migrasi otomatis.

Rollback image tidak me-rollback schema database; siapkan migrasi maju atau backup sebelum perubahan yang merusak kompatibilitas.

Untuk memindahkan data lokal `analysis_history.db` sekali saja, lihat
[`thesis-dss-backend/scripts/migrate_sqlite_to_supabase.py`](../thesis-dss-backend/scripts/migrate_sqlite_to_supabase.py)
dan bagian "One-off SQLite import" di README backend.

## Operasional

```bash
cd /opt/thesis-dss
docker compose logs -f api        # log backend
docker compose ps                 # status
IMAGE_TAG=<commit-sha-lama> docker compose up -d   # rollback ke image lama
```

- Restart backend **menghapus semua session** analisis, staged upload, dan clustering job yang sedang berjalan (disimpan di RAM). Jangan deploy saat demo atau sidang.
- Satu worker uvicorn itu disengaja; jangan dinaikkan tanpa memindahkan session/staging/job store ke shared storage.
- Image di GHCR bersifat private secara default. Login `docker login ghcr.io` di server dilakukan otomatis oleh workflow dengan token sementara.
- 404 `/api/clustering/active` dengan code `no_active_job` dan 404 `/api/vikor/result` dengan code `result_not_ready` adalah respons normal bila belum ada job/ hasil di session.

## Status verifikasi

Sudah diverifikasi:

- Health check production `GET https://thesis-dss-nadya.duckdns.org/health` mengembalikan `{"status":"ok","app":"thesis-dss-backend","version":"0.1.0"}`.
- Backend berjalan dengan `ENVIRONMENT=production` dan Supabase PostgreSQL (startup menolak produksi tanpa `DATABASE_URL`).
- Workflow GitHub Actions untuk CI/deploy backend dan frontend sudah terpasang; image backend dibangun dan dijalankan di VPS di belakang Caddy HTTPS.
- Test backend dan frontend berjalan di CI.

Tetap dicek manual saat mengubah deployment:

- Terapkan migrasi remote sebelum push kode yang bergantung pada schema baru.
- Pastikan `CORS_ORIGINS` di `app.env` sama persis dengan origin Vercel production (HTTPS, tanpa trailing slash).
- Backup database dan volume Caddy sebelum perubahan besar; rollback image tidak mengembalikan data/schema.
