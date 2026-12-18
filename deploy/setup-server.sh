#!/usr/bin/env bash
# One-time bootstrap for a fresh Ubuntu/Debian VPS. Run as root:
#   bash setup-server.sh "<ssh public key for the deploy user>"
# Safe to re-run.
set -euo pipefail

if [[ $EUID -ne 0 ]]; then echo "Run as root." >&2; exit 1; fi
DEPLOY_PUBKEY="${1:-}"
if [[ -z "$DEPLOY_PUBKEY" ]]; then
  echo "Usage: $0 \"<ssh public key>\"" >&2; exit 1
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y ca-certificates curl ufw fail2ban

# --- Docker (official convenience script) ---
if ! command -v docker >/dev/null; then
  curl -fsSL https://get.docker.com | sh
fi

# --- 2 GB swap: pandas/openpyxl can spike on large uploads ---
if ! swapon --show | grep -q /swapfile; then
  fallocate -l 2G /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  grep -q '^/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

# --- deploy user (no password, docker access, key only) ---
if ! id deploy >/dev/null 2>&1; then
  adduser --disabled-password --gecos "" deploy
fi
usermod -aG docker deploy
install -d -m 700 -o deploy -g deploy /home/deploy/.ssh
touch /home/deploy/.ssh/authorized_keys
grep -qxF "$DEPLOY_PUBKEY" /home/deploy/.ssh/authorized_keys || echo "$DEPLOY_PUBKEY" >> /home/deploy/.ssh/authorized_keys
chown deploy:deploy /home/deploy/.ssh/authorized_keys
chmod 600 /home/deploy/.ssh/authorized_keys

install -d -m 750 -o deploy -g deploy /opt/thesis-dss

# --- firewall ---
ufw allow 22/tcp
ufw allow 80/tcp
ufw allow 443/tcp
ufw --force enable

systemctl enable --now fail2ban

echo
echo "Done. Next: create /opt/thesis-dss/app.env and /opt/thesis-dss/.env (see deploy/*.example)."
echo "Password SSH login is NOT disabled by this script; do that yourself once key login works."
