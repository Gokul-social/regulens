#!/bin/bash
# EC2 "user data" (cloud-init) script for a fresh Amazon Linux 2023
# t3.micro/t2.micro instance. Paste this into the "User data" field of the
# EC2 launch wizard (Advanced details section) — AWS runs it automatically,
# as root, on first boot, before you ever SSH in.
#
# It only prepares the box (Docker, Compose plugin, swap). It does NOT pull
# this app's code or set any secrets — do that after SSHing in (see
# docs/aws-ec2-deploy.md), since this script runs unattended and has no
# access to anything outside what AWS gives every instance by default.
set -euo pipefail
exec > >(tee /var/log/regulens-bootstrap.log) 2>&1
echo "=== ReguLens EC2 bootstrap: $(date -u) ==="

# --- Docker + Compose + Buildx plugins ---------------------------------------
# Amazon Linux 2023's own `docker` package is bare — it ships neither the
# Compose nor the Buildx CLI plugin, so `docker compose build` fails with
# "compose build requires buildx 0.17.0 or later" until this is installed
# too. (Confirmed the hard way: an earlier version of this script installed
# Compose but not Buildx, and the very first real deploy hit exactly this.)
dnf update -y
dnf install -y docker
systemctl enable --now docker
usermod -aG docker ec2-user

mkdir -p /usr/local/lib/docker/cli-plugins

curl -fsSL "https://github.com/docker/compose/releases/latest/download/docker-compose-linux-$(uname -m)" \
  -o /usr/local/lib/docker/cli-plugins/docker-compose
chmod +x /usr/local/lib/docker/cli-plugins/docker-compose

# Buildx's release assets embed the version in the filename (unlike
# Compose's, which don't), so there's no version-less "latest" URL to
# curl directly — resolve the real tag first, same as `docker compose
# version` would need if you were doing this by hand.
BX_ARCH="$(uname -m)"
case "$BX_ARCH" in
  x86_64) BX_ARCH="amd64" ;;
  aarch64) BX_ARCH="arm64" ;;
esac
BX_VERSION=$(curl -fsSL https://api.github.com/repos/docker/buildx/releases/latest | grep '"tag_name"' | cut -d '"' -f4)
curl -fsSL "https://github.com/docker/buildx/releases/download/${BX_VERSION}/buildx-${BX_VERSION}.linux-${BX_ARCH}" \
  -o /usr/local/lib/docker/cli-plugins/docker-buildx
chmod +x /usr/local/lib/docker/cli-plugins/docker-buildx

# --- Swap (see scripts/setup_ec2_swap.sh in the repo for the standalone,
# re-runnable version with more explanation; inlined here since this
# script runs before the repo exists on the box) ----------------------------
SWAP_FILE="/swapfile"
if ! swapon --show=NAME --noheadings 2>/dev/null | grep -qx "$SWAP_FILE"; then
  fallocate -l 2G "$SWAP_FILE" 2>/dev/null || dd if=/dev/zero of="$SWAP_FILE" bs=1M count=2048
  chmod 600 "$SWAP_FILE"
  mkswap "$SWAP_FILE"
  swapon "$SWAP_FILE"
  grep -q "^$SWAP_FILE " /etc/fstab || echo "$SWAP_FILE none swap sw 0 0" >> /etc/fstab
  sysctl -w vm.swappiness=10 >/dev/null
  grep -q "^vm.swappiness" /etc/sysctl.conf 2>/dev/null || echo "vm.swappiness=10" >> /etc/sysctl.conf
fi

echo "=== Bootstrap done. Memory/swap: ==="
free -h
echo "=== Docker: $(docker --version) ==="
echo "=== Compose: $(docker compose version) ==="
echo "=== Buildx: $(docker buildx version) ==="
echo "Next: SSH in as ec2-user and follow docs/aws-ec2-deploy.md to deploy the app."
