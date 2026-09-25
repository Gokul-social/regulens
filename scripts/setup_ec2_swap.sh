#!/usr/bin/env bash
# Adds a swap file on a fresh EC2 instance. A t3.micro/t2.micro has only
# 1GB of RAM, and this app's reranker (sentence-transformers + torch,
# loaded once at container startup) plus Postgres running on the same box
# leaves very little headroom — without swap, a burst of concurrent
# requests is a likely OOM-kill, not just slow. Swap doesn't fix the
# underlying RAM shortage, but it turns "the container gets killed" into
# "requests get slow," which is the trade you're making by choosing the
# free-tier instance size over a paid one with more memory.
#
# Idempotent: safe to re-run; does nothing if the swap file already exists
# and is active.
#
# Usage (on the EC2 instance itself, as a user with sudo):
#   sudo bash scripts/setup_ec2_swap.sh [size_in_gb]
set -euo pipefail

SWAP_FILE="/swapfile"
SWAP_SIZE_GB="${1:-2}"

if [ "$(id -u)" -ne 0 ]; then
  echo "Run as root (sudo bash $0 [size_in_gb])" >&2
  exit 1
fi

if swapon --show=NAME --noheadings | grep -qx "$SWAP_FILE"; then
  echo "Swap already active at $SWAP_FILE — nothing to do."
  exit 0
fi

if [ -f "$SWAP_FILE" ]; then
  echo "Found $SWAP_FILE on disk but not active as swap; re-activating it."
else
  echo "Creating a ${SWAP_SIZE_GB}GB swap file at $SWAP_FILE..."
  # fallocate is fast but unsupported on some filesystems (e.g. certain
  # EC2 instance-store setups); dd is the safe universal fallback.
  fallocate -l "${SWAP_SIZE_GB}G" "$SWAP_FILE" 2>/dev/null || \
    dd if=/dev/zero of="$SWAP_FILE" bs=1M count="$((SWAP_SIZE_GB * 1024))" status=progress
  chmod 600 "$SWAP_FILE"
  mkswap "$SWAP_FILE"
fi

swapon "$SWAP_FILE"

if ! grep -q "^$SWAP_FILE " /etc/fstab 2>/dev/null; then
  echo "$SWAP_FILE none swap sw 0 0" >> /etc/fstab
  echo "Added $SWAP_FILE to /etc/fstab so it survives a reboot."
fi

# A lower swappiness keeps the kernel from swapping proactively (which
# would slow down the API under normal, non-memory-pressure conditions)
# and reserves swap for genuine memory pressure spikes.
sysctl -w vm.swappiness=10 >/dev/null
if ! grep -q "^vm.swappiness" /etc/sysctl.conf 2>/dev/null; then
  echo "vm.swappiness=10" >> /etc/sysctl.conf
fi

echo "Done. Current memory + swap:"
free -h
