#!/usr/bin/env bash
# Upload all trained checkpoints as assets of GitHub release v1 (run after the full execution).
# Requires the GitHub CLI (gh) with write access to the repository.
set -euo pipefail
REPO="ie582-fall2026/ie582-cnn-vs-vit-tutorial"
TAG="v1"
cd "$(dirname "$0")/.."
ls checkpoints/*.pt | grep -v _quick > /tmp/ie582_assets.txt
if ! gh release view "$TAG" --repo "$REPO" >/dev/null 2>&1; then
  gh release create "$TAG" --repo "$REPO" --title "Trained checkpoints (v1)" \
    --notes "Checkpoints of every model trained in the tutorial notebooks (RTX A6000, seed 42). The notebooks download them automatically."
fi
xargs gh release upload "$TAG" --repo "$REPO" --clobber < /tmp/ie582_assets.txt
