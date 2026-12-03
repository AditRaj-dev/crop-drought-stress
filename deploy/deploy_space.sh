#!/usr/bin/env bash
# Upload the app and the two EfficientNet-B0 models to a Hugging Face Space.
# Usage (from the project root): bash deploy/deploy_space.sh <hf-user>/<space-name>
set -euo pipefail
SPACE="${1:?usage: deploy_space.sh <user>/<space>}"
for f in checkpoints/stage1_efficientnet_b0.pth checkpoints/stage2_efficientnet_b0.pth; do
  [ -f "$f" ] || { echo "missing $f - train first (docs/SETUP.md)"; exit 1; }
done
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/checkpoints"
cp -r app src requirements.txt "$STAGE/"
cp deploy/hf_space/Dockerfile deploy/hf_space/README.md "$STAGE/"
cp checkpoints/stage1_efficientnet_b0.pth checkpoints/stage2_efficientnet_b0.pth "$STAGE/checkpoints/"
find "$STAGE" -name __pycache__ -prune -exec rm -rf {} +
hf repos create "$SPACE" --type space --sdk docker --public --exist-ok
hf upload "$SPACE" "$STAGE" . --type space --commit-message "Deploy app"
echo "https://huggingface.co/spaces/$SPACE"
