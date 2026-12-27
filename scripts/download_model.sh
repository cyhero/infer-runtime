#!/usr/bin/env bash
set -euo pipefail

MODEL_ID="${1:-HuggingFaceTB/SmolLM2-135M}"
OUT_DIR="${2:-models/SmolLM2-135M}"
BASE_URL="https://huggingface.co/${MODEL_ID}/resolve/main"

mkdir -p "${OUT_DIR}"
echo "[download_model] Downloading ${MODEL_ID} into ${OUT_DIR} ..."

for f in config.json tokenizer.json tokenizer_config.json model.safetensors; do
  if [ -f "${OUT_DIR}/${f}" ]; then
    echo "  [skip] ${OUT_DIR}/${f} already exists"
  else
    echo "  [get]  ${BASE_URL}/${f}"
    curl -fL --retry 3 -o "${OUT_DIR}/${f}.tmp" "${BASE_URL}/${f}"
    mv "${OUT_DIR}/${f}.tmp" "${OUT_DIR}/${f}"
  fi
done

ls -lh "${OUT_DIR}"
echo "[download_model] Done."
