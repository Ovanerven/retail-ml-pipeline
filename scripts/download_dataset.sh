#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="${1:-data/raw}"
mkdir -p "$OUT_DIR"

# UCI ML Repository (Online Retail II)
FILE_URL="https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
OUT_FILE="$OUT_DIR/online_retail_ii.zip"

echo "[download] Fetching dataset..."
curl -L --fail --retry 5 --retry-delay 2 -o "$OUT_FILE" "$FILE_URL"

echo "[download] Saved to: $OUT_FILE"
echo "[download] File info:"
ls -lh "$OUT_FILE"

echo "[download] Extracting..."
unzip -o "$OUT_FILE" -d "$OUT_DIR" >/dev/null

echo "[download] Extracted files:"
ls -lh "$OUT_DIR"

