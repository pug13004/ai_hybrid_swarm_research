#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
OUTPUT_DIR="$ROOT_DIR/final_publication_bundle"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUTPUT_ZIP="swarm_ai_publication_bundle_${TIMESTAMP}.zip"

echo "[FINAL] Assembling publication bundle: ${OUTPUT_ZIP}"
mkdir -p "$OUTPUT_DIR"

FILES=(
  "papers/research_paper_swarm_ai_complete_ieee_v2.tex"
  "papers/research_paper_swarm_ai_complete_ieee_v2.pdf" # may be missing until latex compiled
  "papers/research_paper_swarm_ai_complete_arxiv.tex"
  "papers/research_paper_swarm_ai_complete_arxiv.pdf"
  "papers/research_paper_swarm_ai_complete_ieee.tex"
  "papers/presentation_swarm_ai_complete_beamer.tex"
  "papers/presentation_swarm_ai_complete_beamer.pdf"
  "papers/references.bib"
  "papers/research_paper_swarm_ai_complete.md")

for f in "${FILES[@]}"; do
  if [ -e "$ROOT_DIR/$f" ]; then
    cp -a "$ROOT_DIR/$f" "$OUTPUT_DIR/"
  else
    echo "[WARN] Missing: $f" >&2
  fi
done

echo "[FINAL] Including reproducibility bundle (if present)"
if [ -f "$ROOT_DIR/swarm_ai_repro_bundle_*.zip" ]; then
  cp "$ROOT_DIR/swarm_ai_repro_bundle_*.zip" "$OUTPUT_DIR/" 2>/dev/null || true
fi

echo "[FINAL] Creating archive ..."
cd "$OUTPUT_DIR"
if command -v zip >/dev/null 2>&1; then
  zip -r "$OUTPUT_ZIP" .
else
  tar -czf "$OUTPUT_ZIP" --exclude="$(basename $OUTPUT_ZIP)" *
fi

echo "[FINAL] Bundle created: $OUTPUT_DIR/$OUTPUT_ZIP"
