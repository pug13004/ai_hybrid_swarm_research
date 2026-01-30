#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "$0")/.." && pwd)
OUTPUT_BUNDLE="swarm_ai_repro_bundle_$(date +%Y%m%d_%H%M%S).zip"
TEMP_DIR=$(mktemp -d)

echo "[REPRO] Creating bundle: $OUTPUT_BUNDLE"

FILES=(
  "papers/research_paper_swarm_ai_complete_ieee_v2.tex"
  "papers/research_paper_swarm_ai_complete_ieee_v2.pdf"
  "papers/research_paper_swarm_ai_complete_ieee.tex"
  "papers/research_paper_swarm_ai_complete_beamer.tex"
  "papers/research_paper_swarm_ai_complete_arxiv.tex"
  "papers/presentation_swarm_ai_complete_beamer.pdf"
  "papers/references.bib"
  "swarm_intelligence_results/comprehensive_swarm_results_1769730596.json"
  "swarm_intelligence_results/swarm_comparison_results_1769730732.json"
  "knowledge_base/continuous_knowledge_base_1769730350.json"
  "knowledge_base/continuous_knowledge_base_1769694340.json"
  "swarm_intelligence_framework.py"
  "swarm_integrated_agent.py"
  "multi_domain_ai_agent.py"
  "interactive_agent_interface.py"
  "templates/index.html"
  "papers/research_paper_swarm_ai_complete.md"
  "papers/research_paper_swarm_ai_complete.tex"
)

mkdir -p "$TEMP_DIR"
for f in "${FILES[@]}"; do
  if [ -e "$ROOT_DIR/$f" ]; then
    mkdir -p "$TEMP_DIR/$(dirname "$f")"
    cp -a "$ROOT_DIR/$f" "$TEMP_DIR/$f"
  else
    echo "[WARN] Missing: $f" >&2
  fi
done

# Optional runbook to guide reproducibility
echo "Run the following to reproduce the study:" > "$TEMP_DIR/README_RUNBOOK.txt"
echo "1) Re-run autonomous discovery, swarm framework, and domain tests as described in Appendix A of the paper." >> "$TEMP_DIR/README_RUNBOOK.txt"
echo "2) Use the reproducibility bundle to ensure exact command history and outputs are preserved." >> "$TEMP_DIR/README_RUNBOOK.txt"

if command -v zip >/dev/null 2>&1; then
  (cd "$TEMP_DIR" && zip -r "../$OUTPUT_BUNDLE" .)
else
  (cd "$TEMP_DIR" && tar -czf "../$OUTPUT_BUNDLE" .)
fi

echo "[REPRO] Bundle created at $OUTPUT_BUNDLE in repo root."
rm -rf "$TEMP_DIR"
