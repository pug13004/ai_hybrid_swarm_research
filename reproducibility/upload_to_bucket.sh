#!/usr/bin/env bash
set -euo pipefail

# This script uploads reproducibility artifacts to your cloud storage bucket.
# You must supply the bucket path and credentials in your CI or environment.

MASTER="final_publication_bundle/swarm_ai_publication_bundle_20260130_065256.zip"
REPRO="swarm_ai_repro_bundle_20260129_212651.zip"

BUCKET_PATH=${REPO_BUCKET_PATH:-} # e.g., s3://my-bucket/path/
if [[ -z "$BUCKET_PATH" ]]; then
  echo "ERROR: REPO_BUCKET_PATH not set. Set like: export REPO_BUCKET_PATH=s3://my-bucket/path/" >&2
  exit 1
fi

echo "Uploading master bundle to $BUCKET_PATH"
aws s3 cp "$MASTER" "$BUCKET_PATH" --acl public-read

echo "Uploading reproducibility bundle to $BUCKET_PATH"
aws s3 cp "$REPRO" "$BUCKET_PATH" --acl public-read

echo "Uploads complete."
EOF
