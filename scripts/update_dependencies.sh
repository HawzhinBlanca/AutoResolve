#!/usr/bin/env bash
set -euo pipefail

if ! command -v pip-compile >/dev/null 2>&1; then
  echo "pip-compile is required. Install via 'pip install pip-tools'." >&2
  exit 1
fi

pip-compile --generate-hashes \
  --output-file requirements/constraints.txt \
  requirements.txt

echo "Constraints file refreshed."
