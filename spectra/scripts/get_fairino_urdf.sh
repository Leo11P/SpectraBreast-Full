#!/usr/bin/env bash
# Kept for old notes: the cross-platform version is spectra/scripts/get_fairino_urdf.py
# (also on Windows:  uv run python spectra/scripts/get_fairino_urdf.py).
set -euo pipefail
cd "$(dirname "$0")/../.."
exec uv run python spectra/scripts/get_fairino_urdf.py "$@"
