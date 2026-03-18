#!/usr/bin/env bash
# Usage: source ./dev_env.sh
# This script must be sourced so the virtual environment stays active in your current shell.

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "Run this script with: source ./dev_env.sh"
  exit 1
fi

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${PROJECT_ROOT}/.venv"

if [[ ! -d "${VENV_DIR}" ]]; then
  echo "Creating virtual environment in ${VENV_DIR}..."
  python3 -m venv "${VENV_DIR}"
fi

# Activate in current shell.
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"

echo "Using Python: $(python -V 2>&1)"
echo "Upgrading pip..."
python -m pip install --upgrade pip

if command -v poetry >/dev/null 2>&1; then
  POETRY_CMD="$(command -v poetry)"
else
  echo "Poetry not found. Installing Poetry in the local virtual environment..."
  python -m pip install poetry
  POETRY_CMD="${VENV_DIR}/bin/poetry"
fi

echo "Using Poetry: $(${POETRY_CMD} --version)"
echo "Installing project dependencies with Poetry..."
"${POETRY_CMD}" install --no-interaction

echo "Done. Virtual environment is active."
echo "To deactivate later, run: deactivate"
