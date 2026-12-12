#!/usr/bin/env bash
# All checks required before a commit (CLAUDE.md): lint, formatting, types, tests.
set -euo pipefail
cd "$(dirname "$0")/.."
bin=.venv/bin; [ -d .venv/Scripts ] && bin=.venv/Scripts
"$bin/ruff" check .
"$bin/ruff" format --check .
"$bin/mypy" src tests migrations
"$bin/pytest" -q -p no:warnings "$@"
