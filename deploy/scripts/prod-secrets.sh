#!/usr/bin/env bash
# First production setup: database, role and the Kubernetes Secret (run from the repo root).
#
# * Generates the passwords once into .env.prod (gitignored, mode 600) and reuses them later;
#   the owner adds CLIPMIND_GEMINI_API_KEY there (docs/deploy.md, "Klucz Gemini").
# * Creates the database + role in the shared Postgres (create-app-db on the server, password
#   on stdin) and the Secret clipmind-secrets in the namespace clipmind.
# * The Redis URL is assembled on the server from the infra-redis Secret, so the shared Redis
#   password never leaves the cluster. Nothing secret is printed or passed on a command line.
# Safe to run again (create-app-db and `kubectl apply` are idempotent).
set -euo pipefail

SERVER="${SERVER:-admin@77.216.239.177}"
NS="${NS:-clipmind}"
ENV_FILE="${ENV_FILE:-.env.prod}"
REDIS_DB="${REDIS_DB:-3}"  # JobRadar /0, Task Manager /1, KSeF Hub /2 (docs/deploy.md)
PG_HOST=postgres.infra.svc.cluster.local

if [[ ! -f "$ENV_FILE" ]]; then
  umask 077
  {
    echo "DB_PASSWORD=$(openssl rand -hex 24)"
    echo "CLIPMIND_SESSION_SECRET=$(openssl rand -hex 32)"
    echo "CLIPMIND_S3_ACCESS_KEY=clipmind"
    echo "CLIPMIND_S3_SECRET_KEY=$(openssl rand -hex 24)"
    echo "# CLIPMIND_GEMINI_API_KEY=...   (optional, docs/deploy.md: Klucz Gemini)"
  } > "$ENV_FILE"
  echo "generated $ENV_FILE"
fi
set -a; # shellcheck disable=SC1090
. "./$ENV_FILE"; set +a

printf '%s' "$DB_PASSWORD" | ssh "$SERVER" "sudo create-app-db clipmind"

{
  echo "CLIPMIND_DATABASE_URL=postgresql+asyncpg://clipmind:${DB_PASSWORD}@${PG_HOST}:5432/clipmind"
  echo "CLIPMIND_SESSION_SECRET=${CLIPMIND_SESSION_SECRET}"
  echo "CLIPMIND_S3_ACCESS_KEY=${CLIPMIND_S3_ACCESS_KEY}"
  echo "CLIPMIND_S3_SECRET_KEY=${CLIPMIND_S3_SECRET_KEY}"
  if [[ -n "${CLIPMIND_GEMINI_API_KEY:-}" ]]; then echo "CLIPMIND_GEMINI_API_KEY=${CLIPMIND_GEMINI_API_KEY}"; fi
} | ssh "$SERVER" "set -e
  rp=\$(kubectl -n infra get secret infra-redis -o jsonpath='{.data.REDIS_PASSWORD}' | base64 -d)
  kubectl create namespace $NS --dry-run=client -o yaml | kubectl apply -f - >/dev/null
  { cat; echo \"CLIPMIND_REDIS_URL=redis://:\$rp@redis.infra.svc.cluster.local:6379/${REDIS_DB}\"; } \
    | kubectl -n $NS create secret generic clipmind-secrets --from-env-file=/dev/stdin \
      --dry-run=client -o yaml | kubectl apply -f -"
echo "secret clipmind-secrets ready in namespace $NS"
