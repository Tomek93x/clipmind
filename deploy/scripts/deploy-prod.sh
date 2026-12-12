#!/usr/bin/env bash
# Install or upgrade ClipMind on the server: deploy-prod.sh <image tag, e.g. sha-1a2b3c4>
set -euo pipefail
TAG="${1:?usage: deploy-prod.sh sha-<commit>}"
SERVER="${SERVER:-admin@77.216.239.177}"

ssh "$SERVER" 'rm -rf ~/clipmind-deploy && mkdir -p ~/clipmind-deploy'
scp -rq deploy/helm "$SERVER":clipmind-deploy/
ssh "$SERVER" "cd ~/clipmind-deploy && helm upgrade --install clipmind helm/clipmind -n clipmind \
  -f helm/values-prod.yaml --set image.tag=$TAG --wait --timeout 15m && kubectl -n clipmind get pods"
