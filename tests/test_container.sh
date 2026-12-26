#!/usr/bin/env bash
set -euo pipefail

docker build -f docker/Dockerfile -t financial-sentiment-api .
docker run -d --rm -p 8000:8000 --name fs-test financial-sentiment-api
trap "docker stop fs-test" EXIT

sleep 20
curl -fsS localhost:8000/health | grep -q '"status":"ok"'
curl -fsS -X POST localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"text":"Profits rose sharply"}' | grep -q '"label"'
docker exec fs-test whoami | grep -qx app
echo "container check passed"