#!/usr/bin/env bash
set -euo pipefail

docker build -f docker/Dockerfile -t financial-sentiment-api .
docker run -d --rm -p 8000:8000 --name fs-test financial-sentiment-api
trap "docker stop fs-test" EXIT

echo "Waiting for API to become ready..."

for i in {1..30}; do
    if curl -fsS localhost:8000/health >/dev/null; then
        echo "API is ready!"
        break
    fi

    if [ "$i" -eq 30 ]; then
        echo "API failed to start within 30 seconds."
        docker logs fs-test
        exit 1
    fi

    sleep 5
done
curl -fsS localhost:8000/health | grep -q '"status":"ok"'
curl -fsS -X POST localhost:8000/predict \
  -H 'content-type: application/json' \
  -d '{"text":"Profits rose sharply"}' | grep -q '"label"'
docker exec fs-test whoami | grep -qx app
echo "container check passed"