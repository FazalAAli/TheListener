#!/usr/bin/env bash
# Keep the ingest server up: restart on crash, log to server/data/server.log.
# Usage (from repo root): nix develop --command server/run.sh
cd "$(dirname "$0")"
mkdir -p data
while true; do
  echo "=== start $(date -Is)" >> data/server.log
  python3 -u ingest.py >> data/server.log 2>&1
  echo "=== exit $? $(date -Is), restarting in 5s" >> data/server.log
  sleep 5
done
