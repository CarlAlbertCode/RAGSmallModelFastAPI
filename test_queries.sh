#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
PYTHON_BIN="${PYTHON_BIN:-$PROJECT_DIR/.venv/bin/python}"

if [ ! -x "$PYTHON_BIN" ]; then
  if command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
  else
    echo "No Python interpreter found for JSON parsing."
    exit 1
  fi
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "curl is required but not installed."
  exit 1
fi

TEST_QUERIES=(
  "What do polar bears primarily rely on for nutrition?"
  "What role does sea ice play in polar bear survival?"
  "Why are younger polar bears more vulnerable during seasonal ice melt?"
  "What learned hunting strategy is mentioned in the document?"
  "How does the document explain the nonlinear relationship between open water and survival?"
  "Does more prey diversity guarantee better survival outcomes?"
  "Is swimming farther always worth it if more prey is available?"
  "What months define the late summer period in the document?"
  "What is the exact thermoregulation cost value in the energy equation?"
  "What is the mortality rate of younger bears?"
  "What exact Arctic regions showed improved body condition?"
  "Which species of seals are mentioned?"
)

echo "Testing ${#TEST_QUERIES[@]} queries against $BASE_URL/query/"
echo

if ! curl -fsS "$BASE_URL/docs" >/dev/null 2>&1; then
  echo "Server is not reachable at $BASE_URL."
  echo "Start it first, for example with: ./run.sh"
  exit 1
fi

for query in "${TEST_QUERIES[@]}"; do
  echo "Q: $query"

  raw_response="$(
    curl -fsS -G \
      --data-urlencode "query=$query" \
      "$BASE_URL/query/"
  )"

  answer="$(
    printf '%s' "$raw_response" | "$PYTHON_BIN" -c '
import json
import sys

payload = json.load(sys.stdin)
print(payload.get("response", ""))
'
  )"

  echo "A: $answer"
  echo
done
