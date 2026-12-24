#!/bin/bash
set -euo pipefail
url=http://127.0.0.1:8000
curl -fsS --retry 10 --retry-connrefused --retry-delay 1 "$url/health"
curl -fsS "$url/predict" -H 'Content-Type: application/json' \
  -d '{"pressure_bar":75,"temperature_c":65,"flow_lpm":35,"vibration_mm_s":6}' |
  python -c 'import json,sys; r=json.load(sys.stdin); print(r); sys.exit(r["classification"]!="fault")'
