#!/usr/bin/env bash
# Continuously pulls newly promoted atomic checkpoints & evolution ledgers from
# gb10-direct (DICK-large v3 + EnergyNet) and gb10-1 (DICK-small/medium v3) into
# demo/artifacts/ using `--delay-updates` so `dick-native-daemon.py` hot-reloads
# upgraded weights by mtime with zero downtime or partial-read corruption.
set -u

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ART_DIR="${ROOT_DIR}/demo/artifacts"
TMP_DIR="${ART_DIR}/.rsync-tmp"
mkdir -p "${ART_DIR}" "${TMP_DIR}"

echo "[gb10-sync] Starting 24/7 atomic checkpoint sync into ${ART_DIR}..."
while true; do
  rsync -az --delay-updates --temp-dir="${TMP_DIR}" \
    "gb10-direct:~/work/dick-artifacts/dick_circuit_large.pt" \
    "gb10-direct:~/work/dick-artifacts/dick_energy_v1.pt" \
    "${ART_DIR}/" 2>/dev/null || true

  rsync -az --delay-updates --temp-dir="${TMP_DIR}" \
    "gb10-direct:~/work/dick-artifacts/dick_circuit_series_v3_large_large.json" \
    "gb10-direct:~/work/dick-artifacts/continuous_evolution_ledger.jsonl" \
    "${ART_DIR}/" 2>/dev/null || true

  rsync -az --delay-updates --temp-dir="${TMP_DIR}" \
    "gb10-1:~/work/dick-artifacts/dick_circuit_small.pt" \
    "gb10-1:~/work/dick-artifacts/dick_circuit_medium.pt" \
    "${ART_DIR}/" 2>/dev/null || true

  rsync -az --delay-updates --temp-dir="${TMP_DIR}" \
    "gb10-1:~/work/dick-artifacts/dick_circuit_series_v3_sm_med_small.json" \
    "gb10-1:~/work/dick-artifacts/dick_circuit_series_v3_sm_med_medium.json" \
    "${ART_DIR}/" 2>/dev/null || true

  sleep 90
done
