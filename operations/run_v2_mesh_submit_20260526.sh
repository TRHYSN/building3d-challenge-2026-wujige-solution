#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(pwd)}"
PY="${PY:-python}"
RES="${RES:-outputs/buildingworld_challenge3}"
LOG="${LOG:-runs/buildingworld_challenge3_v2_mesh}"
DATA="${DATA:-data/processed/buildingworld_challenge3_test}"
PC="${PC:-data/challenge3_test_xyz}"
ENV_FILE="${ENV_FILE:-profiles/server.env}"

RUN_B5=mchampion_B5_v2_edges_quality_tin_20260526
OLD_B5=${RES}/mchampion_B5_raster6_edge_focal_resume_e3_e6_b6_gpu6_20260524_wireframe
NEW_B5=${RES}/${RUN_B5}_wireframe
CKPT_B5="${CKPT_B5:-checkpoints/bwformer/checkpoint_epoch_6.pth}"

mkdir -p "${LOG}/${RUN_B5}"
cd "${ROOT}"

if [[ ! -d "${OLD_B5}" ]]; then
  echo "missing old wireframe dir: ${OLD_B5}" >&2
  exit 2
fi

rm -rf "${NEW_B5}"
cp -al "${OLD_B5}" "${NEW_B5}"

{
  echo "started=$(date -Is)"
  echo "run_id=${RUN_B5}"
  echo "old_wireframe=${OLD_B5}"
  echo "new_wireframe=${NEW_B5}"
  echo "checkpoint=${CKPT_B5}"
  echo "mode=skip_infer_edges_quality_tin"
} > "${LOG}/${RUN_B5}/launcher_manifest.txt"

nohup "${PY}" -u scripts/run_buildingworld_challenge_submission.py \
  --run-id "${RUN_B5}" \
  --checkpoint "${CKPT_B5}" \
  --infer-script scripts/infer_tokyo.py \
  --python "${PY}" \
  --bwformer-root third_party/BWformer \
  --data-path "${DATA}" \
  --required-list "${DATA}/test_list.txt" \
  --roof-dir "${PC}" \
  --pc-root "${PC}" \
  --result-root "${RES}" \
  --log-root "${LOG}" \
  --env-file "${ENV_FILE}" \
  --token-key HF_TOKEN_CACHED \
  --hub-model "${RUN_B5}" \
  --submission-comment "v2 mesh B5 epoch6 edges-aware strict-quality tin-fallback reused-wireframe" \
  --quality-gate strict \
  --quality-summary "${LOG}/${RUN_B5}/mesh_quality_summary.json" \
  --fallback-on-quality-fail \
  --fallback-strategy tin \
  --skip-infer \
  --poll-interval-s 60 \
  --poll-max-attempts 90 \
  > "${LOG}/${RUN_B5}/driver.log" 2>&1 &

pid=$!
echo "${pid}" > "${LOG}/${RUN_B5}/driver.pid"
echo "PID=${pid}"
echo "LOG=${LOG}/${RUN_B5}/driver.log"
echo "OUT=${RES}/${RUN_B5}_mesh_submission.zip"
