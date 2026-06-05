#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-$(pwd)}"
PY="${PY:-python}"
SRC_RES="${SRC_RES:-outputs/buildingworld_challenge3_source}"
RUN_ROOT="${RUN_ROOT:-outputs/buildingworld_challenge3_v2_mesh_closed_loop}"
LOG_ROOT="${LOG_ROOT:-runs/buildingworld_challenge3_v2_mesh_closed_loop}"
PC="${PC:-data/challenge3_test_xyz}"

RUN_ID=mchampion_B5_v2_mesh_closed_loop_50
OLD_WIREFRAME=${SRC_RES}/mchampion_B5_raster6_edge_focal_resume_e3_e6_b6_gpu6_20260524_wireframe
WIREFRAME_DIR=${RUN_ROOT}/${RUN_ID}_wireframe
MESH_DIR=${RUN_ROOT}/${RUN_ID}_mesh
FALLBACK_DIR=${RUN_ROOT}/${RUN_ID}_mesh_fallback
LIST_FILE=${LOG_ROOT}/${RUN_ID}/required_50.txt
ZIP_PATH=${RUN_ROOT}/${RUN_ID}_mesh_submission_test.zip
MANIFEST=${RUN_ROOT}/${RUN_ID}_mesh_submission_test.manifest.json

mkdir -p "${LOG_ROOT}/${RUN_ID}" "${RUN_ROOT}"
cd "${ROOT}"
export PYTHONPATH="${ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ ! -d "${OLD_WIREFRAME}" ]]; then
  echo "missing source wireframe dir: ${OLD_WIREFRAME}" >&2
  exit 2
fi

find "${OLD_WIREFRAME}" -maxdepth 1 -type f -name '*.obj' -printf '%f\n' | sort > "${LOG_ROOT}/${RUN_ID}/all_wireframes.txt"
head -50 "${LOG_ROOT}/${RUN_ID}/all_wireframes.txt" | sed 's/\.obj$//' > "${LIST_FILE}"
rm -rf "${WIREFRAME_DIR}" "${MESH_DIR}" "${FALLBACK_DIR}"
mkdir -p "${WIREFRAME_DIR}"
while IFS= read -r sample_id; do
  cp -al "${OLD_WIREFRAME}/${sample_id}.obj" "${WIREFRAME_DIR}/${sample_id}.obj"
done < "${LIST_FILE}"

"${PY}" scripts/convert_buildingworld_wireframe_to_mesh.py \
  --wireframe-dir "${WIREFRAME_DIR}" \
  --out "${MESH_DIR}" \
  --summary "${LOG_ROOT}/${RUN_ID}/mesh_convert_summary.json"

"${PY}" - <<PY
from pathlib import Path
from bwproject.buildingworld_challenge_pipeline import find_mesh_ids_requiring_fallback, write_ids_file, read_required_ids
ids = read_required_ids("${LIST_FILE}")
bad = find_mesh_ids_requiring_fallback("${MESH_DIR}", ids, strict=True)
write_ids_file("${LOG_ROOT}/${RUN_ID}/fallback_ids.txt", bad)
Path("${LOG_ROOT}/${RUN_ID}/fallback_count.txt").write_text(str(len(bad)) + "\\n", encoding="utf-8")
print({"num_required": len(ids), "num_quality_fallback": len(bad)})
PY

if [[ -s "${LOG_ROOT}/${RUN_ID}/fallback_ids.txt" ]]; then
  "${PY}" scripts/create_buildingworld_mesh_fallback.py \
    --pc-root "${PC}" \
    --out "${FALLBACK_DIR}" \
    --ids "${LOG_ROOT}/${RUN_ID}/fallback_ids.txt" \
    --summary "${LOG_ROOT}/${RUN_ID}/fallback_summary.json" \
    --strategy tin
  while IFS= read -r sample_id; do
    cp "${FALLBACK_DIR}/${sample_id}.obj" "${MESH_DIR}/${sample_id}.obj"
  done < "${LOG_ROOT}/${RUN_ID}/fallback_ids.txt"
fi

"${PY}" scripts/export_buildingworld_mesh_submission.py \
  --pred-dir "${MESH_DIR}" \
  --required-list "${LIST_FILE}" \
  --out "${ZIP_PATH}" \
  --manifest "${MANIFEST}"

"${PY}" - <<PY
from pathlib import Path
from bwproject.buildingworld_submission import validate_submission_zip, validate_mesh_obj, scan_mesh_predictions, write_json
ids = [line.strip() for line in Path("${LIST_FILE}").read_text().splitlines() if line.strip()]
preds = scan_mesh_predictions("${MESH_DIR}")
rows = [validate_mesh_obj(preds[sample_id], strict=True) for sample_id in ids]
summary = {
    "run_id": "${RUN_ID}",
    "num_required": len(ids),
    "zip": validate_submission_zip("${ZIP_PATH}", required_ids=ids),
    "num_strict_ok": sum(1 for row in rows if row["ok"]),
    "num_strict_failed": sum(1 for row in rows if not row["ok"]),
    "quality_rows": rows,
}
write_json("${LOG_ROOT}/${RUN_ID}/closed_loop_summary.json", summary)
print(summary["zip"])
print({"num_strict_ok": summary["num_strict_ok"], "num_strict_failed": summary["num_strict_failed"]})
PY

echo "DONE"
echo "summary=${LOG_ROOT}/${RUN_ID}/closed_loop_summary.json"
echo "zip=${ZIP_PATH}"
