# BuildingWorld Mesh Challenge M Branch

## Purpose

This branch is the model-agnostic scaffold for the BuildingWorld mesh challenge.

Default first model:

- wireframe generator: `b3_7_proto16_combo_len020_delaunay_rep_seed57_ddp2_b8_e4_20260513`
- reason: best tracked Building3D Tallinn hidden-public wireframe result so far
- mesh wrapper: convert any model's wireframe OBJ predictions into mesh OBJ files, then validate/package/evaluate them through one shared path

## Server Flow

Download the official challenge test input:

```bash
python scripts/download_buildingworld_challenge_test.py \
  --out data/challenge3_test_xyz.zip
```

Prepare the extracted xyz directory for BWFormer inference:

```bash
python scripts/prepare_buildingworld_challenge_test.py \
  --pc-root data/challenge3_test_xyz \
  --out data/processed/buildingworld_challenge3_test \
  --image-size 256 \
  --force
```

Run any wireframe model with the existing BWFormer inference wrapper, producing one OBJ per sample.

Convert wireframes to mesh OBJ:

```bash
python scripts/convert_buildingworld_wireframe_to_mesh.py \
  --wireframe-dir outputs/buildingworld_challenge3/b3_7_wireframe \
  --out outputs/buildingworld_challenge3/b3_7_mesh
```

Create a flat mesh submission zip:

```bash
python scripts/export_buildingworld_mesh_submission.py \
  --pred-dir outputs/buildingworld_challenge3/b3_7_mesh \
  --required-list data/processed/buildingworld_challenge3_test/test_list.txt \
  --out outputs/buildingworld_challenge3/b3_7_mesh_submission.zip
```

If the platform-provided evaluation dataset includes GT mesh files on the server, evaluate any model directory with:

```bash
python scripts/evaluate_buildingworld_mesh.py \
  --pred-dir outputs/buildingworld_challenge3/b3_7_mesh \
  --gt-dir data/challenge3_eval/mesh_gt \
  --list-file data/challenge3_eval/eval_list.txt \
  --out-json outputs/buildingworld_challenge3/b3_7_mesh_eval.json
```

## Notes

- The local mesh evaluator is a quick model-screening tool, not a replacement for the official metric implementation.
- The submission exporter rejects missing required IDs and OBJ files without faces.
- The same flow can evaluate PTV3, Utonia, or later models as long as their outputs are converted to either wireframe OBJ before mesh conversion or mesh OBJ before packaging/evaluation.
