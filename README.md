# Building3D Challenge 2026 - Wujige Solution

This repository contains the code used by team **Wujige** for the
Building3D Challenge based on the BuildingWorld dataset at the CVPR 2026
Workshop.

The implementation wraps the public BWFormer-style wireframe pipeline and
adds Challenge3 mesh conversion, mesh quality checks, fallback handling,
and submission packaging for BuildingWorld/Building3D OBJ outputs.

## License

This release is provided under the **Creative Commons Attribution 4.0
International License (CC BY 4.0)**, as requested by the workshop
organizers. See `LICENSE`.

## What Is Included

- `src/bwproject/`: reusable Python modules for environment handling,
  inference wrappers, BuildingWorld mesh conversion, OBJ validation, and
  submission packaging.
- `src/bwformer_plus/`: lightweight extensions used around the BWFormer
  pipeline.
- `scripts/`: command-line entrypoints for preprocessing, inference,
  mesh conversion, evaluation proxies, and challenge submission export.
- `operations/`: example shell commands for the final mesh submission
  workflow.
- `configs/`, `profiles/`, `requirements/`: configuration and dependency
  templates.
- `tests/`: regression tests for the released utilities.

The repository intentionally excludes datasets, checkpoints, run logs,
Hugging Face tokens, generated submissions, and large artifacts.

## External Dependency

The model-side inference depends on the official BWFormer codebase being
available under:

```text
third_party/BWformer
```

Use `scripts/patch_bwformer_cuda_forward_empty.py` and
`scripts/patch_bwformer_plus_m0.py` after preparing that checkout if your
runtime needs the same compatibility patches.

## Environment

Python 3.10 or 3.11 is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements/base.txt
pip install -r requirements/server.txt
```

For local CPU-only inspection, install `requirements/local.txt` instead
of `requirements/server.txt`.

Copy an environment template and edit paths locally:

```bash
cp profiles/server.env.example profiles/server.env
```

Do not commit real token or credential files.

## Challenge3 Mesh Workflow

The high-level workflow is:

1. Prepare Challenge3 input data.
2. Run BWFormer inference to produce wireframe OBJ files.
3. Convert wireframes to closed/fallback mesh OBJ files.
4. Sanitize and validate the OBJ directory.
5. Package a flat submission zip.

Representative commands:

```bash
python scripts/prepare_buildingworld_challenge_test.py --help
python scripts/infer_tokyo.py --help
python scripts/convert_buildingworld_wireframe_to_mesh.py --help
python scripts/sanitize_buildingworld_mesh_dir.py --help
python scripts/export_buildingworld_mesh_submission.py --help
```

The final integrated runner is:

```bash
python scripts/run_buildingworld_challenge_submission.py --help
```

Example operation scripts are provided in:

```text
operations/run_v2_mesh_closed_loop_20260526.sh
operations/run_v2_mesh_submit_20260526.sh
```

These scripts contain path templates from the development environment;
edit them for your own dataset, checkpoint, and output locations before
running.

## Tests

Run the released regression tests with:

```bash
pytest
```

Some tests and scripts require the external BWFormer checkout, CUDA
extensions, or challenge data paths. Dataset and checkpoint artifacts are
not included in this repository.

## Attribution

Team: Wujige

Please cite or acknowledge the BuildingWorld/Building3D Challenge and the
underlying BWFormer/BuildingWorld resources according to their respective
licenses and citation instructions.
