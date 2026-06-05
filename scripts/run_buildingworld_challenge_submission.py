#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from bwproject.buildingworld_challenge_pipeline import (  # noqa: E402
    copy_fallback_meshes,
    default_python,
    extra_args_from_json,
    fallback_strict_from_quality_gate,
    find_mesh_ids_requiring_fallback,
    has_complete_obj_set,
    load_env_file,
    read_required_ids,
    run_command,
    write_ids_file,
)
from bwproject.buildingworld_platform import (  # noqa: E402
    decode_public_score,
    parse_my_submissions_response,
    poll_latest_submission,
    post_my_submissions,
    submit_zip,
    token_fingerprint,
)
from bwproject.buildingworld_submission import validate_submission_zip, write_json  # noqa: E402
from bwproject.buildingworld_submission import scan_mesh_predictions, validate_mesh_obj  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Run challenge3 wireframe->mesh submission for one trained model")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--infer-script", required=True)
    parser.add_argument("--python", default=default_python())
    parser.add_argument("--bwformer-root", default="")
    parser.add_argument("--data-path", default="data/processed/buildingworld_challenge3_test")
    parser.add_argument("--roof-dir", default="data/challenge3_test_xyz")
    parser.add_argument("--pc-root", default="data/challenge3_test_xyz")
    parser.add_argument("--required-list", default="data/processed/buildingworld_challenge3_test/test_list.txt")
    parser.add_argument("--result-root", default="outputs/buildingworld_challenge3")
    parser.add_argument("--log-root", default="runs/buildingworld_challenge3_submissions")
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--infer-times", type=int, default=3)
    parser.add_argument("--corner-thresh", type=float, default=0.10)
    parser.add_argument("--edge-thresh", type=float, default=0.00)
    parser.add_argument("--pc-ext", default=".xyz")
    parser.add_argument("--max-failure-rate", type=float, default=0.0)
    parser.add_argument("--torch-home", default="")
    parser.add_argument("--backbone-weight-policy", default="require-cache")
    parser.add_argument("--infer-extra-args-json", default="")
    parser.add_argument("--env-file", default="")
    parser.add_argument("--base-url", default="https://buildingworld-buildingworldchallenge.hf.space")
    parser.add_argument("--token-key", default="HF_TOKEN_CACHED")
    parser.add_argument("--hub-model", required=True)
    parser.add_argument("--submission-comment", default="")
    parser.add_argument("--poll-interval-s", type=int, default=60)
    parser.add_argument("--poll-max-attempts", type=int, default=60)
    parser.add_argument("--quality-gate", choices=["off", "strict"], default="off")
    parser.add_argument("--quality-summary", default="")
    parser.add_argument("--fallback-on-quality-fail", action="store_true")
    parser.add_argument("--fallback-strategy", choices=["convex_hull", "tin", "concave_tin"], default="convex_hull")
    parser.add_argument("--skip-infer", action="store_true")
    parser.add_argument("--skip-submit", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.env_file:
        load_env_file(args.env_file)

    result_root = Path(args.result_root)
    log_dir = Path(args.log_root) / args.run_id
    wireframe_dir = result_root / f"{args.run_id}_wireframe"
    mesh_dir = result_root / f"{args.run_id}_mesh"
    fallback_dir = result_root / f"{args.run_id}_mesh_fallback"
    zip_path = result_root / f"{args.run_id}_mesh_submission.zip"
    manifest_path = result_root / f"{args.run_id}_mesh_submission.manifest.json"
    required_ids = read_required_ids(args.required_list)
    log_dir.mkdir(parents=True, exist_ok=True)
    result_root.mkdir(parents=True, exist_ok=True)

    run_manifest = {
        "run_id": args.run_id,
        "checkpoint": args.checkpoint,
        "infer_script": args.infer_script,
        "data_path": args.data_path,
        "roof_dir": args.roof_dir,
        "required_list": args.required_list,
        "num_required": len(required_ids),
        "wireframe_dir": str(wireframe_dir),
        "mesh_dir": str(mesh_dir),
        "zip_path": str(zip_path),
    }
    write_json(log_dir / "run_manifest.json", run_manifest)

    if not args.skip_infer:
        infer_cmd = [
            args.python,
            args.infer_script,
            "--checkpoint_path",
            args.checkpoint,
            "--data_path",
            args.data_path,
            "--roof_dir",
            args.roof_dir,
            "--result_dir",
            str(wireframe_dir),
            "--image_size",
            str(args.image_size),
            "--infer_times",
            str(args.infer_times),
            "--corner_thresh",
            str(args.corner_thresh),
            "--edge_thresh",
            str(args.edge_thresh),
            "--pc_ext",
            args.pc_ext,
            "--max_failure_rate",
            str(args.max_failure_rate),
            "--backbone_weight_policy",
            args.backbone_weight_policy,
        ]
        if args.bwformer_root:
            infer_cmd.extend(["--bwformer-root", args.bwformer_root])
        if args.torch_home:
            infer_cmd.extend(["--torch_home", args.torch_home])
        infer_cmd.extend(extra_args_from_json(args.infer_extra_args_json))
        rc = run_command(infer_cmd, log_dir / "infer.log", cwd=Path(args.infer_script).resolve().parents[1])
        if rc != 0 and not has_complete_obj_set(wireframe_dir, required_ids):
            return rc
        if rc != 0:
            write_json(
                log_dir / "infer_nonzero_continued.json",
                {"exit_code": rc, "reason": "required_obj_outputs_exist", "num_required": len(required_ids)},
            )

    convert_cmd = [
        args.python,
        str(ROOT / "scripts" / "convert_buildingworld_wireframe_to_mesh.py"),
        "--wireframe-dir",
        str(wireframe_dir),
        "--out",
        str(mesh_dir),
        "--pc-root",
        args.pc_root,
    ]
    rc = run_command(convert_cmd, log_dir / "mesh_convert.log", cwd=ROOT)
    if rc != 0:
        return rc

    strict_quality = fallback_strict_from_quality_gate(args.quality_gate)
    if strict_quality or args.quality_summary:
        predictions = scan_mesh_predictions(mesh_dir)
        quality_rows = [
            validate_mesh_obj(predictions[sample_id], strict=strict_quality)
            for sample_id in required_ids
            if sample_id in predictions
        ]
        quality_summary = {
            "quality_gate": args.quality_gate,
            "num_required": len(required_ids),
            "num_checked": len(quality_rows),
            "num_failed": sum(1 for row in quality_rows if not row["ok"]),
            "rows": quality_rows,
        }
        write_json(Path(args.quality_summary) if args.quality_summary else log_dir / "mesh_quality_summary.json", quality_summary)

    fallback_ids = find_mesh_ids_requiring_fallback(
        mesh_dir,
        required_ids,
        strict=bool(strict_quality and args.fallback_on_quality_fail),
    )
    write_json(log_dir / "fallback_ids.json", {"fallback_ids": fallback_ids, "num_fallback": len(fallback_ids)})
    if fallback_ids:
        ids_file = log_dir / "fallback_ids.txt"
        write_ids_file(ids_file, fallback_ids)
        fallback_cmd = [
            args.python,
            str(ROOT / "scripts" / "create_buildingworld_mesh_fallback.py"),
            "--pc-root",
            args.pc_root,
            "--out",
            str(fallback_dir),
            "--ids",
            str(ids_file),
            "--summary",
            str(log_dir / "fallback_summary.json"),
            "--strategy",
            args.fallback_strategy,
        ]
        rc = run_command(fallback_cmd, log_dir / "fallback.log", cwd=ROOT)
        if rc != 0:
            return rc
        write_json(log_dir / "fallback_copy.json", copy_fallback_meshes(fallback_dir, mesh_dir, fallback_ids))

    export_cmd = [
        args.python,
        str(ROOT / "scripts" / "export_buildingworld_mesh_submission.py"),
        "--pred-dir",
        str(mesh_dir),
        "--required-list",
        args.required_list,
        "--out",
        str(zip_path),
        "--manifest",
        str(manifest_path),
    ]
    rc = run_command(export_cmd, log_dir / "export_zip.log", cwd=ROOT)
    if rc != 0:
        return rc

    zip_validation = validate_submission_zip(zip_path, required_ids=required_ids)
    write_json(log_dir / "zip_validation.json", zip_validation)
    if not zip_validation["ok"]:
        print(json.dumps({"ok": False, "reason": "zip_validation_failed", "zip_validation": zip_validation}, indent=2))
        return 2

    if args.skip_submit:
        print(json.dumps({"ok": True, "submitted": False, "zip_path": str(zip_path), "log_dir": str(log_dir)}, indent=2))
        return 0

    token = os.environ.get(args.token_key, "").strip()
    if not token:
        raise SystemExit(f"missing token env key: {args.token_key}")
    pre = post_my_submissions(args.base_url, token)
    write_json(log_dir / "pre_my_submissions.json", pre)
    write_json(log_dir / "token_fingerprint.json", {"token_key": args.token_key, "fingerprint": token_fingerprint(token)})
    submit_payload = submit_zip(args.base_url, token, zip_path, args.hub_model, args.submission_comment)
    write_json(log_dir / "submit_response.json", submit_payload)

    parsed_after_submit = parse_my_submissions_response(post_my_submissions(args.base_url, token))
    latest = parsed_after_submit["latest"] if isinstance(parsed_after_submit["latest"], dict) else None
    submission_id = latest.get("submission_id") if latest else None
    poll_rows = poll_latest_submission(
        args.base_url,
        token,
        submission_id=submission_id,
        poll_interval_s=args.poll_interval_s,
        poll_max_attempts=args.poll_max_attempts,
    )
    write_json(log_dir / "poll.json", poll_rows)
    latest = poll_rows[-1]["latest"] if poll_rows else latest
    write_json(log_dir / "latest.json", latest or {})
    print(
        json.dumps(
            {
                "ok": True,
                "status": latest.get("status") if isinstance(latest, dict) else None,
                "submission_id": latest.get("submission_id") if isinstance(latest, dict) else None,
                "public_score": decode_public_score(latest if isinstance(latest, dict) else None),
                "zip_path": str(zip_path),
                "log_dir": str(log_dir),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
