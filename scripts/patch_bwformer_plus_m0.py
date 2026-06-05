#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


M0_EDGE_CANDIDATE_MARKER = "BWFORMER_PLUS_M0_EDGE_CANDIDATE_PATCH"
M0_CORNER_TOPK_MARKER = "BWFORMER_PLUS_M0_CORNER_TOPK_PATCH"


def patch_edge_candidate_multiplier_text(text: str) -> str:
    if M0_EDGE_CANDIDATE_MARKER in text:
        return text

    old = "            num_candidates = corner_nums[b_i] * 3\n"
    new = (
        "            # BWFormer++ M0: honor caller-provided max_candidates instead of\n"
        "            # hard-coding a 3x corner multiplier. "
        f"{M0_EDGE_CANDIDATE_MARKER}\n"
        "            num_candidates = int(max_candidates[b_i].item())\n"
    )
    if old not in text:
        raise ValueError("edge candidate multiplier pattern not found")
    return text.replace(old, new, 1)


def patch_corner_random_choice_text(text: str) -> str:
    if M0_CORNER_TOPK_MARKER in text:
        return text

    old = (
        "    if pred_corners.shape[0] > max_corner_num:\n"
        "        indices = np.random.choice(pred_corners.shape[0], max_corner_num, replace=False)\n"
        "        pred_corners = pred_corners[indices]\n"
    )
    new = (
        "    if pred_corners.shape[0] > max_corner_num:\n"
        "        scores = preds[local_maximas]\n"
        "        order = np.argsort(-scores, kind='stable')\n"
        "        pred_corners = pred_corners[order[:max_corner_num]]"
        f"  # {M0_CORNER_TOPK_MARKER}\n"
    )
    if old not in text:
        raise ValueError("corner random-choice truncation pattern not found")
    return text.replace(old, new, 1)


def patch_file(path: Path, patcher) -> bool:
    original = path.read_text(encoding="utf-8")
    patched = patcher(original)
    if patched == original:
        return False
    path.write_text(patched, encoding="utf-8")
    return True


def patch_bwformer_tree(bwformer_root: Path) -> list[Path]:
    edge_path = bwformer_root / "models" / "edge_models.py"
    if not edge_path.exists():
        raise FileNotFoundError(edge_path)

    changed: list[Path] = []
    if patch_file(edge_path, patch_edge_candidate_multiplier_text):
        changed.append(edge_path)
    for path in [bwformer_root / "train.py", bwformer_root / "infer.py"]:
        if not path.exists():
            raise FileNotFoundError(path)
        if patch_file(path, patch_corner_random_choice_text):
            changed.append(path)
    return changed


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply low-risk BWFormer++ M0 patches to an official BWFormer checkout.")
    parser.add_argument("bwformer_root", type=Path)
    args = parser.parse_args()

    changed = patch_bwformer_tree(args.bwformer_root)
    if changed:
        for path in changed:
            print(f"patched: {path}")
    else:
        print(f"already patched: {args.bwformer_root}")


if __name__ == "__main__":
    main()
