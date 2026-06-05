#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


CUDA_FORWARD_EMPTY_MARKER = "BWFORMER_CUDA_FORWARD_EMPTY_PATCH"


def patch_cuda_text(text: str) -> str:
    if CUDA_FORWARD_EMPTY_MARKER in text:
        return text

    old = "    auto output = at::zeros({batch, num_query, num_heads, channels}, value.options());\n"
    new = (
        "    auto output = at::empty({batch, num_query, num_heads, channels}, value.options());"
        f"  // {CUDA_FORWARD_EMPTY_MARKER}\n"
    )
    if old not in text:
        raise ValueError("forward output allocation pattern not found")
    return text.replace(old, new, 1)


def patch_file(path: Path) -> bool:
    original = path.read_text(encoding="utf-8")
    patched = patch_cuda_text(original)
    if patched == original:
        return False
    path.write_text(patched, encoding="utf-8")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Patch BWFormer CUDA MSDeformAttn forward allocation.")
    parser.add_argument("bwformer_root", type=Path)
    args = parser.parse_args()

    target = args.bwformer_root / "models" / "ops" / "src" / "cuda" / "ms_deform_attn_cuda.cu"
    if not target.exists():
        raise FileNotFoundError(target)
    changed = patch_file(target)
    print(f"{'patched' if changed else 'already patched'}: {target}")


if __name__ == "__main__":
    main()
