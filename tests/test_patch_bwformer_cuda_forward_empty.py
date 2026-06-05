import importlib.util
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "patch_bwformer_cuda_forward_empty.py"
SPEC = importlib.util.spec_from_file_location("patch_bwformer_cuda_forward_empty", SCRIPT_PATH)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC is not None and SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def test_patch_cuda_text_replaces_forward_zero_fill_with_empty_allocation():
    source = "    auto output = at::zeros({batch, num_query, num_heads, channels}, value.options());\n"

    patched = MODULE.patch_cuda_text(source)

    assert "at::empty({batch, num_query, num_heads, channels}, value.options())" in patched
    assert "BWFORMER_CUDA_FORWARD_EMPTY_PATCH" in patched
    assert "at::zeros" not in patched
    assert MODULE.patch_cuda_text(patched) == patched
