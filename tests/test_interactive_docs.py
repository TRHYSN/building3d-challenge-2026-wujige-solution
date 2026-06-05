from pathlib import Path
import re


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OPERATIONS_ROOT = PROJECT_ROOT / "docs" / "handoffs" / "current"


def iter_operation_docs():
    return sorted(OPERATIONS_ROOT.rglob("operations/*.md"))


def test_interactive_operation_docs_do_not_terminate_shell():
    forbidden_patterns = [
        r"return\s+\d+\s+2>/dev/null\s+\|\|\s+exit\s+\d+",
        r"^\s*exit\s+\d+\s*$",
    ]
    compiled = [re.compile(pattern, re.MULTILINE) for pattern in forbidden_patterns]
    violations = []

    for path in iter_operation_docs():
        text = path.read_text(encoding="utf-8")
        for pattern in compiled:
            match = pattern.search(text)
            if match:
                violations.append(f"{path.relative_to(PROJECT_ROOT)}: {match.group(0)!r}")

    assert violations == []
