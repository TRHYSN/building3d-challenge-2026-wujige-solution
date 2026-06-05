from pathlib import Path

from bwproject.env import load_settings


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_load_settings_derives_paths_from_project_root(monkeypatch, tmp_path):
    project_root = tmp_path / "bww"
    project_root.mkdir()

    monkeypatch.setenv("BW_PROJECT_ROOT", str(project_root))
    monkeypatch.delenv("BW_DATA_ROOT", raising=False)
    monkeypatch.delenv("BW_RAW_ROOT", raising=False)
    monkeypatch.delenv("BW_EXTERNAL_ROOT", raising=False)
    monkeypatch.delenv("BW_PROCESSED_ROOT", raising=False)
    monkeypatch.delenv("BW_RUNS_ROOT", raising=False)
    monkeypatch.delenv("BW_REPORTS_ROOT", raising=False)
    monkeypatch.delenv("BW_PROFILE", raising=False)
    monkeypatch.delenv("BW_DEVICE", raising=False)

    settings = load_settings()

    assert settings.project_root == project_root.resolve()
    assert settings.data_root == project_root / "data"
    assert settings.raw_root == project_root / "data" / "raw"
    assert settings.external_root == project_root / "data" / "external"
    assert settings.processed_root == project_root / "data" / "processed"
    assert settings.runs_root == project_root / "runs"
    assert settings.reports_root == project_root / "reports"
    assert settings.profile == "local"
    assert settings.device == "cpu"


def test_load_settings_respects_explicit_overrides(monkeypatch, tmp_path):
    project_root = tmp_path / "workspace"
    data_root = tmp_path / "data-root"
    processed_root = tmp_path / "processed-root"

    monkeypatch.setenv("BW_PROJECT_ROOT", str(project_root))
    monkeypatch.setenv("BW_DATA_ROOT", str(data_root))
    monkeypatch.setenv("BW_PROCESSED_ROOT", str(processed_root))
    monkeypatch.setenv("BW_PROFILE", "server")
    monkeypatch.setenv("BW_DEVICE", "cuda")

    settings = load_settings()

    assert settings.data_root == data_root.resolve()
    assert settings.processed_root == processed_root.resolve()
    assert settings.profile == "server"
    assert settings.device == "cuda"
    assert settings.raw_root == data_root / "raw"


def test_current_handoff_entrypoints_exist_and_are_referenced():
    spec = PROJECT_ROOT / "docs" / "spec.md"
    current_readme = PROJECT_ROOT / "docs" / "handoffs" / "current" / "README.md"
    p1_readme = PROJECT_ROOT / "docs" / "handoffs" / "current" / "p1" / "README.md"
    p1_phase_spec = PROJECT_ROOT / "docs" / "handoffs" / "current" / "p1" / "p1_phase_spec.md"
    p1_phase_plan = PROJECT_ROOT / "docs" / "handoffs" / "current" / "p1" / "p1_phase_plan.md"
    p1_round = PROJECT_ROOT / "docs" / "handoffs" / "current" / "p1" / "operations" / "p1_0_tokyo_data_inspection_preprocess_smoke.md"
    server_protocol = PROJECT_ROOT / "docs" / "project_notes" / "server_run_protocol.md"
    legacy_runbook = PROJECT_ROOT / "docs" / "runbook.md"
    legacy_runbooks = PROJECT_ROOT / "docs" / "runbooks"
    legacy_operations = PROJECT_ROOT / "docs" / "operations"

    assert spec.exists()
    assert current_readme.exists()
    assert p1_readme.exists()
    assert p1_phase_spec.exists()
    assert p1_phase_plan.exists()
    assert p1_round.exists()
    assert server_protocol.exists()
    assert not legacy_runbook.exists()
    assert not legacy_runbooks.exists()
    assert not legacy_operations.exists()

    current_readme_text = current_readme.read_text(encoding="utf-8")
    p1_readme_text = p1_readme.read_text(encoding="utf-8")
    p1_round_text = p1_round.read_text(encoding="utf-8")
    spec_text = spec.read_text(encoding="utf-8")
    docs_readme = (PROJECT_ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    agents = (PROJECT_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    claude = (PROJECT_ROOT / "CLAUDE.md").read_text(encoding="utf-8")
    p1_entries = sorted(path.name for path in p1_readme.parent.iterdir())

    assert "docs/spec.md" in docs_readme
    assert "docs/project_notes/server_run_protocol.md" in docs_readme
    assert "docs/handoffs/current/README.md" in docs_readme
    assert "docs/handoffs/current/p1/README.md" in docs_readme
    assert "docs/handoffs/current/p1/p1_phase_spec.md" in docs_readme
    assert "docs/handoffs/current/p1/p1_phase_plan.md" in docs_readme

    assert "docs/spec.md" in agents
    assert "docs/project_notes/server_run_protocol.md" in agents
    assert "docs/handoffs/current/README.md" in agents

    assert "docs/spec.md" in claude
    assert "docs/project_notes/server_run_protocol.md" in claude
    assert "docs/handoffs/current/README.md" in claude

    assert p1_entries == ["README.md", "operations", "p1_phase_plan.md", "p1_phase_spec.md"]
    assert "p1_summary" not in current_readme_text
    assert "p1_summary" not in p1_readme_text
    assert "analysis/README" not in p1_readme_text
    assert "## One Server One-Click" in p1_round_text
    assert "### `p1`" in spec_text
    assert "### `p2`" in spec_text
    assert "### `p3`" in spec_text
    assert "### `p4`" in spec_text
    assert "### `p5`" in spec_text
    assert "p1_phase_spec.md" in current_readme_text
    assert "p1_phase_plan.md" in current_readme_text
    assert "docs/handoffs/current/p1/operations/p1_0_tokyo_data_inspection_preprocess_smoke.md" in current_readme_text
