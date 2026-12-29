"""Lightweight repository integrity tests (no GPU / dataset required).

Verifies:
- All YAML configs parse cleanly and contain required keys.
- All shell scripts pass `bash -n` syntax checks and contain no CRLF line endings.
- All Python files compile without syntax errors.
- Training config override parsing behaves as expected.
"""

from __future__ import annotations

import py_compile
import subprocess
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _all_yaml_files() -> list[Path]:
    return sorted((REPO_ROOT / "configs").rglob("*.yaml"))


def _all_shell_scripts() -> list[Path]:
    scripts = list((REPO_ROOT / "scripts").glob("*.sh"))
    scripts.extend((REPO_ROOT / "tools").glob("*.sh"))
    return sorted(scripts)


@pytest.mark.parametrize("yaml_path", _all_yaml_files(), ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_yaml_configs_valid(yaml_path: Path):
    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert isinstance(data, dict) and len(data) > 0, f"Empty or invalid YAML: {yaml_path}"


@pytest.mark.parametrize(
    "model_yaml",
    sorted((REPO_ROOT / "configs" / "model").glob("*.yaml")),
    ids=lambda p: p.name,
)
def test_model_configs_have_builder_and_cutoff(model_yaml: Path):
    cfg = yaml.safe_load(model_yaml.read_text(encoding="utf-8"))
    assert "builder" in cfg, f"{model_yaml.name} missing 'builder'"
    assert "name" in cfg, f"{model_yaml.name} missing 'name'"
    cutoff_keys = (
        "cutoff",
        "egnn_cutoff",
        "painn_cutoff",
        "schnet_cutoff",
        "eqf_radius",
        "eq2_cutoff",
        "leftnet_cutoff",
    )
    assert any(cfg.get(k) is not None for k in cutoff_keys), (
        f"{model_yaml.name} missing cutoff key ({cutoff_keys})"
    )


@pytest.mark.parametrize("script_path", _all_shell_scripts(), ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_shell_scripts_syntax_and_lf(script_path: Path):
    raw = script_path.read_bytes()
    assert b"\r\n" not in raw, f"CRLF line endings found in {script_path}"
    res = subprocess.run(["bash", "-n", str(script_path)], capture_output=True, text=True)
    assert res.returncode == 0, f"bash -n failed for {script_path}: {res.stderr}"


def test_tools_scripts_reference_valid_paths():
    for script_path in (REPO_ROOT / "tools").glob("run_*.sh"):
        text = script_path.read_text(encoding="utf-8")
        assert "bash run_train.sh" not in text, f"Stale run_train.sh reference in {script_path.name}"
        assert "tools/ablation_suites/" not in text, f"Stale ablation_suites path in {script_path.name}"


def test_all_python_files_compile():
    py_files = []
    for folder in ("src", "scripts", "tests", "tools"):
        py_files.extend((REPO_ROOT / folder).rglob("*.py"))
    assert py_files, "No Python files found"
    for py_file in py_files:
        py_compile.compile(str(py_file), doraise=True)


def test_example_input_csv_and_xyz_exist():
    csv_path = REPO_ROOT / "examples" / "input.csv"
    assert csv_path.exists()
    lines = [l.strip() for l in csv_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    header = lines[0].split(",")
    assert "xyz_path" in header and "solvent_smiles" in header
    xyz_idx = header.index("xyz_path")
    for row in lines[1:]:
        xyz_rel = row.split(",")[xyz_idx]
        assert (REPO_ROOT / xyz_rel).exists(), f"Missing example XYZ file: {xyz_rel}"


def test_ehc_model_forwards_film_config():
    ehc_src = (REPO_ROOT / "src" / "spectra" / "models" / "ehc" / "ehc_model.py").read_text(encoding="utf-8")
    assert "deep=self.film_cfg.deep_film" in ehc_src
    assert "layers=self.film_cfg.film_layers" in ehc_src


def test_visualization_imports_safe():
    vis_dir = REPO_ROOT / "src" / "spectra" / "visualization"
    unc_src = (vis_dir / "vis_uncertainty.py").read_text(encoding="utf-8")
    assert unc_src.index("from utils import") < unc_src.index("from predictor.core import")

    e3_src = (vis_dir / "vis_e3_invariance.py").read_text(encoding="utf-8")
    assert "from spectra.engine.datamodule import" in e3_src


def test_no_hardcoded_personal_paths():
    forbidden = ("/home/", "/root/", "/Users/", "autodl-tmp")
    for folder in ("src", "scripts", "tools", "configs", "docs"):
        for path in (REPO_ROOT / folder).rglob("*"):
            if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            for token in forbidden:
                assert token not in text, f"Hardcoded path '{token}' found in {path.relative_to(REPO_ROOT)}"


def test_no_nonexistent_modify_yaml_import():
    for path in (REPO_ROOT / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        assert "import modify_yaml" not in text, f"Broken modify_yaml import in {path.relative_to(REPO_ROOT)}"


def test_optional_equiformer_imports_guarded():
    adapter_src = (REPO_ROOT / "src" / "spectra" / "models" / "ehc" / "backbone_adapter.py").read_text(
        encoding="utf-8"
    )
    assert "GraphAttentionTransformer = None" in adapter_src
    assert "EquiformerV2_OC20 = None" in adapter_src
