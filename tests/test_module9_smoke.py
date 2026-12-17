"""Verify the new submission helper isolates writes and excludes protected records."""
from pathlib import Path
import sys

import pytest
import yaml

from scripts import module9_smoke

def make_public_fixture(tmp_path: Path, monkeypatch) -> tuple[Path, str]:
    """Build a tiny project copy with a sentinel in place of the protected held-out file."""
    root = tmp_path / "project"
    documents = root / "data/documents"
    evaluation = root / "data/evaluation"
    documents.mkdir(parents=True)
    evaluation.mkdir()
    (documents / "policy.txt").write_text("Synthetic public policy", encoding="utf-8")
    (evaluation / "development_dataset.json").write_text("[]", encoding="utf-8")
    (evaluation / "split_manifest.json").write_text("{}", encoding="utf-8")
    protected = evaluation / "held_out"
    protected.mkdir()
    (protected / "test_dataset.json").write_text("SYNTHETIC PRIVATE SENTINEL", encoding="utf-8")
    config = {"paths": {}, "storage": {}, "models": {"generation": {"name": "unchanged-model"}},
              "evaluation": {"ragas": {"python": "original-python"}}}
    source = yaml.safe_dump(config)
    (root / "config.yaml").write_text(source, encoding="utf-8")
    monkeypatch.setattr(module9_smoke, "ROOT", root)
    return root, source

def test_isolated_config_preserves_inputs_and_excludes_protected_data(tmp_path, monkeypatch):
    root, original = make_public_fixture(tmp_path, monkeypatch)
    work = root / "tmp/module9/smoke"
    path = module9_smoke.prepare_configuration(work, root / "fresh-eval/python.exe")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert (root / "config.yaml").read_text(encoding="utf-8") == original
    assert config["models"]["generation"]["name"] == "unchanged-model"
    assert (work / "documents/policy.txt").read_bytes() == (root / "data/documents/policy.txt").read_bytes()
    assert set(item.name for item in (work / "evaluation").iterdir()) == {"development_dataset.json", "split_manifest.json"}
    for value in config["paths"].values():
        assert Path(value).is_relative_to(work)
    for value in config["storage"].values():
        assert Path(value).is_relative_to(work)

def test_existing_smoke_directory_is_not_overwritten(tmp_path, monkeypatch):
    root, _ = make_public_fixture(tmp_path, monkeypatch)
    work = root / "tmp/module9/existing"
    work.mkdir(parents=True)
    marker = work / "keep.txt"
    marker.write_text("retain", encoding="utf-8")
    with pytest.raises(ValueError, match="not overwritten"):
        module9_smoke.prepare_configuration(work, root / "eval/python.exe")
    assert marker.read_text(encoding="utf-8") == "retain"

def test_main_refuses_work_outside_module9_before_writing(tmp_path, monkeypatch):
    root, _ = make_public_fixture(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    monkeypatch.setattr(sys, "argv", ["module9_smoke", "--work", str(outside)])
    with pytest.raises(SystemExit) as failure:
        module9_smoke.main()
    assert failure.value.code == 2
    assert not outside.exists()
