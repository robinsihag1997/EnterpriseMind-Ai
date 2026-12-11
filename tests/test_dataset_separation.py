"""Separation of protected held-out definitions from the public dataset generator (review item 12).

These tests never read the private definitions file: the public development-only mode must
work without it, and the full mode must fail clearly when it is absent.
"""

import hashlib
from pathlib import Path

import pytest

import dataset.questions as questions
from dataset.generate import generate

ROOT = Path(__file__).resolve().parents[1]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_public_module_defines_development_cases_only() -> None:
    splits = questions.split_assignment()
    development_ids = {question_id for question_id, split in splits.items() if split == "development"}
    test_ids = {question_id for question_id, split in splits.items() if split == "test"}
    assert set(questions.development_cases()) == development_ids
    assert development_ids.isdisjoint(test_ids)
    assert len(development_ids) == 30 and len(test_ids) == 20
    assert set(questions.CASE_CATEGORIES) == development_ids | test_ids


def test_full_build_fails_clearly_without_private_definitions(tmp_path: Path) -> None:
    with pytest.raises(questions.HeldOutDefinitionsMissing):
        questions.build_cases(include_held_out=True, held_out_path=tmp_path / "absent.json")


def test_development_only_generation_needs_no_private_definitions(tmp_path: Path, monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("development-only generation must not read held-out definitions")

    monkeypatch.setattr(questions, "held_out_cases", refuse)
    generate(tmp_path, include_held_out=False)
    evaluation = tmp_path / "evaluation"
    assert _sha(evaluation / "development_dataset.json") == _sha(ROOT / "data/evaluation/development_dataset.json")
    assert _sha(evaluation / "split_manifest.json") == _sha(ROOT / "data/evaluation/split_manifest.json")
    assert not (evaluation / "test_dataset.json").exists()
    assert not (evaluation / "held_out").exists()
