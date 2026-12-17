"""Evaluation run comparisons refuse non-comparable runs and list changed outcomes."""

import pytest

from scripts.compare_evaluation import (IncomparableRunsError, check_comparable, outcome_changes,
                                        setting_differences)


def manifest(**overrides) -> dict:
    base = {"dataset": {"split": "development", "file_sha256": "d", "split_manifest_sha256": "s"},
            "corpus": {"corpus_sha256": "c"}, "index": {"generation_id": "g"},
            "settings": {"answering": {"prompt_version": "v3"}}, "prompts": {}, "models": {}}
    for dotted, value in overrides.items():
        section, key = dotted.split("__")
        base[section] = {**base[section], key: value}
    return base


def test_identical_inputs_are_comparable():
    check_comparable(manifest(), manifest())


@pytest.mark.parametrize("override", [{"dataset__file_sha256": "x"}, {"corpus__corpus_sha256": "x"},
                                      {"index__generation_id": "x"}, {"dataset__split": "test"}])
def test_different_dataset_corpus_index_or_split_is_refused(override):
    with pytest.raises(IncomparableRunsError):
        check_comparable(manifest(), manifest(**override))


def test_setting_differences_name_the_changed_key():
    lines = setting_differences(manifest(), manifest(settings__answering={"prompt_version": "v4"}))
    assert lines == ["- `settings.answering.prompt_version`: `v3` -> `v4`"]


def test_outcome_changes_lists_only_changed_cases():
    before = [{"question_id": "NC-Q001", "mode": "hybrid", "outcome": "false_abstention"},
              {"question_id": "NC-Q002", "mode": "hybrid", "outcome": "correct_complete"}]
    after = [{"question_id": "NC-Q001", "mode": "hybrid", "outcome": "correct_complete"},
             {"question_id": "NC-Q002", "mode": "hybrid", "outcome": "correct_complete"}]
    assert outcome_changes(before, after) == ["- NC-Q001 hybrid: false_abstention -> correct_complete"]
