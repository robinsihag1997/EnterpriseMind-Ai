"""Load evaluation cases with split enforcement, fingerprints and a held-out execution gate.

Development cases come only from ``development_dataset.json``. The protected held-out file
is opened only after ``check_held_out_gate`` (``freeze.py``) accepts an approved freeze-v2
manifest. Its bytes are then read once and compared with the frozen SHA-256 before they are
parsed. The 50-record audit file ``test_dataset.json`` is never read here.
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

from pydantic import ValidationError

from enterprisemind.evaluation.datasets.freeze import (HeldOutAuthorization, HeldOutGateError,
                                                      check_held_out_gate, file_sha256)
from enterprisemind.evaluation.models import CaseInput, CaseReference, EvaluationRecord, split_record

DEVELOPMENT_FILE = "development_dataset.json"
SPLIT_MANIFEST_FILE = "split_manifest.json"
HELD_OUT_FILE = Path("held_out") / "test_dataset.json"


class DatasetError(ValueError):
    """The dataset is malformed or violates the split contract."""


@dataclass(frozen=True)
class DatasetBundle:
    split: str
    inputs: tuple[CaseInput, ...]
    references: dict[str, CaseReference]
    fingerprint: dict[str, object]


def _read_json(path: Path) -> object:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise DatasetError(f"Cannot read {path.name}: {error}") from error


def _validated_records(raw: object, source_name: str) -> list[EvaluationRecord]:
    """Validate every dataset record and refuse duplicate case IDs; raises DatasetError."""
    if not isinstance(raw, list):
        raise DatasetError(f"{source_name} must contain a JSON list")
    records = []
    seen_ids = set()
    for position, item in enumerate(raw):
        try:
            record = EvaluationRecord.model_validate(item)
        except ValidationError as error:
            raise DatasetError(f"{source_name} record {position} is invalid: {error.errors()[0]['msg']}") from error
        if record.question_id in seen_ids:
            raise DatasetError(f"Duplicate case ID {record.question_id} in {source_name}")
        seen_ids.add(record.question_id)
        records.append(record)
    return records


def _split_manifest(evaluation_root: Path) -> dict[str, set[str]]:
    raw = _read_json(evaluation_root / SPLIT_MANIFEST_FILE)
    if not isinstance(raw, dict) or not isinstance(raw.get("development"), list) or not isinstance(raw.get("test"), list):
        raise DatasetError("split_manifest.json must list development and test case IDs")
    development = set(raw["development"])
    test = set(raw["test"])
    if development & test:
        raise DatasetError("A case ID appears in both development and test splits")
    return {"development": development, "test": test}


def _bundle(split: str, records: list[EvaluationRecord], data_file: Path, evaluation_root: Path,
            known_file_sha256: str | None = None) -> DatasetBundle:
    """Split records into what the assistant may see and what only scoring may see, plus a fingerprint."""
    inputs = []
    references = {}
    for record in records:
        case_input, reference = split_record(record)
        inputs.append(case_input)
        references[record.question_id] = reference
    case_ids = sorted(references)
    fingerprint = {
        "split": split,
        "file": data_file.relative_to(evaluation_root).as_posix(),
        "file_sha256": known_file_sha256 if known_file_sha256 is not None else file_sha256(data_file),
        "split_manifest_sha256": file_sha256(evaluation_root / SPLIT_MANIFEST_FILE),
        "case_count": len(case_ids),
        "case_ids_sha256": hashlib.sha256("\n".join(case_ids).encode("utf-8")).hexdigest(),
    }
    return DatasetBundle(split=split, inputs=tuple(inputs), references=references, fingerprint=fingerprint)


def load_development_dataset(evaluation_root: Path) -> DatasetBundle:
    """Every record must be a development record listed in the split manifest, and vice versa."""
    data_file = evaluation_root / DEVELOPMENT_FILE
    records = _validated_records(_read_json(data_file), DEVELOPMENT_FILE)
    manifest = _split_manifest(evaluation_root)
    found_ids = set()
    for record in records:
        if record.split != "development":
            raise DatasetError(f"{record.question_id} is not marked as a development record")
        if record.question_id in manifest["test"]:
            raise DatasetError(f"{record.question_id} belongs to the held-out split")
        found_ids.add(record.question_id)
    if found_ids != manifest["development"]:
        raise DatasetError("Development records do not match the split manifest's development IDs")
    return _bundle("development", records, data_file, evaluation_root)


def load_held_out_dataset(evaluation_root: Path, authorization: HeldOutAuthorization | None) -> DatasetBundle:
    """Final held-out evaluation only. Gate first; then one byte snapshot is checked against the frozen digest before parsing."""
    approved = check_held_out_gate(authorization, evaluation_root)
    data_file = evaluation_root / HELD_OUT_FILE
    data = data_file.read_bytes()
    actual_sha = hashlib.sha256(data).hexdigest()
    if actual_sha != approved.frozen["protected_dataset"]["file_sha256"]:
        raise HeldOutGateError("Protected dataset bytes differ from the frozen identity; not parsed")
    try:
        raw = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as error:
        raise DatasetError("Held-out file is not valid JSON") from error
    records = _validated_records(raw, HELD_OUT_FILE.as_posix())
    manifest = _split_manifest(evaluation_root)
    found_ids = set()
    for record in records:
        if record.split != "test" or record.question_id in manifest["development"]:
            raise DatasetError(f"{record.question_id} is not a held-out record")
        found_ids.add(record.question_id)
    if found_ids != manifest["test"]:
        raise DatasetError("Held-out records do not match the split manifest's test IDs")
    return _bundle("held_out", records, data_file, evaluation_root, known_file_sha256=actual_sha)
