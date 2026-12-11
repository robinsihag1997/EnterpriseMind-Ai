"""Run directories, JSON/JSONL files and Markdown reports.

A run directory is never overwritten: each phase writes its own file and refuses to
replace an existing one. Reports are regenerated from those files, so the same inputs
always give the same report.
"""

import json
from pathlib import Path


class RunExistsError(FileExistsError):
    """A completed phase output already exists; choose a new run name instead."""


def ensure_new_file(path: Path) -> None:
    if path.exists():
        raise RunExistsError(f"{path} already exists; completed evaluation outputs are never overwritten")


def write_json(path: Path, value: object, *, overwrite: bool = False) -> None:
    if not overwrite:
        ensure_new_file(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(path: Path, record: dict) -> None:
    """Append one record; a missing final newline (interrupted write) is restored first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    needs_newline = False
    if path.exists() and path.stat().st_size > 0:
        with path.open("rb") as existing:
            existing.seek(-1, 2)
            needs_newline = existing.read(1) != b"\n"
    with path.open("a", encoding="utf-8") as output:
        if needs_newline:
            output.write("\n")
        output.write(json.dumps(record, ensure_ascii=False, default=str, allow_nan=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


NEWLINE = bytes([10])


class PartialRecordError(ValueError):
    """A JSONL file has an unreadable or truncated record."""


def _reject_constant(name: str) -> float:
    raise ValueError(f"non-finite JSON number {name}")


def read_jsonl_strict(path: Path, *, quarantine_trailing_partial: bool = False) -> list[dict]:
    """Read every record or fail; NaN/Infinity and non-object lines are rejected.

    ``quarantine_trailing_partial`` is used only for resumable evaluator outputs (judgements,
    RAGAS scores): a truncated final line without a newline, left by an interrupted write, is
    moved to ``<file>.partial`` and the file is truncated before it, so that record is redone.
    Execution records are never repaired this way.
    """
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.split(NEWLINE)
    records = []
    offset = 0
    for index, raw in enumerate(lines):
        is_last = index == len(lines) - 1
        if raw.strip():
            try:
                record = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
                if not isinstance(record, dict):
                    raise ValueError("record is not a JSON object")
            except (UnicodeDecodeError, ValueError) as error:
                if is_last and quarantine_trailing_partial:
                    with path.with_name(path.name + ".partial").open("ab") as sidecar:
                        sidecar.write(raw + NEWLINE)
                    with path.open("r+b") as handle:
                        handle.truncate(offset)
                    break
                raise PartialRecordError(f"{path.name} line {index + 1}: {error}") from error
            records.append(record)
        offset += len(raw) + 1
    return records


def format_value(value: object, *, percent: bool = False) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value * 100:.1f}%" if percent else f"{value:.3f}"
    return str(value)


def _rate_cell(summary: dict) -> str:
    if summary["denominator"] == 0:
        return f"n/a (0/0, missing {summary['missing']})"
    text = f"{summary['value'] * 100:.1f}% ({summary['numerator']}/{summary['denominator']})"
    if summary["missing"]:
        text += f", missing {summary['missing']}"
    return text


def _mean_cell(summary: dict) -> str:
    if summary["mean"] is None:
        return f"n/a (n=0, missing {summary['missing']})"
    text = f"{summary['mean']:.3f} (n={summary['count']})"
    if summary["missing"]:
        text += f", missing {summary['missing']}"
    return text


def _distribution_cell(summary: dict) -> str:
    if summary["mean"] is None:
        return f"n/a (missing {summary['missing']})"
    return (f"{summary['mean']:.2f} / {summary['median']:.2f} / {summary['p95']:.2f} "
            f"(n={summary['count']}, missing {summary['missing']})")


def _planned_cell(summary: dict) -> str:
    """Confirmed successes over all planned cases, then the rate among scored cases."""
    if not summary["planned"]:
        return "n/a"
    text = f"{summary['value_planned'] * 100:.1f}% ({summary['numerator']}/{summary['planned']} planned)"
    if summary["missing"]:
        scored = "n/a" if summary["value_scored"] is None else f"{summary['value_scored'] * 100:.1f}%"
        text += f"; {scored} of {summary['scored']} scored, missing {summary['missing']}"
    return text


# (label, path into the aggregate, cell kind). Paths are tuples of dictionary keys.
REPORT_ROWS = [
    ("End-to-end success over all planned cases (confirmed)", ("end_to_end_success_planned",), "planned"),
    ("End-to-end success among scored cases (correct+complete or correct abstention)", ("end_to_end_success",),
     "rate"),
    ("End-to-end rubric score (mean)", ("end_to_end_score",), "mean"),
    ("Answered answerable: correct and complete (judge)", ("answered_correct_complete",), "rate"),
    ("Answered answerable: at least partially correct (judge)", ("answered_at_least_partial",), "rate"),
    ("False abstention rate (answerable)", ("false_abstention_rate",), "rate"),
    ("Validation failure rate", ("validation_failure_rate",), "rate"),
    ("Operational failure rate", ("operational_failure_rate",), "rate"),
    ("Citation integrity recheck (answered)", ("citation_integrity",), "rate"),
    ("Cited occurrences in annotated sections", ("cited_annotation_precision",), "mean"),
    ("Semantic citation correctness (judge)", ("judge", "semantic_citation_correctness"), "mean"),
    ("Response relevant (judge)", ("judge", "relevance_relevant"), "rate"),
    ("Reference number recall (lexical, auxiliary)", ("reference_number_recall",), "mean"),
    ("Final context Hit Rate@5", ("retrieval", "final", "hit_rate@5"), "mean"),
    ("Final context MRR@5", ("retrieval", "final", "mrr@5"), "mean"),
    ("Final context Precision@5", ("retrieval", "final", "precision@5"), "mean"),
    ("Final context Recall@5", ("retrieval", "final", "recall@5"), "mean"),
    ("Semantic stage Recall@10", ("retrieval", "semantic", "recall@10"), "mean"),
    ("Keyword stage Recall@10", ("retrieval", "keyword", "recall@10"), "mean"),
    ("Fused stage Recall@10", ("retrieval", "fused", "recall@10"), "mean"),
    ("Reranked stage Recall@5", ("retrieval", "reranked", "recall@5"), "mean"),
    ("Prompt-admitted evidence coverage", ("retrieval", "admitted_coverage"), "mean"),
    ("Cited evidence coverage", ("retrieval", "cited_coverage"), "mean"),
    ("Multi-source document coverage", ("retrieval", "multi_source_coverage"), "mean"),
    ("RAGAS faithfulness", ("ragas", "faithfulness"), "distribution"),
    ("RAGAS answer relevancy", ("ragas", "answer_relevancy"), "distribution"),
    ("RAGAS context precision (with reference)", ("ragas", "context_precision_with_reference"), "distribution"),
    ("RAGAS context recall", ("ragas", "context_recall"), "distribution"),
    ("Repair rate (cases with a model response)", ("repair_rate",), "rate"),
    ("Rewrite resolved (judge, planned conversational)", ("conversational", "resolved"), "planned"),
    ("Rewrite intent preserved (judge)", ("conversational", "intent_preserved"), "planned"),
    ("Rewrite added no unrelated constraint (judge)", ("conversational", "no_added_constraint"), "planned"),
    ("Rewrite kept the user's perspective (judge)", ("conversational", "no_perspective_change"), "planned"),
    ("Rewrite full success (all four criteria, judge)", ("conversational", "full_success"), "planned"),
    ("Pipeline latency s (mean/median/p95)", ("latency_seconds", "pipeline_total"), "distribution"),
    ("Generation latency s, all attempts", ("latency_seconds", "generation"), "distribution"),
    ("Retrieval latency s", ("latency_seconds", "retrieval"), "distribution"),
    ("Rerank latency s", ("latency_seconds", "retrieval_rerank"), "distribution"),
    ("Rewrite latency s", ("latency_seconds", "rewrite"), "distribution"),
    ("Answer prompt tokens", ("tokens", "answer_prompt"), "distribution"),
    ("Answer output tokens", ("tokens", "answer_output"), "distribution"),
]


def _lookup(aggregate: dict, path: tuple[str, ...]) -> dict | None:
    value: object = aggregate
    for key in path:
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    return value if isinstance(value, dict) else None


def _cell(aggregate: dict, path: tuple[str, ...], kind: str) -> str:
    summary = _lookup(aggregate, path)
    if summary is None:
        return "not run"
    if kind == "rate":
        return _rate_cell(summary)
    if kind == "mean":
        return _mean_cell(summary)
    if kind == "planned":
        return _planned_cell(summary)
    return _distribution_cell(summary)


def run_status_label(manifest: dict) -> str:
    """COMPLETE only when every phase finished with no missing evaluation; otherwise INCOMPLETE."""
    phases = manifest.get("phases")
    if not phases:
        return f"legacy run (status {manifest.get('status', 'unknown')}; no phase records)"
    incomplete = []
    for name in ("execute", "judge", "ragas"):
        state = phases.get(name, {})
        if state.get("status") != "complete":
            incomplete.append(f"{name}={state.get('status', 'not_started')}")
    if incomplete:
        return "INCOMPLETE (" + ", ".join(incomplete) + ")"
    return "COMPLETE"


def _ragas_state_line(mode: str, aggregate: dict) -> str:
    parts = []
    for metric, entry in aggregate.get("ragas", {}).items():
        states = entry.get("states")
        if states is None:
            continue
        parts.append(f"{metric} scored {states['scored']}, failed {states['evaluator_failed']}, "
                     f"missing {states['missing']}, empty retrieval {states['empty_retrieval']}, "
                     f"n/a {states['not_applicable']}")
    return f"- {mode}: " + "; ".join(parts)


def render_run_report(name: str, aggregates: dict[str, dict], manifest: dict) -> str:
    modes = list(aggregates)
    lines = [f"# Evaluation run: {name}", "",
             f"Run status: {run_status_label(manifest)}.", "",
             f"Split: {manifest['dataset']['split']}; {len(manifest['case_ids'])} of "
             f"{manifest['dataset']['case_count']} cases per mode. "
             f"Index generation: {manifest['index']['generation_id']}. Freeze fingerprint: "
             f"`{manifest.get('freeze_fingerprint', 'n/a')}`.", "",
             "Judge and RAGAS values are local Qwen2.5:7b estimates (same model as the generator), "
             "not ground truth. n/a = no eligible case; missing = evaluator failure or no record. "
             "Planned-case rates keep unexecuted and unjudged cases in the denominator as "
             "'not confirmed', which is not the same as incorrect.", "",
             "| Metric | " + " | ".join(modes) + " |", "| --- | " + " | ".join("---" for _ in modes) + " |"]
    for label, path, kind in REPORT_ROWS:
        cells = [_cell(aggregates[mode], path, kind) for mode in modes]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Outcomes per mode:")
    for mode in modes:
        lines.append(f"- {mode}: {json.dumps(aggregates[mode]['outcomes'])}")
    lines.append("")
    lines.append("RAGAS sample states per mode (faithfulness and relevancy apply to answered requests only):")
    for mode in modes:
        lines.append(_ragas_state_line(mode, aggregates[mode]))
    lines.append("")
    return "\n".join(lines)


def _point_value(aggregate: dict, path: tuple[str, ...], kind: str) -> float | None:
    summary = _lookup(aggregate, path)
    if summary is None:
        return None
    if kind == "rate":
        return summary["value"]
    if kind == "planned":
        return summary["value_planned"]
    return summary["mean"]


def render_comparison(runs: dict[str, dict[str, dict]], baseline_run: str, candidate_run: str) -> str:
    """Side-by-side per mode, with the candidate-minus-baseline change.

    Rates are shown as percentage-point (pp) changes; means as absolute changes.
    """
    modes = list(runs[baseline_run])
    header = ["Metric"]
    for mode in modes:
        header.extend([f"{baseline_run} {mode}", f"{candidate_run} {mode}", "change"])
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    for label, path, kind in REPORT_ROWS:
        row = [label]
        for mode in modes:
            before = runs[baseline_run].get(mode, {})
            after = runs[candidate_run].get(mode, {})
            row.append(_cell(before, path, kind) if before else "not run")
            row.append(_cell(after, path, kind) if after else "not run")
            before_value = _point_value(before, path, kind) if before else None
            after_value = _point_value(after, path, kind) if after else None
            if before_value is None or after_value is None:
                row.append("n/a")
            elif kind in ("rate", "planned"):
                row.append(f"{(after_value - before_value) * 100:+.1f} pp")
            else:
                row.append(f"{after_value - before_value:+.3f}")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"
