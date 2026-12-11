"""Check whether the local judges separate clearly good and bad answers (Module 8).

Runs the rubric judge and the RAGAS faithfulness/answer-relevancy metrics on the manually
specified fixture ``docs/evaluation/judge_calibration_fixture.json`` and reports agreement
with the hand-written expected labels. This is a sanity check on obvious cases, not a
validation of judge accuracy on real outputs.

Usage: .venv\\Scripts\\python.exe -m scripts.calibrate_judge --run-name calibration-v1
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.core.config import load_evaluation_settings  # noqa: E402
from enterprisemind.evaluation.judge import JudgeFailure, judge_answer  # noqa: E402
from enterprisemind.evaluation.reporting import append_jsonl, ensure_new_file, read_jsonl, write_json  # noqa: E402
from enterprisemind.generation.factory import create_generation_provider  # noqa: E402

FIXTURE = ROOT / "docs/evaluation/judge_calibration_fixture.json"
# RAGAS expectations are coarse bands: high >= 0.7, low <= 0.3, medium in between.
BANDS = {"high": (0.7, 1.0), "medium": (0.3, 0.7), "low": (0.0, 0.3)}


def in_band(value: float | None, band: str) -> bool | None:
    if value is None:
        return None
    lower, upper = BANDS[band]
    return lower <= value <= upper


def run_rubric_judge(provider, items: list[dict]) -> list[dict]:
    results = []
    for item in items:
        try:
            verdict, metadata = judge_answer(provider, question=item["question"],
                                             prior_user_turns=tuple(item.get("prior_user_turns", [])),
                                             reference_answer=item["reference_answer"],
                                             expected_behavior=item["expected_behavior"], claims=item["claims"])
            support = [entry.verdict for entry in sorted(verdict.claim_support, key=lambda entry: entry.claim_number)]
            results.append({"id": item["id"], "correctness": verdict.correctness, "relevance": verdict.relevance,
                            "claim_support": support, "missing_points": verdict.missing_points,
                            "usage": metadata["usage"], "error": None})
        except JudgeFailure as error:
            results.append({"id": item["id"], "error": str(error)})
    return results


def ragas_inputs(items: list[dict], path: Path) -> None:
    for item in items:
        earlier = item.get("prior_user_turns", [])
        question = item["question"] if not earlier else \
            f"Earlier questions: {' | '.join(earlier)}\nCurrent question: {item['question']}"
        response = " ".join(claim["text"] for claim in item["claims"])
        append_jsonl(path, {"sample_id": f"{item['id']}|calibration|faithfulness", "metric": "faithfulness",
                            "user_input": question, "response": response, "retrieved_contexts": [item["context"]]})
        append_jsonl(path, {"sample_id": f"{item['id']}|calibration|answer_relevancy", "metric": "answer_relevancy",
                            "user_input": question, "response": response})


def summarize(items: list[dict], rubric: list[dict], ragas_scores: list[dict]) -> dict:
    ragas_by_key = {}
    for record in ragas_scores:
        item_id, _, metric = record["sample_id"].split("|")
        ragas_by_key[(item_id, metric)] = record["value"]
    rubric_by_id = {result["id"]: result for result in rubric}
    rows = []
    for item in items:
        expected = item["expected"]
        judged = rubric_by_id[item["id"]]
        faithfulness = ragas_by_key.get((item["id"], "faithfulness"))
        relevancy = ragas_by_key.get((item["id"], "answer_relevancy"))
        rows.append({
            "id": item["id"], "kind": item["kind"],
            "correctness": [expected["correctness"], judged.get("correctness")],
            "correctness_agrees": judged.get("correctness") == expected["correctness"] if not judged["error"] else None,
            "relevance": [expected["relevance"], judged.get("relevance")],
            "relevance_agrees": judged.get("relevance") == expected["relevance"] if not judged["error"] else None,
            "claim_support": [expected["claim_support"], judged.get("claim_support")],
            "claim_support_agrees": judged.get("claim_support") == expected["claim_support"] if not judged["error"] else None,
            "ragas_faithfulness": [expected["faithfulness"], faithfulness],
            "faithfulness_in_band": in_band(faithfulness, expected["faithfulness"]),
            "ragas_answer_relevancy": [expected["answer_relevancy"], relevancy],
            "relevancy_in_band": in_band(relevancy, expected["answer_relevancy"]),
            "judge_error": judged["error"],
        })
    totals = {}
    for key in ("correctness_agrees", "relevance_agrees", "claim_support_agrees", "faithfulness_in_band",
                "relevancy_in_band"):
        known = [row[key] for row in rows if row[key] is not None]
        totals[key] = f"{sum(known)}/{len(known)}"
    return {"rows": rows, "agreement": totals}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--run-name", required=True)
    arguments = parser.parse_args()
    evaluation = load_evaluation_settings(arguments.config.resolve())
    run_dir = evaluation.output_dir / "calibration" / arguments.run_name
    ensure_new_file(run_dir / "summary.json")
    items = json.loads(FIXTURE.read_text(encoding="utf-8"))["items"]
    provider = create_generation_provider(evaluation.judge)
    try:
        rubric = run_rubric_judge(provider, items)
    finally:
        provider.close()
    ragas_input = run_dir / "ragas_input.jsonl"
    ragas_inputs(items, ragas_input)
    subprocess.run([str(evaluation.ragas.python), str(ROOT / "scripts/ragas_score.py"), str(ragas_input),
                    str(run_dir / "ragas_scores.jsonl"), "--base-url", evaluation.judge.base_url,
                    "--model", evaluation.judge.name], check=True)
    summary = summarize(items, rubric, read_jsonl(run_dir / "ragas_scores.jsonl"))
    summary["rubric_results"] = rubric
    write_json(run_dir / "summary.json", summary)
    for row in summary["rows"]:
        print(json.dumps({key: row[key] for key in ("id", "kind", "correctness", "relevance", "claim_support",
                                                     "ragas_faithfulness", "ragas_answer_relevancy")}))
    print("Agreement:", summary["agreement"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
