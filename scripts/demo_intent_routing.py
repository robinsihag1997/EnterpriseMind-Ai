"""Record real-model conversations for the intent-routing revision (before/after comparison).

  .venv/Scripts/python.exe -m scripts.demo_intent_routing --implementation current
  .venv/Scripts/python.exe -m scripts.demo_intent_routing --implementation before \
      --before-src tmp/module9/public-checkout/src --before-config <config with absolute data paths>

"before" imports the pre-revision Module 6 source (memory, conversation, answering and
retrieval files verified identical to the hashes recorded before this revision). Both runs
read the same published assessment index and never write it. Questions are synthetic or
public development-style questions; no held-out record is read. The results describe this
run only: they are observations, not accuracy measurements.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

SCENARIOS = {
    "A_independent": ["What is the minimum password length?"],
    "B_follow_up": ["How many earned leave days do full-time employees receive?", "What about interns?"],
    "C_topic_switch": ["What is the password policy?", "Tell me the notice period."],
    "C2_topic_correction": ["What is the password policy?",
                            "I am not talking about passwords. Tell me the notice period."],
    "D_discovery": ["What is the minimum password length?", "Is MFA mandatory?", "What policies do you have?"],
    "E_capability": ["Do you know about me?"],
    "E2_greeting": ["Hi there!"],
    "E3_out_of_scope": ["What is the capital of France?"],
    "F_older_reference": ["How many earned leave days can be carried forward to the next year?",
                          "What is the minimum password length?", "Is MFA mandatory?",
                          "How often must passwords be changed?",
                          "Does that carry-forward limit also apply to interns?"],
    "G_reference_without_history": ["What is the minimum password length?",
                                    "Does the carry-forward limit we discussed earlier apply to interns?"],
    "M_summary": ["What is the minimum password length?", "Tell me about the security policy."],
}
ISOLATION_TOPICS = ("How many earned leave days do full-time employees receive?",
                    "What is the minimum password length?")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--implementation", choices=("current", "before"), required=True)
    parser.add_argument("--before-src", type=Path, help="Source root of the pre-revision snapshot")
    parser.add_argument("--before-config", type=Path, help="Pre-revision config.yaml with absolute data paths")
    parser.add_argument("--mode", choices=("baseline", "hybrid", "reranked"), default="reranked")
    parser.add_argument("--only", nargs="*", help="Scenario names to run (default: all)")
    return parser.parse_args()


def turn_record(question: str, result) -> dict:
    """Fields shared by both implementations, plus routing fields when the result has them."""
    rewrite = result.rewrite
    answer = result.answer
    record = {"question": question, "status": result.status, "effective_question": result.effective_question,
              "rewrite_outcome": rewrite.outcome, "routing_or_rewrite_seconds": rewrite.timings_seconds.get("rewrite"),
              "routing_or_rewrite_tokens": rewrite.usage, "validation_error": rewrite.validation_error,
              "total_seconds": result.timings_seconds.get("total"), "message": result.message,
              "committed_turn_index": result.committed_turn_index}
    for name in ("intent", "confidence", "requires_history", "relevant_turns", "more_history_requested",
                 "initial_history_turns", "expanded_history_turns", "routing_calls", "route", "fallback_reason"):
        if hasattr(rewrite, name):
            record[name] = getattr(rewrite, name)
    record["notice"] = getattr(result, "notice", None)
    if answer is not None:
        record["answer_status"] = answer.status
        record["cited_sources"] = sorted({citation.source.source_filename for citation in answer.citations})
        record["retrieved_sources"] = [item.source_filename for item in answer.retrieved]
    return record


def run_conversation(services, questions: list[str], mode: str) -> list[dict]:
    session_id = services.memory.create_session()
    turns = []
    for question in questions:
        result = services.conversation.ask(session_id, question, mode)
        record = turn_record(question, result)
        turns.append(record)
        print(f"  [{record['status']}] {question!r} -> {record['effective_question']!r} "
              f"(intent={record.get('intent')}, calls={record.get('routing_calls')}, "
              f"route={record.get('route')}, {record['total_seconds']:.1f}s)", flush=True)
    return turns


def run_isolation(services, mode: str) -> dict:
    """Scenario K: two sessions, different topics, the same ambiguous follow-up."""
    sessions = {}
    for topic in ISOLATION_TOPICS:
        sessions[topic] = run_conversation(services, [topic, "What about interns?"], mode)
    return sessions


def main() -> int:
    arguments = parse_arguments()
    if arguments.implementation == "before":
        sys.path.insert(0, str(arguments.before_src.resolve()))
        config_path = arguments.before_config
    else:
        sys.path.insert(0, str(ROOT / "src"))
        config_path = ROOT / "config.yaml"
    from enterprisemind.services.factory import build_application_services
    import enterprisemind
    report = {"recorded_at_utc": datetime.now(timezone.utc).isoformat(), "implementation": arguments.implementation,
              "package_path": str(Path(enterprisemind.__file__).parent), "mode": arguments.mode,
              "note": "Real qwen2.5:7b run over the published assessment index; observations, not accuracy metrics.",
              "scenarios": {}}
    names = arguments.only or list(SCENARIOS)
    with build_application_services(config_path) as services:
        report["memory_settings"] = services.memory.settings.model_dump()
        for name in names:
            print(name, flush=True)
            if name == "K_isolation":
                report["scenarios"][name] = run_isolation(services, arguments.mode)
            else:
                report["scenarios"][name] = run_conversation(services, SCENARIOS[name], arguments.mode)
        if not arguments.only:
            print("K_isolation", flush=True)
            report["scenarios"]["K_isolation"] = run_isolation(services, arguments.mode)
    output = ROOT / f"docs/artifacts/intent_routing_demo_{arguments.implementation}.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {output.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
