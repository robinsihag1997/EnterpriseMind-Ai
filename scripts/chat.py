"""Interactive multi-turn grounded chat over the published index.

Memory lasts only for this process. Commands: /reset clears this conversation, /exit quits.
No index updates are made; each question retrieves from the currently active generation.
"""

import argparse
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.memory.models import ConversationResult
from enterprisemind.memory.store import UnknownSessionError
from enterprisemind.services.factory import build_application_services

HELP_TEXT = "Commands: /reset (clear this conversation), /cancel (drop a pending clarification), /exit (quit), /help"
EXIT_COMMANDS = ("/exit", "/quit", "exit", "quit")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--mode", choices=("baseline", "hybrid", "reranked"), default="reranked")
    parser.add_argument("--diagnostics", action="store_true",
                        help="Show intent routing, the standalone question, evidence trace, latency and tokens")
    return parser.parse_args()


def print_citations(result: ConversationResult) -> None:
    if result.answer is None:
        return
    for citation in result.answer.citations:
        source = citation.source
        location = f", page {source.page_number}" if source.page_number is not None else ""
        print(f"  [{citation.label}] {source.source_path}, section {source.section_id or '(unavailable)'}{location}")
        for quote in citation.quotations:
            print(f"      Evidence: {quote}")


def print_routing(result: ConversationResult) -> None:
    """Routing decisions; confidence is the model's own uncalibrated estimate."""
    rewrite = result.rewrite
    print(f"  - original question: {result.original_question}")
    print(f"  - intent: {rewrite.intent} (model-reported confidence: {rewrite.confidence}); route: {rewrite.route}")
    print(f"  - history required: {rewrite.requires_history}; turns supplied: {rewrite.initial_history_turns}; "
          f"relevant turn IDs: {rewrite.relevant_turns}")
    print(f"  - more history requested: {rewrite.more_history_requested}; turns after expansion: "
          f"{rewrite.expanded_history_turns}; logical routing calls: {rewrite.routing_calls}")
    print(f"  - rewrite outcome: {rewrite.outcome}")
    if rewrite.fallback_reason:
        print(f"  - clarification or fallback reason: {rewrite.fallback_reason}")
    if rewrite.validation_error or rewrite.error:
        print(f"  - routing problem: {rewrite.validation_error or rewrite.error}")


def print_diagnostics(result: ConversationResult) -> None:
    print_routing(result)
    print(f"  - standalone question: {result.effective_question}")
    if result.answer is not None:
        print(f"  - index generation: {result.answer.generation_id}; mode: {result.retrieval_mode}")
        for item in result.answer.retrieved:
            print(f"  - retrieved #{item.rank}: {item.source_filename} {item.section_id or ''} "
                  f"[{item.context_status}{', cited' if item.cited else ''}]")
        if result.answer.error:
            print(f"  - answer error: {result.answer.error}")
    print(f"  - latency (s): {json.dumps({key: round(value, 3) for key, value in result.timings_seconds.items()})}")
    print(f"  - tokens: {json.dumps(result.token_usage)}")
    print(f"  - stored in memory as turn: {result.committed_turn_index}")


def print_result(result: ConversationResult, diagnostics: bool) -> None:
    print(f"Assistant [{result.status}]:")
    print(result.message)
    if result.notice:
        print(f"Note: {result.notice}")
    if result.status == "clarification_needed":
        for number, option in enumerate(result.rewrite.clarification_options, start=1):
            print(f"  {number}. {option}")
        print("Type your answer (an option's text or your own words), or /cancel.")
    print_citations(result)
    if diagnostics:
        print_diagnostics(result)


def main() -> int:
    arguments = parse_arguments()
    logging.basicConfig(level=logging.WARNING)
    try:
        services = build_application_services(arguments.config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"status": "configuration_error", "error": str(error)}), file=sys.stderr)
        return 1
    with services:
        session_id = services.memory.create_session()
        print(f"EnterpriseMind chat (mode: {arguments.mode}). {HELP_TEXT}")
        while True:
            try:
                line = input("You> ").strip()
            except EOFError:
                print()
                break
            if not line:
                continue
            if line.casefold() in EXIT_COMMANDS:
                break
            if line.casefold() == "/help":
                print(HELP_TEXT)
                continue
            if line.casefold() == "/reset":
                services.memory.reset(session_id)
                print("Conversation memory cleared for this session.")
                continue
            if line.casefold() == "/cancel":
                services.memory.clear_pending(session_id)
                print("Pending clarification cancelled.")
                continue
            try:
                result = services.conversation.ask(session_id, line, arguments.mode)
            except (ValueError, UnknownSessionError) as error:
                print(f"Input error: {error}")
                continue
            print_result(result, arguments.diagnostics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
