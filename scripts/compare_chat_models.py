"""Freeze development inputs locally and replay them only with explicit inference approval."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.core.config import load_chat_settings, load_index_settings, load_memory_settings
from enterprisemind.generation.base import GenerationError
from enterprisemind.generation.context import prepare_context, prompt_token_budget
from enterprisemind.generation.models import PreparedContext
from enterprisemind.generation.prompts import answer_schema, build_messages, estimated_prompt_tokens
from enterprisemind.generation.verification.citations import AnswerValidationError
from enterprisemind.generation.verification.validation import validate_answer
from enterprisemind.memory.models import ConversationTurn, IntentDraft, UnderstandingDraft
from enterprisemind.memory.prompts import (
    CLASSIFIER_PROMPT, ROUTER_PROMPT_VERSION, UNDERSTANDING_PROMPT, classifier_inputs, understanding_inputs,
)
from enterprisemind.memory.router import prompt_messages
from enterprisemind.memory.validation import RewriteValidationError, check_rewrite
from enterprisemind.retrieval.models import RankedChunk, RetrievalResult
from enterprisemind.services.factory import create_chat_provider
from enterprisemind.storage.vector.vector_store import chunk_metadata
from enterprisemind.ingestion.models import Manifest
from pydantic import ValidationError

PRIVATE = ROOT / "tmp" / "phase1_development"
PACKET = PRIVATE / "frozen.json"
MONTHLY = "How many earned leave days does a regular full-time employee accrue per completed month?"
TRAVEL = "Who needs to approve a domestic trip costing exactly INR 25,000?"
CASES = (
    ("annual", "How many earned leaves do full-time employees receive per year?", MONTHLY, None,
     (("leave_policy.pdf", "S1"),)),
    ("travel", "What if the trip costs INR 26,000?", TRAVEL,
     "Who needs to approve a domestic trip costing INR 26,000?", (("travel_policy.pdf", "S1"),)),
    ("intern_holidays", "How many company holidays do interns get each month?", None, None,
     (("leave_policy.pdf", "S5"), ("leave_policy.pdf", "S1"))),
    ("broadband", "My broadband bill is INR 700 this month. How much can I claim?", None, None,
     (("reimbursement_policy.docx", "S3"), ("reimbursement_policy.docx", "S2"))),
    ("promotion", "I have completed 10 months in my role. Am I eligible for promotion?", None, None,
     (("promotion_policy.docx", "S2"), ("promotion_policy.docx", "S1"))),
    ("probation_wfh", "Can I work from home during probation?", None, None,
     (("work_from_home_policy.docx", "S1"), ("work_from_home_policy.docx", "S3"))),
)


def _history(previous: str | None) -> tuple[ConversationTurn, ...]:
    if previous is None:
        return ()
    return (ConversationTurn(session_id="development-comparison", turn_index=1, original_question=previous,
                             standalone_question=previous, rewrite_outcome="unchanged", answer_status="answered",
                             answer_text="", retrieval_mode="reranked", created_at="frozen"),)


def prepare() -> None:
    """Read only the published corpus manifest. Curated hits isolate generation from retrieval."""
    config = ROOT / "config.yaml"
    index = load_index_settings(config)
    chat, answering = load_chat_settings(config)
    if chat.mode != "offline" or answering.prompt_version != "grounded-single-turn-v9":
        raise ValueError("Prepare the packet with the default Offline answer v9 configuration")
    with closing(sqlite3.connect(index.storage.metadata_db.as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute(
            "SELECT generation_id, manifest_json, manifest_sha256, embedding_fingerprint "
            "FROM generations JOIN active_generation USING (generation_id) "
            "WHERE active_generation.corpus_id=? AND status='ready'", (index.ingestion.corpus_id,),
        ).fetchone()
    if row is None:
        raise ValueError("No published development corpus was found")
    generation_id, raw_manifest, manifest_hash, embedding = row
    if sha256(raw_manifest.encode()).hexdigest() != manifest_hash:
        raise ValueError("Published corpus manifest checksum mismatch")
    manifest = Manifest.model_validate_json(raw_manifest)
    by_section = {}
    for chunk in manifest.all_chunks():
        metadata = chunk_metadata(chunk)
        key = metadata.get("source_filename"), metadata.get("section_id")
        by_section.setdefault(key, []).append(RankedChunk(chunk_id=chunk.chunk_id, text=chunk.text, metadata=metadata))

    version = answering.prompt_version
    max_questions = load_memory_settings(config).max_standalone_questions
    router_cases = []
    setup_names = {MONTHLY: "monthly_setup", TRAVEL: "travel_setup"}
    for name, question, previous, _, _ in CASES:
        if previous is not None:
            router_cases.append((setup_names[previous], previous, None))
        router_cases.append((name, question, previous))
    records = []
    for name, question, previous in router_cases:
        classification = CLASSIFIER_PROMPT.format_prompt(**classifier_inputs(question, None))
        understanding = UNDERSTANDING_PROMPT.format_prompt(
            **understanding_inputs(question, _history(previous), None, max_questions),
        )
        for stage, draft, prompt in (("intent", IntentDraft, classification),
                                     ("understanding", UnderstandingDraft, understanding)):
            records.append({"case": name, "stage": stage, "question": question, "previous": previous,
                            "schema": draft.model_json_schema(), "messages": prompt_messages(prompt)})
    for name, question, _, standalone, sections in CASES:
        effective = standalone or question
        hits = []
        for section in sections:
            hits.extend(by_section[section])
        retrieval = RetrievalResult(question=effective, generation_id=generation_id, mode="reranked",
                                    embedding_fingerprint=embedding, hits=hits, stages={}, timings_seconds={})
        context = prepare_context(retrieval, chat.answer, answering)
        records.append({"case": name, "stage": "answer", "question": effective, "schema": answer_schema(version),
                        "messages": build_messages(effective, context.evidence, version=version),
                        "context": context.model_dump(mode="json")})
    packet = {"split": "development_diagnostic", "selection": "curated published passages",
              "generation_id": generation_id, "manifest_sha256": manifest_hash, "embedding_fingerprint": embedding,
              "answer_prompt": version, "router_prompt": ROUTER_PROMPT_VERSION, "requests": records}
    PRIVATE.mkdir(parents=True, exist_ok=True)
    with PACKET.open("x", encoding="utf-8") as output:
        json.dump(packet, output, ensure_ascii=False, indent=2)
    print(f"Prepared {len(records)} frozen requests from {generation_id}")


def _validate(record: dict, raw: str, version: str) -> str:
    stage = record["stage"]
    if stage == "intent":
        return IntentDraft.model_validate_json(raw).intent
    if stage == "understanding":
        draft = UnderstandingDraft.model_validate_json(raw)
        earlier = [record["previous"]] if draft.follow_up and record["previous"] else []
        if not draft.standalone_questions:
            return "clarification"
        if draft.follow_up and (not earlier or draft.standalone_questions == [record["question"]]):
            raise RewriteValidationError("unresolved_reference")
        check_rewrite(record["question"], draft.standalone_questions, earlier)
        return "parsed_and_validated"
    context = PreparedContext.model_validate(record["context"])
    answer, _ = validate_answer(raw, context, question=record["question"], prompt_version=version,
                                consistency_checks=True)
    return answer.status


def replay(config: Path, output_name: str, prices: tuple[float, float] | None) -> None:
    packet_bytes = PACKET.read_bytes()
    packet = json.loads(packet_bytes)
    version = packet["answer_prompt"]
    chat, answering = load_chat_settings(config)
    if packet["split"] != "development_diagnostic" or version != "grounded-single-turn-v9":
        raise ValueError("Only the prepared Phase 1 development packet is supported")
    if chat.intent != chat.answer or chat.understanding != chat.answer:
        raise ValueError("Use one shared model per comparison run")
    budget = prompt_token_budget(chat.answer, answering)
    for record in packet["requests"]:
        if estimated_prompt_tokens(record["messages"], record["schema"]) > budget:
            raise ValueError("A frozen request exceeds this model's configured budget")
    if not output_name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("Use a short run name containing letters, digits, underscores or hyphens")
    provider = create_chat_provider(chat.answer)
    try:
        with (PRIVATE / f"{output_name}.jsonl").open("x", encoding="utf-8") as output:
            for record in packet["requests"]:
                result = {"case": record["case"], "stage": record["stage"], "packet_sha256": sha256(packet_bytes).hexdigest(),
                          "configured_model": chat.answer.name, "provider": chat.answer.provider}
                started = perf_counter()
                try:
                    response = provider.generate(record["messages"], record["schema"])
                    result["response"] = response.model_dump(mode="json")
                    usage = response.usage
                    if prices and "prompt_eval_count" in usage and "eval_count" in usage:
                        result["estimated_cost_usd"] = (
                            prices[0] * usage["prompt_eval_count"] + prices[1] * usage["eval_count"]
                        ) / 1_000_000
                    if response.done_reason != "stop":
                        raise AnswerValidationError("generation_did_not_finish")
                    result["validation"] = _validate(record, response.content, version)
                except (GenerationError, ValidationError, AnswerValidationError, RewriteValidationError) as error:
                    result["rejected"] = type(error).__name__
                    if isinstance(error, (AnswerValidationError, RewriteValidationError)):
                        result["validation_code"] = str(error)
                result["elapsed_seconds"] = perf_counter() - started
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
    finally:
        provider.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--approved-run", metavar="RUN_NAME", help="Authorize live calls for the frozen development packet")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--prices", nargs=2, type=float, metavar=("INPUT_PER_MILLION", "OUTPUT_PER_MILLION"))
    args = parser.parse_args()
    if args.prices and any(not math.isfinite(price) or price < 0 for price in args.prices):
        parser.error("Prices must be non-negative finite numbers")
    if args.prepare:
        prepare()
    else:
        replay(args.config, args.approved_run, tuple(args.prices) if args.prices else None)


if __name__ == "__main__":
    main()
