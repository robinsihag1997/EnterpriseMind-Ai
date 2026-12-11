"""Build the local JSONL contract scored by ``scripts/ragas_score.py`` in ``.venv-eval``.

One sample per (case, mode, metric):
* faithfulness and answer_relevancy: only ``answered`` final requests; the response is the
  claim text and the contexts are the evidence actually admitted to the prompt.
* context_precision_with_reference and context_recall: answerable cases that reached
  retrieval; the contexts are the final retrieved passages in rank order.
Abstentions, failures and unanswerable cases are not applicable for these metrics.

``user_input`` contains earlier user turns for conversational cases, so relevancy is judged
against what the user asked, not against the system's own rewrite.
"""

from .answer_metrics import claim_text
from .models import CaseReference


def user_input(reference: CaseReference) -> str:
    if not reference.prior_user_turns:
        return reference.question
    earlier = " | ".join(reference.prior_user_turns)
    return f"Earlier questions: {earlier}\nCurrent question: {reference.question}"


def sample_id(question_id: str, mode: str, metric: str) -> str:
    return f"{question_id}|{mode}|{metric}"


def ragas_samples(execution: dict, reference: CaseReference) -> list[dict]:
    final = execution["requests"][-1]
    result = final.get("result")
    if result is None:
        return []
    samples = []
    answer = result.get("answer")
    question_text = user_input(reference)
    mode = execution["mode"]
    if result["status"] == "answered" and answer is not None:
        admitted = [item["text"] for item in (answer.get("context") or {}).get("evidence", [])]
        response = claim_text(answer)
        samples.append({"sample_id": sample_id(reference.question_id, mode, "faithfulness"), "metric": "faithfulness",
                        "user_input": question_text, "response": response, "retrieved_contexts": admitted})
        samples.append({"sample_id": sample_id(reference.question_id, mode, "answer_relevancy"),
                        "metric": "answer_relevancy", "user_input": question_text, "response": response})
    retrieval = final.get("retrieval")
    if reference.is_answerable and retrieval is not None and retrieval["final"]:
        contexts = []
        for entry in retrieval["final"]:
            contexts.append(retrieval["passages"][entry["chunk_id"]]["text"])
        for metric in ("context_precision_with_reference", "context_recall"):
            samples.append({"sample_id": sample_id(reference.question_id, mode, metric), "metric": metric,
                            "user_input": question_text, "reference": reference.reference_answer,
                            "retrieved_contexts": contexts})
    return samples
