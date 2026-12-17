"""Score exported evaluation samples with RAGAS 0.4.4 metrics (run with .venv-eval only).

Input and output are local JSONL files. The RAGAS metric implementations are used
unchanged; only the LLM and embedding adapters are local classes that call Ollama's native
API on 127.0.0.1. The native API is used because Ollama's OpenAI-compatible endpoint
ignored ``num_ctx`` here and silently truncated prompts above its 4096-token default
(measured: an ~8,000-token prompt was reported as 2,050 prompt tokens).

RAGAS anonymous usage tracking is disabled before RAGAS is imported. No data leaves the
machine. Scores are LLM-judge estimates, not ground truth.

Endpoint safety (M8-16): the base URL must pass the parsed loopback check in
``src/enterprisemind/evaluation/execution/endpoints.py`` (loaded by file path, standard library only),
environment proxies are removed and both HTTP clients use ``trust_env=False``. The judge and
embedding models must match the frozen digests passed on the command line, checked through
``/api/tags`` before any sample is scored. Missing usage metadata is recorded as missing, and
non-finite metric values are recorded as evaluator failures.

Usage (normally started by ``scripts.evaluate --phase ragas``):
  .venv-eval\\Scripts\\python.exe -I scripts\\ragas_score.py INPUT.jsonl OUTPUT.jsonl --model qwen2.5:7b
      --model-digest <sha256> --embedding-model nomic-embed-text --embedding-digest <sha256>
"""

import argparse
import asyncio
import importlib.util
import json
import math
import os
from pathlib import Path
import time

ENDPOINTS_FILE = (Path(__file__).resolve().parents[1] / "src" / "enterprisemind"
                  / "evaluation" / "execution" / "endpoints.py")


def load_endpoints_module():
    """The shared stdlib-only endpoint checks, loaded by path (this interpreter lacks the app package)."""
    specification = importlib.util.spec_from_file_location("evaluation_endpoints", ENDPOINTS_FILE)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


endpoints = load_endpoints_module()
endpoints.isolate_from_proxies(os.environ)
os.environ["RAGAS_DO_NOT_TRACK"] = "true"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

import httpx  # noqa: E402
from ragas.embeddings.base import BaseRagasEmbedding  # noqa: E402
from ragas.llms.base import InstructorBaseRagasLLM  # noqa: E402
from ragas.metrics.collections import (AnswerRelevancy, ContextPrecisionWithReference, ContextRecall,  # noqa: E402
                                       Faithfulness)


class OllamaJudgeLLM(InstructorBaseRagasLLM):
    """Structured output through /api/chat with an explicit context window; counts usage."""

    def __init__(self, base_url: str, model: str, context_window: int, output_tokens: int,
                 temperature: float = 0.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.options = {"temperature": temperature, "num_ctx": context_window, "num_predict": output_tokens}
        self.calls = 0
        self.prompt_tokens = 0
        self.output_tokens = 0
        self.max_prompt_tokens = 0
        self.usage_missing_calls = 0

    def _body(self, prompt: str, response_model) -> dict:
        return {"model": self.model, "messages": [{"role": "user", "content": prompt}],
                "format": response_model.model_json_schema(), "stream": False, "options": self.options}

    def _record(self, payload: dict) -> None:
        self.calls += 1
        prompt_tokens = payload.get("prompt_eval_count")
        output_tokens = payload.get("eval_count")
        if prompt_tokens is None or output_tokens is None:
            self.usage_missing_calls += 1  # missing usage is reported as missing, never as zero
        if prompt_tokens is not None:
            self.prompt_tokens += prompt_tokens
            self.max_prompt_tokens = max(self.max_prompt_tokens, prompt_tokens)
        if output_tokens is not None:
            self.output_tokens += output_tokens
        if payload.get("done_reason") != "stop":
            raise ValueError(f"judge output unfinished: {payload.get('done_reason')}")

    def generate(self, prompt: str, response_model):
        with httpx.Client(timeout=300, trust_env=False) as client:
            response = client.post(self.base_url + "/api/chat", json=self._body(prompt, response_model))
        response.raise_for_status()
        payload = response.json()
        self._record(payload)
        return response_model.model_validate_json(payload["message"]["content"])

    async def agenerate(self, prompt: str, response_model):
        async with httpx.AsyncClient(timeout=300, trust_env=False) as client:
            response = await client.post(self.base_url + "/api/chat", json=self._body(prompt, response_model))
        response.raise_for_status()
        payload = response.json()
        self._record(payload)
        return response_model.model_validate_json(payload["message"]["content"])


class OllamaEmbedding(BaseRagasEmbedding):
    """Raw-text embeddings through /api/embed (no task prefix; used only for question similarity)."""

    def __init__(self, base_url: str, model: str) -> None:
        super().__init__()
        self.base_url = base_url.rstrip("/")
        self.model = model

    def embed_text(self, text: str, **kwargs) -> list[float]:
        with httpx.Client(timeout=120, trust_env=False) as client:
            response = client.post(self.base_url + "/api/embed", json={"model": self.model, "input": text})
        response.raise_for_status()
        return response.json()["embeddings"][0]

    async def aembed_text(self, text: str, **kwargs) -> list[float]:
        async with httpx.AsyncClient(timeout=120, trust_env=False) as client:
            response = await client.post(self.base_url + "/api/embed", json={"model": self.model, "input": text})
        response.raise_for_status()
        return response.json()["embeddings"][0]


def build_metrics(llm: OllamaJudgeLLM, embeddings: OllamaEmbedding) -> dict:
    return {"faithfulness": Faithfulness(llm=llm),
            "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
            "context_precision_with_reference": ContextPrecisionWithReference(llm=llm),
            "context_recall": ContextRecall(llm=llm)}


def metric_arguments(metric_name: str, sample: dict) -> dict:
    if metric_name == "faithfulness":
        return {"user_input": sample["user_input"], "response": sample["response"],
                "retrieved_contexts": sample["retrieved_contexts"]}
    if metric_name == "answer_relevancy":
        return {"user_input": sample["user_input"], "response": sample["response"]}
    if metric_name == "context_precision_with_reference":
        return {"user_input": sample["user_input"], "reference": sample["reference"],
                "retrieved_contexts": sample["retrieved_contexts"]}
    return {"user_input": sample["user_input"], "retrieved_contexts": sample["retrieved_contexts"],
            "reference": sample["reference"]}


def completed_ids(output_path: Path) -> set[str]:
    done = set()
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["sample_id"])
    return done


async def score_all(samples: list[dict], output_path: Path, llm: OllamaJudgeLLM, metrics: dict) -> None:
    done = completed_ids(output_path)
    with output_path.open("a", encoding="utf-8") as output:
        for position, sample in enumerate(samples, start=1):
            if sample["sample_id"] in done:
                continue
            before = (llm.calls, llm.prompt_tokens, llm.output_tokens, llm.usage_missing_calls)
            llm.max_prompt_tokens = 0
            started = time.perf_counter()
            value = None
            error = None
            try:
                result = await metrics[sample["metric"]].ascore(**metric_arguments(sample["metric"], sample))
                value = float(result.value)
                if not math.isfinite(value):
                    value, error = None, "metric_returned_non_finite"
            except Exception as failure:  # evaluator failures are recorded, never scored
                error = f"{type(failure).__name__}: {str(failure)[:200]}"
            usage_missing = llm.usage_missing_calls - before[3]
            record = {"sample_id": sample["sample_id"], "metric": sample["metric"], "value": value, "error": error,
                      "seconds": time.perf_counter() - started, "judge_calls": llm.calls - before[0],
                      "judge_prompt_tokens": None if usage_missing else llm.prompt_tokens - before[1],
                      "judge_output_tokens": None if usage_missing else llm.output_tokens - before[2],
                      "usage_missing_calls": usage_missing,
                      "max_prompt_tokens_per_call": llm.max_prompt_tokens if llm.calls > before[0] else None}
            output.write(json.dumps(record, allow_nan=False) + "\n")
            output.flush()
            print(f"[{position}/{len(samples)}] {sample['sample_id']} -> {value} {error or ''}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-digest", required=True, help="Frozen SHA-256 digest of the judge model")
    parser.add_argument("--embedding-model", required=True, help="Frozen embedding model (no implicit default)")
    parser.add_argument("--embedding-digest", required=True, help="Frozen SHA-256 digest of the embedding model")
    parser.add_argument("--context-window", type=int, required=True)
    parser.add_argument("--output-tokens", type=int, required=True)
    parser.add_argument("--temperature", type=float, default=0.0)
    arguments = parser.parse_args()
    try:
        endpoints.require_loopback_url(arguments.base_url, "RAGAS evaluator")
        endpoints.require_model_digest(arguments.base_url, arguments.model, arguments.model_digest)
        endpoints.require_model_digest(arguments.base_url, arguments.embedding_model, arguments.embedding_digest)
    except (endpoints.UnsafeEndpointError, OSError) as error:
        parser.error(f"Refused: {error}")
    samples = []
    for line in arguments.input.read_text(encoding="utf-8").splitlines():
        if line.strip():
            samples.append(json.loads(line))
    llm = OllamaJudgeLLM(arguments.base_url, arguments.model, arguments.context_window, arguments.output_tokens,
                         arguments.temperature)
    embeddings = OllamaEmbedding(arguments.base_url, arguments.embedding_model)
    asyncio.run(score_all(samples, arguments.output, llm, build_metrics(llm, embeddings)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
