"""Real-model upload/update/failure smoke in a separate synthetic workspace."""

from pathlib import Path
import json
import uuid
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.core.config import load_index_settings
from enterprisemind.services.documents import DocumentWorkspace, mutable_settings, validate_upload
from enterprisemind.services.factory import assemble_services, build_answering_pipeline
from enterprisemind.storage.registry import GenerationRegistry



def run() -> dict:
    config = ROOT / "config.yaml"
    root = ROOT / "tmp/dashboard-smoke" / uuid.uuid4().hex
    settings = mutable_settings(load_index_settings(config), root)
    manager = DocumentWorkspace(settings)
    results = {"workspace": str(root), "kind": "synthetic real-model smoke; not evaluation"}
    with assemble_services(build_answering_pipeline(config, index_settings=settings), config) as services:
        provider = services.answering.retrieval.provider
        files = []
        for name, text in (("policy.txt", "Synthetic Lantern Policy\nEmployees receive 17 days of annual leave per year."),
                           ("security.txt", "Synthetic Security Policy\nEmployees must use multifactor authentication.")):
            files.append(validate_upload(name, text.encode(), 100000))
        preview = manager.preview(tuple(files), set(), set())
        results["preview"] = preview.summary()
        results["initial"] = manager.publish(preview, provider).model_dump(mode="json")
        question = "How many days of annual leave do employees receive per year under the Synthetic Lantern Policy?"
        for stage in ("initial", "updated", "after_failure"):
            if stage == "updated":
                file = validate_upload("policy.txt", b"Synthetic Lantern Policy\nEmployees receive 21 days of annual leave per year.", 100000)
                results["update"] = manager.publish(manager.preview((file,), {"policy.txt"}, set()), provider).model_dump(mode="json")
            if stage == "after_failure":
                before = manager.active()
                file = validate_upload("policy.txt", b"Synthetic Lantern Policy\nEmployees receive 25 days of annual leave per year.", 100000)
                preview = manager.preview((file,), {"policy.txt"}, set())
                original = GenerationRegistry._write_pointer
                def fail(*args, **kwargs):
                    raise OSError("Synthetic pointer failure")
                GenerationRegistry._write_pointer = fail
                try:
                    manager.publish(preview, provider)
                except OSError:
                    results["injected_failure"] = "Synthetic pointer failure"
                finally:
                    GenerationRegistry._write_pointer = original
                assert manager.active().record.generation_id == before.record.generation_id
                assert manager.sources(manager.active()) == manager.sources(before)
            session = services.memory.create_session()
            answer = services.conversation.ask(session, question, "baseline")
            results[stage + "_answer"] = answer.model_dump(mode="json")
            assert answer.status == "answered", answer.status
            assert any(citation.source.source_filename == "policy.txt" for citation in answer.answer.citations)
            expected_days = "17" if stage == "initial" else "21"
            assert expected_days in answer.message, answer.message
    output = ROOT / "docs/artifacts/dashboard_smoke.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    result = run()
    print(json.dumps({"workspace": result["workspace"], "initial": result["initial"], "update": result["update"],
                      "answers": [result[key]["message"] for key in ("initial_answer", "updated_answer", "after_failure_answer")]}, indent=2))
