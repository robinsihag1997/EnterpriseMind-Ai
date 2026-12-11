"""Report local runtime/tool inventory without installation or model inference."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys


def inspect_command(arguments: list[str]) -> dict[str, object]:
    """Capture a bounded read-only tool check, including unavailable tools."""
    executable = shutil.which(arguments[0])
    if executable is None:
        return {"available": False}
    try:
        result = subprocess.run(
            [executable, *arguments[1:]],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
        return {
            "available": True,
            "path": executable,
            "returncode": result.returncode,
            "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip(),
        }
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"available": True, "path": executable, "error": str(error)}


def main() -> None:
    """Print JSON for the interpreter that actually runs this script."""
    package_names = (
        "langchain", "langchain-core", "langchain-community", "langchain-ollama",
        "langchain-chroma", "chromadb", "rank-bm25", "sentence-transformers",
        "pydantic", "PyYAML", "python-dotenv", "streamlit", "ragas", "pytest",
        "pypdf", "python-docx", "torch", "transformers", "numpy",
    )
    packages: dict[str, str | None] = {}
    for name in package_names:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    commands = {
        "git": ["git", "--version"],
        "ollama": ["ollama", "--version"],
        "ollama_models": ["ollama", "list"],
        "gpu": [
            "nvidia-smi", "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
    }
    report = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "tools": {name: inspect_command(command) for name, command in commands.items()},
    }
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
