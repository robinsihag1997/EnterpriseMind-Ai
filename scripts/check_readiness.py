"""Check Ollama, models, reranker files and the published index before the first question.

Reads metadata only: no inference, download or index change. Exit code 0 means every
required check passed; a missing reranker is reported but does not block answers.
"""

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from enterprisemind.services.factory import build_application_services
from enterprisemind.services.readiness import check_readiness


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    arguments = parser.parse_args()
    try:
        services = build_application_services(arguments.config)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Configuration error in {arguments.config.name}: {error}", file=sys.stderr)
        return 1
    blocked = False
    with services:
        for check in check_readiness(services):
            label = "OK" if check.ready else ("MISSING" if check.required else "OPTIONAL")
            print(f"[{label}] {check.name}: {check.detail}")
            if check.fix:
                print(f"    {check.fix}")
            if check.required and not check.ready:
                blocked = True
    return 1 if blocked else 0


if __name__ == "__main__":
    raise SystemExit(main())
