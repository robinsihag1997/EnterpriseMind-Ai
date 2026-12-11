"""Render authored PDFs and optional Word QA exports to ignored page PNGs."""

from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    """Render each PDF at 120 DPI and reject text outside the page bounds."""
    paths = sorted((ROOT / "data/documents").glob("*.pdf"))
    paths += sorted((ROOT / "tmp/visual_qa/word").glob("*.pdf"))
    for path in paths:
        output = ROOT / "tmp/visual_qa/pages" / path.stem
        output.mkdir(parents=True, exist_ok=True)
        with pymupdf.open(path) as document:
            for number, page in enumerate(document, start=1):
                for block in page.get_text("blocks"):
                    if not page.rect.contains(pymupdf.Rect(block[:4])):
                        raise ValueError(f"Text outside page: {path.name}, page {number}")
                page.get_pixmap(dpi=120).save(output / f"page-{number}.png")
            print(f"Rendered {path.name}: {len(document)} pages")


if __name__ == "__main__":
    main()
