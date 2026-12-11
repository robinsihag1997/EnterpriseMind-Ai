"""Conservative cleaning and a LangChain-compatible provenance-preserving loader."""

from __future__ import annotations

from collections.abc import Iterator
import re

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document

from .extraction import TextUnit, extract_units
from .models import FileSnapshot, LoadedDocument, Section, SourceMetadata

SECTION_PATTERN = re.compile(r"^(S\d+)\s+(.+)$")
MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+(.+)$")
POLICY_ID_PATTERN = re.compile(r"\bPolicy ID\s*:?\s*([A-Za-z0-9-]+)")
VERSION_PATTERN = re.compile(r"\bVersion\s*:?\s*(\d+(?:\.\d+)*)")
HORIZONTAL_WHITESPACE = re.compile(r"[^\S\n]+")
EXTRA_BLANK_LINES = re.compile(r"\n{3,}")


def normalize_text(text: str) -> str:
    """Normalize line endings/spaces only; preserve paragraphs, punctuation and case."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace(" ", " ")
    cleaned_lines = []
    for line in text.split("\n"):
        cleaned_lines.append(HORIZONTAL_WHITESPACE.sub(" ", line).strip())
    joined = "\n".join(cleaned_lines)
    return EXTRA_BLANK_LINES.sub("\n\n", joined).strip()


def _first_group_or_none(pattern: re.Pattern[str], text: str) -> str | None:
    match = pattern.search(text)
    if match is None:
        return None
    return match.group(1)


def _source_metadata(snapshot: FileSnapshot, file_type: str, units: tuple[TextUnit, ...]) -> SourceMetadata:
    """Provenance for the whole file; policy ID and version only when actually present."""
    all_text = "\n".join(unit.text for unit in units)
    filename = snapshot.source_path.rsplit("/", 1)[-1]
    return SourceMetadata(
        document_id=snapshot.document_id,
        source_path=snapshot.source_path,
        source_filename=filename,
        file_type=file_type,
        file_hash=snapshot.file_hash,
        policy_id=_first_group_or_none(POLICY_ID_PATTERN, all_text),
        document_version=_first_group_or_none(VERSION_PATTERN, all_text),
    )


def _heading_in_line(line: str, unit: TextUnit) -> tuple[str | None, str] | None:
    """Return (section_id, heading) when the line starts a new section, otherwise None."""
    numbered = SECTION_PATTERN.fullmatch(line)
    if numbered:
        return numbered.group(1), numbered.group(2)
    markdown = MARKDOWN_HEADING.fullmatch(line)
    if markdown:
        return None, markdown.group(1)
    if unit.is_heading and line:
        return None, line
    return None


class _SectionCollector:
    """Collects body lines for the current section and emits finished sections.

    The current heading and page carry over until a new heading or page replaces them.
    """

    def __init__(self) -> None:
        self.sections: list[Section] = []
        self.section_id: str | None = None
        self.heading: str | None = None
        self.page_number: int | None = None
        self._lines: list[str] = []
        self._heading_pending = False

    def add_line(self, line: str) -> None:
        self._lines.append(line)

    def start_section(self, section_id: str | None, heading: str) -> None:
        self.finish_section()
        self.section_id = section_id
        self.heading = heading
        self._heading_pending = True

    def start_page(self, page_number: int | None) -> None:
        self.finish_section()
        self.page_number = page_number

    def finish_section(self) -> None:
        """Emit buffered text; a heading with no body is still kept as a section."""
        text = normalize_text("\n".join(self._lines))
        if text or self._heading_pending:
            section = Section(
                text=text,
                section_index=len(self.sections),
                section_id=self.section_id,
                section_heading=self.heading,
                page_number=self.page_number,
            )
            self.sections.append(section)
        self._lines.clear()
        self._heading_pending = False


def load_document(snapshot: FileSnapshot) -> LoadedDocument:
    """Extract known sections and real PDF pages from a captured source's bytes."""
    file_type = snapshot.source_path.rsplit(".", 1)[-1].lower()
    units = extract_units(snapshot.content, file_type)
    metadata = _source_metadata(snapshot, file_type, units)

    collector = _SectionCollector()
    for unit in units:
        if unit.page_number != collector.page_number:
            collector.start_page(unit.page_number)
        for line in normalize_text(unit.text).split("\n"):
            heading = _heading_in_line(line, unit)
            if heading is None:
                collector.add_line(line)
            else:
                section_id, heading_text = heading
                collector.start_section(section_id, heading_text)
        # DOCX paragraphs remain distinct; PDF page line wrapping remains untouched.
        if file_type == "docx":
            collector.add_line("")
    collector.finish_section()

    if not collector.sections:
        raise ValueError("Document has no section body text")
    return LoadedDocument(metadata=metadata, sections=tuple(collector.sections))


class SnapshotDocumentLoader(BaseLoader):
    """Adapt shared extraction to LangChain Documents without extra loader packages."""

    def __init__(self, snapshot: FileSnapshot):
        self.snapshot = snapshot

    def lazy_load(self) -> Iterator[Document]:
        loaded = load_document(self.snapshot)
        for section in loaded.sections:
            metadata = loaded.metadata.model_dump(exclude_none=True)
            metadata.update(section.model_dump(exclude={"text"}, exclude_none=True))
            yield Document(page_content=section.text, metadata=metadata)
