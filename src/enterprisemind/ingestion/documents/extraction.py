"""Extract raw text from the bytes of a PDF, DOCX or TXT file.

Parsing always works on the exact bytes that were hashed, so the extracted text matches the
recorded file hash. ``loading.py`` then turns these text units into sections. Scanned PDFs
without a text layer are refused, because OCR is out of scope.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from zipfile import BadZipFile

from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from lxml.etree import XMLSyntaxError
from pypdf import PdfReader
from pypdf.errors import PdfReadError

# Parser failures that mean "this file is unreadable", reported as ValueError.
PARSER_ERRORS = (PdfReadError, BadZipFile, PackageNotFoundError, XMLSyntaxError, UnicodeError, KeyError, TypeError)


@dataclass(frozen=True)
class TextUnit:
    """A PDF page, DOCX paragraph or complete TXT body; no invented pagination."""

    text: str
    page_number: int | None = None
    is_heading: bool = False


def _extract_pdf_pages(content: bytes) -> list[TextUnit]:
    """One unit per real PDF page, numbered from 1."""
    if not content.startswith(b"%PDF-"):
        raise ValueError("Invalid PDF signature")
    reader = PdfReader(BytesIO(content), strict=True)
    if reader.is_encrypted or not reader.pages:
        raise ValueError("PDF is encrypted or has no pages")
    units = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        units.append(TextUnit(page_text, page_number=page_number))
    return units


def _extract_docx_paragraphs(content: bytes) -> list[TextUnit]:
    """One unit per DOCX paragraph; Word heading styles mark section headings."""
    document = Document(BytesIO(content))
    units = []
    for paragraph in document.paragraphs:
        style_name = ""
        if paragraph.style is not None and paragraph.style.name:
            style_name = paragraph.style.name
        is_heading = style_name.startswith("Heading")
        units.append(TextUnit(paragraph.text, is_heading=is_heading))
    return units


def _extract_txt_body(content: bytes) -> list[TextUnit]:
    """The whole UTF-8 text file as one unit."""
    text = content.decode("utf-8-sig")
    if "\x00" in text:
        raise ValueError("TXT contains NUL bytes; expected UTF-8 text")
    return [TextUnit(text)]


def extract_units(content: bytes, file_type: str) -> tuple[TextUnit, ...]:
    """Parse one file's bytes into text units.

    Raises ValueError for an empty, unreadable or unsupported file, or one with no extractable text.
    """
    if not content:
        raise ValueError("Document is empty (zero bytes)")
    try:
        if file_type == "pdf":
            units = _extract_pdf_pages(content)
        elif file_type == "docx":
            units = _extract_docx_paragraphs(content)
        elif file_type == "txt":
            units = _extract_txt_body(content)
        else:
            raise ValueError(f"Unsupported file type: {file_type}")
    except PARSER_ERRORS as error:
        raise ValueError(f"Unreadable {file_type.upper()} document: {type(error).__name__}: {error}") from error

    has_text = any(unit.text.strip() for unit in units)
    if not has_text:
        raise ValueError("Document has no extractable text; OCR is not implemented")
    return tuple(units)


def extract_plain_text(content: bytes, file_type: str) -> str:
    """Join the extracted text units with newlines (the joining used for text lengths and checks)."""
    units = extract_units(content, file_type)
    return "\n".join(unit.text for unit in units)
