"""Deterministic document rendering for the synthetic corpus."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from .policies import COMPANY, EFFECTIVE_DATE, NOTICE, VERSION, Policy


def metadata(policy: Policy) -> str:
    """Return policy identity and date text shared by all formats."""
    return f"Policy ID {policy.policy_id} | Version {VERSION} | Effective {EFFECTIVE_DATE} | Owner {policy.owner}"


def write_pdf(policy: Policy, path: Path) -> None:
    """Create a text-native, printable A4 policy with stable PDF metadata."""
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="PolicyTitle", fontName="Helvetica-Bold", fontSize=20, leading=24, spaceAfter=10))
    styles.add(ParagraphStyle(name="PolicyBody", fontName="Helvetica", fontSize=10, leading=14, spaceAfter=9))
    styles.add(ParagraphStyle(name="PolicySection", fontName="Helvetica-Bold", fontSize=11, leading=15, spaceBefore=7, spaceAfter=5, keepWithNext=True))
    styles.add(ParagraphStyle(name="PolicyMeta", fontName="Helvetica", fontSize=8, leading=11, textColor=colors.HexColor("#444444"), spaceAfter=6))
    story = [Paragraph(escape(policy.title), styles["PolicyTitle"]),
             Paragraph(escape(COMPANY), styles["PolicyBody"]),
             Paragraph(escape(NOTICE), styles["PolicyMeta"]),
             Paragraph(escape(metadata(policy)), styles["PolicyMeta"]), Spacer(1, 8)]
    for section in policy.sections:
        story.extend([Paragraph(escape(f"{section.section_id} {section.heading}"), styles["PolicySection"]),
                      Paragraph(escape(section.text), styles["PolicyBody"])])
    document = SimpleDocTemplate(str(path), pagesize=A4, rightMargin=48, leftMargin=48,
                                 topMargin=42, bottomMargin=42, title=policy.title,
                                 author=COMPANY, subject="Synthetic demonstration policy", invariant=1)
    document.build(story, canvasmaker=Canvas)


def normalize_docx_archive(path: Path) -> None:
    """Fix ZIP entry timestamps and order so identical inputs give identical bytes."""
    with ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        for name in sorted(members):
            info = ZipInfo(name, date_time=(2026, 4, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, members[name])


def write_docx(policy: Policy, path: Path) -> None:
    """Create a genuine OOXML policy with headings and deterministic properties."""
    document = Document()
    section = document.sections[0]
    section.page_width, section.page_height = Inches(8.27), Inches(11.69)
    section.top_margin = section.bottom_margin = Inches(0.65)
    section.left_margin = section.right_margin = Inches(0.7)
    for name in ("Normal", "Title", "Heading 1"):
        style = document.styles[name]
        style.font.name = "Calibri"
        style.font.color.rgb = RGBColor(0, 0, 0)
    normal = document.styles["Normal"]
    normal.font.size = Pt(10)
    normal.paragraph_format.line_spacing = 1.1
    normal.paragraph_format.space_after = Pt(7)
    document.styles["Title"].font.size = Pt(20)
    document.styles["Heading 1"].font.size = Pt(11)
    document.styles["Heading 1"].paragraph_format.space_before = Pt(9)
    document.styles["Heading 1"].paragraph_format.space_after = Pt(4)
    document.add_paragraph(policy.title, "Title")
    document.add_paragraph(COMPANY)
    for text in (NOTICE, metadata(policy)):
        paragraph = document.add_paragraph(text)
        for run in paragraph.runs:
            run.font.size = Pt(8)
    for item in policy.sections:
        document.add_paragraph(f"{item.section_id} {item.heading}", "Heading 1")
        document.add_paragraph(item.text)
    properties = document.core_properties
    properties.title, properties.author = policy.title, COMPANY
    properties.subject = "Synthetic demonstration policy"
    properties.last_modified_by = COMPANY
    properties.created = properties.modified = datetime(2026, 4, 1, tzinfo=timezone.utc)
    document.save(path)
    normalize_docx_archive(path)


def write_txt(policy: Policy, path: Path) -> None:
    """Write UTF-8 text with stable LF newlines and identifiable sections."""
    parts = [policy.title, COMPANY, NOTICE, metadata(policy)]
    for section in policy.sections:
        parts.extend([f"{section.section_id} {section.heading}", section.text])
    path.write_text("\n\n".join(parts) + "\n", encoding="utf-8", newline="\n")
