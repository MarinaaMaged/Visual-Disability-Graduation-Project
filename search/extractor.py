"""
Text extraction from PDF, DOCX, PPTX, and plain text.

Image OCR / Gemini live in your main project; unsupported extensions return "".
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Optional

from docx import Document
from pptx import Presentation

logger = logging.getLogger(__name__)


def _extract_pdf(path: Path) -> str:
    try:
        import fitz

        doc = fitz.open(str(path))
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
        return text
    except Exception as exc:
        logger.warning("PDF extraction failed for %s: %s", path, exc)
        return ""


def _extract_docx(path: Path) -> str:
    try:
        doc = Document(str(path))
        parts = [p.text for p in doc.paragraphs]
        for table in doc.tables:
            for row in table.rows:
                parts.extend(cell.text for cell in row.cells)
        return "\n".join(parts)
    except Exception as exc:
        logger.warning("DOCX extraction failed for %s: %s", path, exc)
        return ""


def _extract_pptx(path: Path) -> str:
    try:
        prs = Presentation(str(path))
        parts: list[str] = []
        for slide in prs.slides:
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        parts.append(para.text)
        return "\n".join(parts)
    except Exception as exc:
        logger.warning("PPTX extraction failed for %s: %s", path, exc)
        return ""


def _extract_txt(path: Path) -> str:
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
        except Exception as exc:
            logger.warning("TXT read failed for %s: %s", path, exc)
            return ""
    return ""


_EXTRACTORS = {
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
    ".pptx": _extract_pptx,
    ".txt": _extract_txt,
}


def extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _EXTRACTORS:
        return _EXTRACTORS[ext](path)
    return ""


def parse_academic_metadata(filename_stem: str, raw_text: str) -> dict:
    """Optional: course/lecture heuristics from filename and text head."""
    lecture_number = None
    lec_m = re.search(r"\b(?:lec(?:ture)?|l)[\s_.\-]*(\d+)", filename_stem, re.I)
    if not lec_m:
        lec_m = re.search(r"\b(?:lec(?:ture)?|l)[\s_.\-]*(\d+)", raw_text[:500], re.I)
    if lec_m:
        lecture_number = int(lec_m.group(1))

    chapter_number = None
    ch_m = re.search(r"\b(?:ch(?:apter)?|chap|c)[\s_.\-]*(\d+)", filename_stem, re.I)
    if not ch_m:
        ch_m = re.search(r"\b(?:ch(?:apter)?|chap|c)[\s_.\-]*(\d+)", raw_text[:500], re.I)
    if ch_m:
        chapter_number = int(ch_m.group(1))

    course_name = None
    aliases: list[str] = []

    acro_m = re.findall(r"(?:^|[_\.\(\[ ])([A-Z]{2,5})(?:[_\.\)\] ]|$)", filename_stem)
    for acr in acro_m:
        aliases.append(acr.lower())

    lines = raw_text[:1000].splitlines()
    for line in lines:
        clean_line = line.strip()
        if 2 <= len(clean_line.split()) <= 5 and re.match(
            r"^[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*$", clean_line
        ):
            course_name = clean_line.lower()
            break

    if not course_name:
        course_name = _infer_course_name_heuristic(filename_stem)

    if course_name:
        words = [w for w in re.split(r"[_\-\s]+", course_name) if len(w) > 0]
        if len(words) >= 2:
            aliases.append("".join(w[0] for w in words).lower())

    return {
        "lecture_number": lecture_number,
        "chapter_number": chapter_number,
        "aliases": list(set(aliases)),
        "course_name": course_name,
    }


def _infer_course_name_heuristic(stem: str) -> Optional[str]:
    c = re.sub(r"\(.*?\)|\[.*?\]", "", stem)
    c = re.sub(
        r"\b(?:lec(?:ture)?|l|ch(?:apter)?|chap|c)\b[\s_.\-]*\d+", "", c, flags=re.I
    )
    c = re.sub(r"\b20\d{2}\b", "", c)
    c = re.sub(r"[_\-\.\s]+", " ", c).strip()
    words = [w.lower() for w in c.split() if len(w) > 1 and not w.isdigit()]
    return " ".join(words) if words else None
