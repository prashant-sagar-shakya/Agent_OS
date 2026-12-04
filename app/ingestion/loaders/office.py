import logfire
from docx import Document
from pptx import Presentation


def _parse_docx(file_path: str) -> str:
    """Extract paragraphs and table rows from a .docx file locally."""
    doc = Document(file_path)
    parts: list[str] = []

    for p in doc.paragraphs:
        text = p.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
            if row_text:
                parts.append(row_text)

    return "\n\n".join(parts)


def _parse_pptx(file_path: str) -> str:
    """Extract slide text and speaker notes from a .pptx file locally."""
    prs = Presentation(file_path)
    slides_text: list[str] = []

    for idx, slide in enumerate(prs.slides, start=1):
        slide_parts: list[str] = []
        for shape in slide.shapes:
            if hasattr(shape, "text") and shape.text.strip():
                slide_parts.append(shape.text.strip())

        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                slide_parts.append(f"Notes: {notes}")

        if slide_parts:
            slides_text.append(f"[Slide {idx}]\n" + "\n".join(slide_parts))

    return "\n\n".join(slides_text)


def parse_office(file_path: str) -> str:
    """
    Parses Office documents (.docx, .pptx) locally using python-docx and python-pptx.
    Avoids unstructured's runtime spaCy/NLTK model downloads and segfaults.
    """
    with logfire.span("📄 Office Document Parsing", filename=file_path):
        try:
            lower = file_path.lower()
            if lower.endswith(".docx"):
                full_text = _parse_docx(file_path)
            elif lower.endswith(".pptx"):
                full_text = _parse_pptx(file_path)
            else:
                raise ValueError(f"Unsupported office extension: {file_path}")

            if not full_text.strip():
                logfire.warning(f"⚠️ Office parser returned empty text for {file_path}")
            else:
                logfire.info(f"✅ Successfully parsed {len(full_text)} characters")

            return full_text
        except Exception as e:
            logfire.error(f"❌ Office Parse Failed: {e}")
            raise e
