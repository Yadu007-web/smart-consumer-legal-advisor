"""Read text from uploaded files, one entry per page.

Page numbers matter: the summary cites pages, so PDF pages are kept in
order, including pages with no text. Scanned pages and photos are read with
OCR (RapidOCR). Word files have no fixed pages and are returned as one block.
"""

import io
import threading
from dataclasses import dataclass

from docx import Document as WordDocument
from docx.table import Table
from docx.text.paragraph import Paragraph
from PIL import Image
from pypdf import PasswordType, PdfReader

MAX_PAGES = 30
MIN_TEXT_CHARS = 20
MIN_PAGE_TEXT_CHARS = 10
MAX_TEXT_CHARS = 60_000
MAX_IMAGE_PIXELS = 40_000_000
OCR_DPI = 200

IMAGE_TYPES = {"jpg", "jpeg", "png"}


@dataclass
class ExtractedText:
    # One entry per page. A Word file is a single entry with no page numbers.
    pages: list[str]
    has_page_numbers: bool


# ---------- OCR ----------

_ocr_lock = threading.Lock()
_ocr_engine = None


def _get_ocr_engine():
    """Create the OCR engine once. Loading it is slow, so it is lazy."""

    global _ocr_engine

    with _ocr_lock:
        if _ocr_engine is None:
            try:
                from rapidocr_onnxruntime import RapidOCR
            except ImportError as error:
                raise RuntimeError(
                    "OCR is not installed. Run: pip install rapidocr-onnxruntime"
                ) from error

            _ocr_engine = RapidOCR()

        return _ocr_engine


def ocr_png_bytes(image_bytes: bytes) -> str:
    """Return the text found in a PNG or JPEG image, one line per row."""

    result, _elapsed = _get_ocr_engine()(image_bytes)
    return "\n".join(text for _box, text, _score in (result or []))


def _require_text(text: str, message: str) -> None:
    if len(text.strip()) < MIN_TEXT_CHARS:
        raise ValueError(message)

    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(
            "This document is too long to summarise in one request."
        )


# ---------- PDF ----------

def _ocr_pdf_pages(content: bytes, indexes: list[int]) -> dict[int, str]:
    """OCR only the given pages, rendered from the PDF."""

    import pymupdf  # PyMuPDF, used only for rendering scanned pages

    try:
        pdf = pymupdf.open(stream=content, filetype="pdf")
        if pdf.needs_pass and not pdf.authenticate(""):
            raise ValueError(
                "This PDF is password-protected. Remove the password "
                "and upload it again."
            )
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("The PDF could not be read.") from error

    texts = {}
    for index in indexes:
        pixmap = pdf[index].get_pixmap(dpi=OCR_DPI)
        texts[index] = ocr_png_bytes(pixmap.tobytes("png")).strip()

    return texts


def extract_pdf_pages(content: bytes) -> list[str]:
    try:
        reader = PdfReader(io.BytesIO(content))

        if reader.is_encrypted:
            if reader.decrypt("") == PasswordType.NOT_DECRYPTED:
                raise ValueError(
                    "This PDF is password-protected. Remove the password "
                    "and upload it again."
                )

        page_total = len(reader.pages)
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("The PDF could not be read.") from error

    if page_total == 0:
        raise ValueError("The PDF has no pages.")

    if page_total > MAX_PAGES:
        raise ValueError(
            f"Summaries support PDFs up to {MAX_PAGES} pages."
        )

    pages = []
    for page in reader.pages:
        try:
            pages.append((page.extract_text() or "").strip())
        except Exception as error:
            raise ValueError("The PDF text could not be read.") from error

    # Pages with no text layer (scans or photos) are read with OCR.
    scanned = [
        index for index, text in enumerate(pages)
        if len(text) < MIN_PAGE_TEXT_CHARS
    ]

    if scanned:
        for index, text in _ocr_pdf_pages(content, scanned).items():
            pages[index] = text

    _require_text(
        "".join(pages),
        "No readable text was found in this PDF, even after OCR.",
    )

    return pages


# ---------- Word ----------

def extract_docx_text(content: bytes) -> ExtractedText:
    """Read a Word file in order, including table cells.

    Word files have no fixed pages, so the text is returned as one block and
    the summary must not cite page numbers for it.
    """

    try:
        document = WordDocument(io.BytesIO(content))
    except Exception as error:
        raise ValueError("The Word file could not be read.") from error

    blocks = []
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]

        if tag == "p":
            text = Paragraph(child, document).text
        elif tag == "tbl":
            rows = Table(child, document).rows
            text = "\n".join(
                " | ".join(cell.text.strip() for cell in row.cells)
                for row in rows
            )
        else:
            continue

        if text.strip():
            blocks.append(text.strip())

    text = "\n".join(blocks)

    _require_text(text, "No readable text was found in this Word file.")

    return ExtractedText(pages=[text], has_page_numbers=False)


# ---------- Images ----------

def extract_image_text(content: bytes) -> ExtractedText:
    """Read a photo or scan of one page with OCR."""

    try:
        with Image.open(io.BytesIO(content)) as image:
            width, height = image.size
    except Exception as error:
        raise ValueError("The image could not be read.") from error

    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError("This image is too large. Please upload a smaller photo.")

    text = ocr_png_bytes(content).strip()

    _require_text(
        text,
        "No readable text was found in this image. Please upload a clearer photo.",
    )

    return ExtractedText(pages=[text], has_page_numbers=True)


# ---------- Dispatch ----------

def extract_document_text(file_type: str, content: bytes) -> ExtractedText:
    if file_type == "pdf":
        return ExtractedText(
            pages=extract_pdf_pages(content),
            has_page_numbers=True,
        )

    if file_type == "docx":
        return extract_docx_text(content)

    if file_type in IMAGE_TYPES:
        return extract_image_text(content)

    raise ValueError(
        "Summaries currently support PDF, Word and image files only."
    )
