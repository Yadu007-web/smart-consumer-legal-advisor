"""Read text from uploaded PDFs, one entry per page.

Page numbers matter: the summary cites pages, so every page is kept in
order, including pages with no text.
"""

import io

from pypdf import PasswordType, PdfReader

MAX_PAGES = 30
MIN_TEXT_CHARS = 20
MAX_TEXT_CHARS = 60_000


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

    total_chars = sum(len(text) for text in pages)

    if total_chars < MIN_TEXT_CHARS:
        raise ValueError(
            "No readable text was found in this PDF. It may be a scanned "
            "image, which cannot be summarised yet."
        )

    if total_chars > MAX_TEXT_CHARS:
        raise ValueError(
            "This document is too long to summarise in one request."
        )

    return pages
