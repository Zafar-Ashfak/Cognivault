
import logfire
from pypdf import PdfReader


def parse_pdf(file_path: str) -> str:
    """Extract text from a PDF using pypdf with pdfplumber fallback."""

    with logfire.span("PDF Parsing (local)", filename=file_path):
        try:
            reader = PdfReader(file_path)
            total_pages = len(reader.pages)

            logfire.info(f"PDF has {total_pages} pages.")

            # Store extracted text in page order
            page_texts = [""] * total_pages
            blank_pages = []

            for i, page in enumerate(reader.pages):
                try:
                    text = page.extract_text() or ""
                    page_texts[i] = text

                    if not text.strip():
                        blank_pages.append(i + 1)

                except Exception as page_err:
                    logfire.warning(
                        f"Failed to extract page {i + 1}: {page_err}"
                    )
                    blank_pages.append(i + 1)

            # Fallback for pages with no extracted text
            if blank_pages:
                logfire.info(
                    f"Retrying blank pages with pdfplumber: {blank_pages}"
                )

                try:
                    import pdfplumber

                    with pdfplumber.open(file_path) as pdf:
                        for page_num in blank_pages:
                            try:
                                text = pdf.pages[page_num - 1].extract_text() or ""

                                if text.strip():
                                    page_texts[page_num - 1] = text

                            except Exception as page_err:
                                logfire.warning(
                                    f"pdfplumber failed on page {page_num}: {page_err}"
                                )

                except Exception as plumber_err:
                    logfire.warning(
                        f"pdfplumber fallback failed: {plumber_err}"
                    )

            full_text = "\n\n".join(
                text for text in page_texts if text.strip()
            )

            if not full_text:
                logfire.warning(
                    f"No text extracted from {file_path}. "
                    "PDF may be image-based."
                )
            else:
                logfire.info(
                    f"Extracted {len(full_text)} characters from {file_path}."
                )

            return full_text

        except Exception as e:
            logfire.error(f"PDF parsing failed for {file_path}: {e}")
            raise
