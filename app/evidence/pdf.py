import gc
from pathlib import Path
import httpx
import pymupdf
import logging

logger = logging.getLogger(__name__)

CACHE = Path("cache/pdf_text")
CACHE.mkdir(parents=True, exist_ok=True)


def fetch_paper_text(arxiv_id: str) -> Path:
    """Download a paper once, cache extracted text, and return its cache path."""
    file = CACHE / f"{arxiv_id.replace('/', '_')}.txt"
    if file.exists():
        return file

    pdf_temp = file.with_name(f"{file.stem}.tmp.pdf")
    text_temp = file.with_suffix(".txt.tmp")
    try:
        try:
            # Stream the PDF to disk instead of retaining the complete response body.
            with httpx.stream(
                "GET",
                f"https://arxiv.org/pdf/{arxiv_id}",
                timeout=30,
                follow_redirects=True,
            ) as response:
                response.raise_for_status()
                with pdf_temp.open("wb") as pdf_file:
                    for data in response.iter_bytes():
                        pdf_file.write(data)
        except httpx.HTTPError as exc:
            logger.exception("PDF download failed for %s", arxiv_id)
            raise RuntimeError(
                "Could not download a research paper from arXiv. Please try again later."
            ) from exc

        try:
            # Extract one page at a time and write directly to disk.
            with pymupdf.open(pdf_temp, filetype="pdf") as doc:
                with text_temp.open("w", encoding="utf-8") as f:
                    for page in doc:
                        f.write(page.get_text())
                        f.write("\n")

            # Publish only a complete text cache; the temporary PDF is no longer needed.
            text_temp.replace(file)
        except Exception as exc:
            logger.exception("PDF text extraction failed for %s", arxiv_id)
            raise RuntimeError(
                "Could not extract text from a paper PDF. Please try again later."
            ) from exc

    finally:
        for temp_file in (pdf_temp, text_temp):
            try:
                temp_file.unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove temporary file %s", temp_file)
        # Collect unreachable Python/PyMuPDF objects; RSS may not immediately fall.
        gc.collect()

    return file
