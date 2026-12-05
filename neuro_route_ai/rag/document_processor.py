import re
from pathlib import Path

from config import CHUNK_SIZE, CHUNK_OVERLAP

try:
    from pypdf import PdfReader
    PYPDF_AVAILABLE = True
except Exception:
    PdfReader = None
    PYPDF_AVAILABLE = False


class DocumentProcessor:
    MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024

    def extract_text_from_pdf(self, pdf_path: str) -> list[dict]:
        pdf_file = Path(pdf_path)
        if not pdf_file.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        if pdf_file.stat().st_size == 0:
            raise ValueError("PDF file is empty")

        if pdf_file.stat().st_size > self.MAX_FILE_SIZE_BYTES:
            raise ValueError("PDF file exceeds maximum allowed size of 50 MB")

        if PYPDF_AVAILABLE:
            return self._extract_with_pypdf(pdf_path)

        return self._extract_with_fitz(pdf_path)

    def _extract_with_fitz(self, pdf_path: str) -> list[dict]:
        try:
            import fitz
        except Exception as e:
            raise RuntimeError(f"No PDF parser available: {e}")

        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            raise ValueError(f"Failed to open PDF: {e}")

        try:
            if doc.needs_pass:
                raise ValueError("PDF is password-protected and cannot be processed")

            if doc.page_count == 0:
                raise ValueError("PDF has no pages")

            pages = []
            for page_num in range(doc.page_count):
                page = doc.load_page(page_num)
                text = page.get_text("text")
                if text and text.strip():
                    pages.append({"page": page_num + 1, "text": text.strip()})
        finally:
            doc.close()

        if not pages:
            raise ValueError("PDF contains no extractable text (it may contain only scanned images)")

        return pages

    def _extract_with_pypdf(self, pdf_path: str) -> list[dict]:
        try:
            reader = PdfReader(pdf_path)
        except Exception as e:
            raise ValueError(f"Failed to open PDF: {e}")

        if reader.is_encrypted:
            raise ValueError("PDF is password-protected and cannot be processed")

        if len(reader.pages) == 0:
            raise ValueError("PDF has no pages")

        pages = []
        for page_num, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append({"page": page_num + 1, "text": text.strip()})

        if not pages:
            raise ValueError("PDF contains no extractable text (it may contain only scanned images)")

        return pages

    def _split_into_sentences(self, text: str) -> list[str]:
        sentence_endings = re.compile(r'(?<=[.!?])\s+')
        sentences = sentence_endings.split(text)
        return [s.strip() for s in sentences if s.strip()]

    def chunk_text(
        self,
        pages: list[dict],
        chunk_size: int = CHUNK_SIZE,
        overlap: int = CHUNK_OVERLAP,
    ) -> list[dict]:
        chunks = []
        chunk_index = 0

        for page_info in pages:
            page_num = page_info["page"]
            document_name = page_info.get("document", "")
            sentences = self._split_into_sentences(page_info["text"])

            current_words: list[str] = []

            for sentence in sentences:
                sentence_words = sentence.split()

                if current_words and len(current_words) + len(sentence_words) > chunk_size:
                    chunk_text = " ".join(current_words)
                    chunks.append({
                        "text": chunk_text,
                        "page": page_num,
                        "chunk_index": chunk_index,
                        "document": document_name,
                    })
                    chunk_index += 1

                    overlap_words = current_words[-overlap:] if overlap > 0 else []
                    current_words = overlap_words + sentence_words
                else:
                    current_words.extend(sentence_words)

            if current_words:
                chunk_text = " ".join(current_words)
                chunks.append({
                    "text": chunk_text,
                    "page": page_num,
                    "chunk_index": chunk_index,
                    "document": document_name,
                })
                chunk_index += 1

        return chunks

    def process_pdf(self, pdf_path: str, document_name: str) -> list[dict]:
        pages = self.extract_text_from_pdf(pdf_path)

        for page_info in pages:
            page_info["document"] = document_name

        return self.chunk_text(pages, CHUNK_SIZE, CHUNK_OVERLAP)
