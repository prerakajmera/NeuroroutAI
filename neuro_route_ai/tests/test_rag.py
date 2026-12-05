import numpy as np
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject, DictionaryObject

from rag.document_processor import DocumentProcessor
from rag.vector_store import VectorStore
from rag.retrieval import RetrievalEngine


class FakeEmbeddingEngine:
    def __init__(self, dimension: int = 8):
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self.embed_query(t) for t in texts])

    def embed_query(self, query: str) -> np.ndarray:
        vec = np.zeros(self._dimension, dtype=np.float32)
        lower = query.lower()
        if "neuroroute" in lower or "routing" in lower or "architecture" in lower:
            vec[0] = 1.0
        if "budget" in lower or "economy" in lower or "cost" in lower:
            vec[1] = 1.0
        if "quantum" in lower or "physics" in lower:
            vec[2] = 1.0
        if np.linalg.norm(vec) == 0:
            vec[3] = 1.0
        return vec / np.linalg.norm(vec)


def _create_sample_pdf(path, pages_text: list[str]):
    writer = PdfWriter()
    font_dict = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    font_ref = writer._add_object(font_dict)

    for text in pages_text:
        page = writer.add_blank_page(width=612, height=792)
        if text:
            escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            stream_data = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
            stream = DecodedStreamObject()
            stream.set_data(stream_data)
            content_ref = writer._add_object(stream)
            page[NameObject("/Contents")] = content_ref
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({
                    NameObject("/F1"): font_ref,
                })
            })

    with open(path, "wb") as f:
        writer.write(f)


def test_pdf_extraction_and_chunking(tmp_path):
    pdf_path = tmp_path / "sample.pdf"
    _create_sample_pdf(
        pdf_path,
        [
            "NeuroRoute AI is a self-optimizing AI inference routing architecture. It saves cost.",
            "Economy mode prioritizes low latency and low cost across queries.",
        ],
    )

    processor = DocumentProcessor()
    chunks = processor.process_pdf(str(pdf_path), "sample.pdf")
    assert len(chunks) == 2
    assert chunks[0]["page"] == 1
    assert chunks[0]["document"] == "sample.pdf"
    assert chunks[1]["page"] == 2


def test_invalid_and_empty_pdfs(tmp_path):
    processor = DocumentProcessor()

    with pytest.raises(FileNotFoundError):
        processor.extract_text_from_pdf(str(tmp_path / "missing.pdf"))

    empty_file = tmp_path / "empty.pdf"
    empty_file.write_bytes(b"")
    with pytest.raises(ValueError):
        processor.extract_text_from_pdf(str(empty_file))

    corrupt_file = tmp_path / "corrupt.pdf"
    corrupt_file.write_bytes(b"not a valid pdf")
    with pytest.raises(ValueError):
        processor.extract_text_from_pdf(str(corrupt_file))

    blank_pdf = tmp_path / "blank.pdf"
    _create_sample_pdf(blank_pdf, [""])
    with pytest.raises(ValueError, match="no extractable text"):
        processor.extract_text_from_pdf(str(blank_pdf))


def test_rag_ingest_retrieve_and_persistence(tmp_path):
    pdf_path = tmp_path / "neuroroute.pdf"
    _create_sample_pdf(
        pdf_path,
        [
            "NeuroRoute routing architecture routes simple queries to lightweight models.",
            "Economy budget mode optimizes computational cost.",
        ],
    )

    index_dir = tmp_path / "index"
    processor = DocumentProcessor()
    embedder = FakeEmbeddingEngine(dimension=8)
    store = VectorStore(dimension=8, index_path=index_dir)
    retrieval = RetrievalEngine(processor, embedder, store, auto_load=False)

    chunk_count = retrieval.ingest_document(str(pdf_path), "neuroroute.pdf")
    assert chunk_count == 2
    assert retrieval.has_documents() is True

    context, sources = retrieval.generate_context_with_sources("Explain NeuroRoute routing architecture")
    assert len(sources) >= 1
    assert sources[0]["document"] == "neuroroute.pdf"
    assert "Source 1" in context

    unrelated_ctx, unrelated_sources = retrieval.generate_context_with_sources("quantum entanglement physics")
    assert unrelated_ctx == ""
    assert unrelated_sources == []

    reloaded_store = VectorStore(dimension=8, index_path=index_dir)
    reloaded_retrieval = RetrievalEngine(processor, embedder, reloaded_store, auto_load=True)
    assert reloaded_retrieval.has_documents() is True
    assert reloaded_retrieval.get_loaded_documents() == {"neuroroute.pdf": 2}

    reloaded_retrieval.clear_documents()
    assert reloaded_retrieval.has_documents() is False


class _ScoreControlledEmbedder:
    dimension = 4

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        return np.array([[1.0, 0.0, 0.0, 0.0] for _ in texts], dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        q = query.lower()
        if "operating modes" in q:
            vec = np.array([0.12, 0.9927, 0.0, 0.0], dtype=np.float32)
        elif "summarize" in q:
            vec = np.array([0.07, 0.9975, 0.0, 0.0], dtype=np.float32)
        else:
            vec = np.array([0.05, 0.9987, 0.0, 0.0], dtype=np.float32)
        return vec / np.linalg.norm(vec)


def test_rag_threshold_and_overview_fallback(tmp_path):
    pdf_path = tmp_path / "modes.pdf"
    _create_sample_pdf(
        pdf_path,
        ["NeuroRoute AI operating modes are Economy, Balanced, and Quality."],
    )
    processor = DocumentProcessor()
    store = VectorStore(dimension=4, index_path=tmp_path / "idx")
    retrieval = RetrievalEngine(processor, _ScoreControlledEmbedder(), store, auto_load=False)
    retrieval.ingest_document(str(pdf_path), "modes.pdf")

    _, in_scope_sources = retrieval.generate_context_with_sources("What are the three operating modes?")
    assert len(in_scope_sources) == 1

    _, summary_sources = retrieval.generate_context_with_sources("Summarize the key points from the uploaded document.")
    assert len(summary_sources) == 1

    _, out_scope_sources = retrieval.generate_context_with_sources("What is the CEO's phone number?")
    assert out_scope_sources == []
