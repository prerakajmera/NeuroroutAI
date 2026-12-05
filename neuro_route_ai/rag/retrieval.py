import re

from rag.document_processor import DocumentProcessor
from rag.embeddings import EmbeddingEngine
from rag.vector_store import VectorStore


class RetrievalEngine:
    OVERVIEW_PATTERN = re.compile(
        r"\b(summarize|summary|overview|key\s+points|main\s+points|main\s+findings|conclusion|takeaways)\b",
        re.IGNORECASE,
    )

    def __init__(
        self,
        document_processor: DocumentProcessor,
        embedding_engine: EmbeddingEngine,
        vector_store: VectorStore,
        auto_load: bool = True,
    ):
        self._document_processor = document_processor
        self._embedding_engine = embedding_engine
        self._vector_store = vector_store
        if auto_load:
            self._vector_store.load()

    def ingest_document(self, pdf_path: str, document_name: str) -> int:
        chunks = self._document_processor.process_pdf(pdf_path, document_name)

        if not chunks:
            return 0

        texts = [chunk["text"] for chunk in chunks]
        embeddings = self._embedding_engine.embed_texts(texts)

        metadata = [
            {
                "text": chunk["text"],
                "page": chunk["page"],
                "chunk_index": chunk["chunk_index"],
                "document": chunk["document"],
            }
            for chunk in chunks
        ]

        self._vector_store.add_documents(embeddings, metadata)
        self._vector_store.save()

        return len(chunks)

    def retrieve(self, query: str, top_k: int = 5, min_score: float = 0.10) -> list[dict]:
        if not self.has_documents():
            return []

        query_embedding = self._embedding_engine.embed_query(query)
        results = self._vector_store.search(query_embedding, top_k)

        filtered = [result for result in results if result.get("score", 0) >= min_score]
        if not filtered and results and self.OVERVIEW_PATTERN.search(query or ""):
            positive = [result for result in results if result.get("score", 0) > 0.0]
            if positive:
                return positive
        return filtered

    def generate_context_with_sources(self, query: str, top_k: int = 5) -> tuple[str, list[dict]]:
        results = self.retrieve(query, top_k)

        if not results:
            return "", []

        context_parts = []
        sources = []
        for i, result in enumerate(results, 1):
            source = result.get("document", "Unknown")
            page = result.get("page", "?")
            score = result.get("score", 0.0)
            text = result.get("text", "")

            context_parts.append(
                f"[Source {i}: {source}, Page {page}, Relevance: {score:.2f}]\n{text}"
            )
            sources.append({
                "source_id": i,
                "document": source,
                "page": page,
                "score": score,
                "excerpt": text[:200],
            })

        return "\n\n---\n\n".join(context_parts), sources

    def generate_context(self, query: str, top_k: int = 5) -> str:
        context, _ = self.generate_context_with_sources(query, top_k)
        return context

    def has_documents(self) -> bool:
        return self._vector_store.document_count() > 0

    def get_loaded_documents(self) -> dict[str, int]:
        return self._vector_store.get_metadata_summary()

    def clear_documents(self) -> None:
        self._vector_store.clear()
