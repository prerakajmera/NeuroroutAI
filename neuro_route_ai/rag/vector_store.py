import json
from pathlib import Path

import numpy as np

from config import FAISS_INDEX_DIR

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    faiss = None
    FAISS_AVAILABLE = False


class VectorStore:

    def __init__(self, dimension: int, index_path: Path = FAISS_INDEX_DIR):
        self._dimension = dimension
        self._index_path = Path(index_path)
        self._index_file = self._index_path / "index.faiss"
        self._numpy_file = self._index_path / "vectors.npz"
        self._metadata_file = self._index_path / "metadata.json"
        self._metadata: list[dict] = []
        self._index_path.mkdir(parents=True, exist_ok=True)
        self._use_faiss = FAISS_AVAILABLE
        if self._use_faiss:
            self._index = faiss.IndexFlatIP(dimension)
            self._vectors = None
        else:
            self._index = None
            self._vectors = np.empty((0, dimension), dtype=np.float32)

    @property
    def backend_name(self) -> str:
        return "faiss" if self._use_faiss else "numpy"

    def add_documents(self, embeddings: np.ndarray, metadata: list[dict]):
        if embeddings.shape[0] != len(metadata):
            raise ValueError("Embeddings count must match metadata count")

        if embeddings.shape[0] == 0:
            return

        embeddings = embeddings.astype(np.float32)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        normalized = embeddings / norms

        if self._use_faiss:
            self._index.add(normalized)
        else:
            if self._vectors.shape[0] == 0:
                self._vectors = normalized
            else:
                self._vectors = np.vstack([self._vectors, normalized])

        self._metadata.extend(metadata)

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict]:
        total = self.document_count()
        if total == 0:
            return []

        query_vec = query_embedding.astype(np.float32).reshape(1, -1)
        norm = np.linalg.norm(query_vec)
        if norm > 0:
            query_vec = query_vec / norm

        actual_k = min(top_k, total)

        if self._use_faiss:
            scores, indices = self._index.search(query_vec, actual_k)
            score_list = scores[0]
            index_list = indices[0]
        else:
            similarities = (self._vectors @ query_vec.T).ravel()
            top_indices = np.argsort(similarities)[::-1][:actual_k]
            index_list = top_indices
            score_list = similarities[top_indices]

        results = []
        for score, idx in zip(score_list, index_list):
            if idx < 0 or idx >= len(self._metadata):
                continue
            entry = self._metadata[int(idx)].copy()
            entry["score"] = float(score)
            results.append(entry)

        return results

    def save(self):
        if self._use_faiss:
            faiss.write_index(self._index, str(self._index_file))
        else:
            np.savez_compressed(str(self._numpy_file), vectors=self._vectors)
        with open(self._metadata_file, "w", encoding="utf-8") as f:
            json.dump(self._metadata, f, ensure_ascii=False)

    def load(self):
        if not self._metadata_file.exists():
            return
        if self._use_faiss and self._index_file.exists():
            self._index = faiss.read_index(str(self._index_file))
            with open(self._metadata_file, "r", encoding="utf-8") as f:
                self._metadata = json.load(f)
        elif not self._use_faiss and self._numpy_file.exists():
            loaded = np.load(str(self._numpy_file))
            self._vectors = loaded["vectors"].astype(np.float32)
            with open(self._metadata_file, "r", encoding="utf-8") as f:
                self._metadata = json.load(f)

    def clear(self):
        if self._use_faiss:
            self._index = faiss.IndexFlatIP(self._dimension)
        else:
            self._vectors = np.empty((0, self._dimension), dtype=np.float32)
        self._metadata = []
        if self._index_file.exists():
            self._index_file.unlink()
        if self._numpy_file.exists():
            self._numpy_file.unlink()
        if self._metadata_file.exists():
            self._metadata_file.unlink()

    def document_count(self) -> int:
        if self._use_faiss:
            return self._index.ntotal
        return int(self._vectors.shape[0])

    def get_metadata_summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for item in self._metadata:
            doc = item.get("document", "Unknown")
            counts[doc] = counts.get(doc, 0) + 1
        return counts
