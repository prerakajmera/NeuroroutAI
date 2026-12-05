import numpy as np

from config import EMBEDDING_MODEL_NAME


class EmbeddingEngine:

    def __init__(self):
        self._model_name = EMBEDDING_MODEL_NAME
        self._model = None
        self._dimension = 384

    def _load_model(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self._model_name)
                dim_fn = getattr(self._model, "get_embedding_dimension", None) or getattr(self._model, "get_sentence_embedding_dimension", None)
                if callable(dim_fn):
                    self._dimension = int(dim_fn())
            except Exception as e:
                raise RuntimeError(f"Failed to load embedding model '{self._model_name}': {e}")

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.array([]).reshape(0, self._dimension)

        self._load_model()
        embeddings = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.array(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        self._load_model()
        embedding = self._model.encode([query], normalize_embeddings=True, show_progress_bar=False)
        return np.array(embedding[0], dtype=np.float32)
