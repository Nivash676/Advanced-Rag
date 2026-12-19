import logging
import numpy as np
from typing import List, Union
from sentence_transformers import SentenceTransformer
from app.config.settings import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    def __init__(self, model_name: str = settings.EMBEDDING_MODEL):
        self.model_name = model_name
        self._model = None
        self._dimension = 384  # Default fallback dimension for all-MiniLM-L6-v2

    @property
    def model(self) -> SentenceTransformer:
        """Lazy load sentence transformer embedding model."""
        if self._model is None:
            logger.info(f"Loading embedding model: {self.model_name}...")
            self._model = SentenceTransformer(self.model_name)
            self._dimension = self._model.get_sentence_embedding_dimension()
            logger.info(f"Embedding model loaded successfully (Dimension: {self._dimension}).")
        return self._model

    def get_embedding_dimension(self) -> int:
        """Returns vector dimension for the configured model."""
        if self._model is not None:
            return self._model.get_sentence_embedding_dimension()
        return self._dimension

    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embed a list of text strings into a 2D float32 numpy array.
        L2 normalization applied for cosine similarity compatibility.
        """
        if not texts:
            dim = self.get_embedding_dimension()
            return np.empty((0, dim), dtype=np.float32)

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return embeddings.astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query text into a 1D float32 vector."""
        if not query.strip():
            dim = self.get_embedding_dimension()
            return np.zeros((dim,), dtype=np.float32)

        embedding = self.model.encode(
            query,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )
        return embedding.astype(np.float32)


# Global singleton instance
embedding_service = EmbeddingService()
