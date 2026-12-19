import os
import pickle
import logging
import threading
import numpy as np
import faiss
from typing import List, Dict, Any, Tuple, Optional
from app.config.settings import settings
from app.services.embedding_service import embedding_service

logger = logging.getLogger(__name__)


class FAISSVectorStore:
    def __init__(
        self,
        index_path: str = settings.FAISS_INDEX_PATH,
        metadata_path: str = settings.METADATA_PATH
    ):
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.lock = threading.Lock()

        self.index: Optional[faiss.Index] = None
        self.metadata: List[Dict[str, Any]] = []  # Index maps 1-to-1 with metadata list
        self.documents_info: Dict[str, Dict[str, Any]] = {}  # doc_id -> doc info summary

        self.load_index()

    def load_index(self):
        """Load FAISS index and metadata from disk if available, else initialize new."""
        with self.lock:
            if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
                try:
                    logger.info(f"Loading persistent FAISS index from {self.index_path}...")
                    self.index = faiss.read_index(self.index_path)

                    with open(self.metadata_path, "rb") as f:
                        data = pickle.load(f)
                        self.metadata = data.get("metadata", [])
                        self.documents_info = data.get("documents_info", {})

                    logger.info(f"Successfully loaded FAISS index with {self.index.ntotal} vectors across {len(self.documents_info)} documents.")
                    return
                except Exception as e:
                    logger.error(f"Error reading FAISS index or metadata files: {e}. Re-initializing index.")

            dim = embedding_service.get_embedding_dimension()
            self.index = faiss.IndexFlatIP(dim)
            self.metadata = []
            self.documents_info = {}
            logger.info(f"Initialized new empty FAISS index (Dimension: {dim}).")

    def save_index(self):
        """Persist FAISS index and metadata pickle to disk."""
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        try:
            faiss.write_index(self.index, self.index_path)
            with open(self.metadata_path, "wb") as f:
                pickle.dump({
                    "metadata": self.metadata,
                    "documents_info": self.documents_info
                }, f)
            logger.info(f"Persisted FAISS index ({self.index.ntotal} vectors) to {self.index_path}.")
        except Exception as e:
            logger.error(f"Failed to save FAISS index: {e}")

    def add_document(self, doc_summary: Dict[str, Any], chunks: List[Dict[str, Any]]) -> bool:
        """
        Ingest a document's chunks into FAISS vector store.
        Prevents duplicate ingestion if document_id or matching filename already exists.
        """
        doc_id = doc_summary["document_id"]
        filename = doc_summary["filename"]

        with self.lock:
            # Check duplicate by filename
            existing_doc = next((d for d in self.documents_info.values() if d["filename"] == filename), None)
            if existing_doc:
                logger.warning(f"Document with filename '{filename}' already indexed (ID: {existing_doc['document_id']}). Skipping duplicate upload.")
                return False

            if not chunks:
                logger.warning(f"No text chunks provided for document {filename}.")
                return False

            texts = [c["text"] for c in chunks]
            embeddings = embedding_service.embed_texts(texts)

            if embeddings.shape[0] != len(chunks):
                raise ValueError("Mismatch between embedding count and chunk count.")

            self.index.add(embeddings)
            self.metadata.extend(chunks)
            self.documents_info[doc_id] = doc_summary

            self.save_index()
            logger.info(f"Added {len(chunks)} vectors to FAISS for document '{filename}' (ID: {doc_id}). Total vectors: {self.index.ntotal}")
            return True

    def search_vector(self, query_embedding: np.ndarray, top_k: int = settings.TOP_K) -> List[Tuple[Dict[str, Any], float]]:
        """
        Search top_k vectors nearest to query_embedding.
        Returns list of tuples: (chunk_metadata, cosine_similarity_score)
        """
        with self.lock:
            if self.index is None or self.index.ntotal == 0:
                return []

            if query_embedding.ndim == 1:
                query_embedding = np.expand_dims(query_embedding, axis=0)

            actual_k = min(top_k, self.index.ntotal)
            scores, indices = self.index.search(query_embedding, actual_k)

            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx >= 0 and idx < len(self.metadata):
                    results.append((self.metadata[idx], float(score)))

            return results

    def delete_document(self, doc_id: str) -> bool:
        """
        Delete document and rebuild index excluding deleted document's chunks.
        """
        with self.lock:
            if doc_id not in self.documents_info:
                logger.warning(f"Document ID '{doc_id}' not found in vector store.")
                return False

            # Filter remaining metadata and extract texts to re-embed / rebuild
            new_metadata = [c for c in self.metadata if c.get("document_id") != doc_id]
            del self.documents_info[doc_id]

            dim = embedding_service.get_embedding_dimension()
            new_index = faiss.IndexFlatIP(dim)

            if new_metadata:
                texts = [c["text"] for c in new_metadata]
                embeddings = embedding_service.embed_texts(texts)
                new_index.add(embeddings)

            self.index = new_index
            self.metadata = new_metadata
            self.save_index()
            logger.info(f"Successfully deleted document '{doc_id}' and updated FAISS index ({self.index.ntotal} remaining vectors).")
            return True

    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Get summary list of all indexed documents."""
        with self.lock:
            return list(self.documents_info.values())

    def get_all_chunks(self) -> List[Dict[str, Any]]:
        """Get copy of all chunk metadata."""
        with self.lock:
            return list(self.metadata)


# Global vector store instance
vector_store = FAISSVectorStore()
