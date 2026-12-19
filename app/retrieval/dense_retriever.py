import logging
from typing import List, Tuple, Dict, Any
from app.services.embedding_service import embedding_service
from app.vectorstore.faiss_store import vector_store

logger = logging.getLogger(__name__)


class DenseRetriever:
    def retrieve(self, query: str, top_k: int = 20) -> List[Tuple[Dict[str, Any], float]]:
        """
        Dense vector similarity search using FAISS and sentence embeddings.
        Returns list of (chunk_metadata, cosine_similarity_score)
        """
        if not query.strip():
            return []

        query_vector = embedding_service.embed_query(query)
        results = vector_store.search_vector(query_vector, top_k=top_k)
        logger.info(f"Dense retriever found {len(results)} candidate chunks for query: '{query}'")
        return results


dense_retriever = DenseRetriever()
