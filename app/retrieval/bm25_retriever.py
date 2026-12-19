import re
import logging
from typing import List, Tuple, Dict, Any
from rank_bm25 import BM25Okapi
from app.vectorstore.faiss_store import vector_store

logger = logging.getLogger(__name__)


def tokenize(text: str) -> List[str]:
    """Basic lowercasing and alphanumeric word tokenizer for BM25."""
    return re.findall(r'\w+', text.lower())


class BM25Retriever:
    def retrieve(self, query: str, top_k: int = 20) -> List[Tuple[Dict[str, Any], float]]:
        """
        Sparse keyword search using Rank-BM25 over indexed chunks.
        Returns list of (chunk_metadata, bm25_score)
        """
        chunks = vector_store.get_all_chunks()
        if not chunks or not query.strip():
            return []

        tokenized_corpus = [tokenize(c["text"]) for c in chunks]
        bm25 = BM25Okapi(tokenized_corpus)

        tokenized_query = tokenize(query)
        if not tokenized_query:
            return []

        scores = bm25.get_scores(tokenized_query)

        # Get top-k indices
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]

        results = []
        for idx in top_indices:
            if scores[idx] > 0:  # Only return chunks with non-zero keyword match score
                results.append((chunks[idx], float(scores[idx])))

        logger.info(f"BM25 retriever found {len(results)} keyword matches for query: '{query}'")
        return results


bm25_retriever = BM25Retriever()
