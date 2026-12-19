import re
import logging
from typing import List, Dict, Any, Tuple

logger = logging.getLogger(__name__)


def text_similarity(text1: str, text2: str) -> float:
    """Calculate Jaccard similarity between two texts based on word tokens."""
    words1 = set(re.findall(r'\w+', text1.lower()))
    words2 = set(re.findall(r'\w+', text2.lower()))
    if not words1 or not words2:
        return 0.0
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    return len(intersection) / len(union)


class ContextCompressor:
    def compress_context(
        self,
        reranked_candidates: List[Dict[str, Any]],
        max_context_chars: int = 4000
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Compress and format context passages for LLM consumption:
        1. Deduplicate highly similar passages (> 0.85 similarity).
        2. Fit within max character limit to respect context window.
        3. Format clear grounded citations.

        Returns: (formatted_context_string, list_of_compressed_sources)
        """
        if not reranked_candidates:
            return "", []

        deduplicated_chunks = []
        for item in reranked_candidates:
            chunk = item.get("chunk", item)
            text = chunk.get("text", "")

            # Check duplication with already accepted chunks
            is_duplicate = False
            for prev in deduplicated_chunks:
                if text_similarity(text, prev["text"]) > 0.85:
                    is_duplicate = True
                    break

            if not is_duplicate:
                deduplicated_chunks.append({
                    "chunk_id": chunk.get("chunk_id", ""),
                    "document_id": chunk.get("document_id", ""),
                    "filename": chunk.get("filename", ""),
                    "file_type": chunk.get("file_type", ""),
                    "page_number": chunk.get("page_number", 1),
                    "source": chunk.get("source", ""),
                    "extraction_method": chunk.get("extraction_method", ""),
                    "text": text,
                    "score": item.get("score_rerank", item.get("score_mmr", item.get("rrf_score", 0.0)))
                })

        formatted_passages = []
        used_sources = []
        total_chars = 0

        for idx, src in enumerate(deduplicated_chunks):
            page_info = f", Page {src['page_number']}" if src.get("page_number") else ""
            header = f"--- Document Source [{idx+1}]: {src['filename']}{page_info} (Chunk: {src['chunk_id']}) ---"
            passage = f"{header}\n{src['text']}\n"

            if total_chars + len(passage) > max_context_chars and idx > 0:
                logger.info(f"Context compression capped at {idx} passages ({total_chars} chars) due to length limit.")
                break

            formatted_passages.append(passage)
            used_sources.append(src)
            total_chars += len(passage)

        compressed_context = "\n".join(formatted_passages)
        logger.info(f"Context compressor produced {len(used_sources)} clean passages ({len(compressed_context)} chars).")
        return compressed_context, used_sources


context_compressor = ContextCompressor()
