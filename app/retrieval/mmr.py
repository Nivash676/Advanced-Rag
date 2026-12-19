import logging
import numpy as np
from typing import List, Dict, Any
from app.services.embedding_service import embedding_service
from app.config.settings import settings

logger = logging.getLogger(__name__)


def maximal_marginal_relevance(
    query: str,
    candidates: List[Dict[str, Any]],
    top_k: int = 10,
    lambda_mult: float = settings.MMR_LAMBDA
) -> List[Dict[str, Any]]:
    """
    Maximal Marginal Relevance (MMR) re-selection for context diversity.
    MMR = argmax_{d_i in R\\S} [ lambda * Sim(d_i, q) - (1 - lambda) * max_{d_j in S} Sim(d_i, d_j) ]
    """
    if not candidates:
        return []

    if len(candidates) <= top_k:
        # If candidate list is smaller than requested top_k, return as is
        for c in candidates:
            c["score_mmr"] = float(c.get("rrf_score", 1.0))
        return candidates

    texts = [c["chunk"]["text"] for c in candidates]

    # Compute embeddings for query and all candidate chunks
    query_embed = embedding_service.embed_query(query)
    doc_embeds = embedding_service.embed_texts(texts)

    # Cosine similarity to query (since embeddings are L2 normalized, dot product = cosine sim)
    query_sims = np.dot(doc_embeds, query_embed)

    # Cosine similarity matrix between candidate documents
    doc_sims = np.dot(doc_embeds, doc_embeds.T)

    selected_indices = []
    unselected_indices = list(range(len(candidates)))

    # Select candidate with highest query similarity first
    first_idx = int(np.argmax(query_sims))
    selected_indices.append(first_idx)
    unselected_indices.remove(first_idx)

    while len(selected_indices) < top_k and unselected_indices:
        best_score = -float('inf')
        best_idx = -1

        for idx in unselected_indices:
            sim_q = query_sims[idx]
            max_sim_doc = max(doc_sims[idx, s_idx] for s_idx in selected_indices)

            mmr_score = lambda_mult * sim_q - (1.0 - lambda_mult) * max_sim_doc

            if mmr_score > best_score:
                best_score = mmr_score
                best_idx = idx

        if best_idx != -1:
            selected_indices.append(best_idx)
            unselected_indices.remove(best_idx)

    result_candidates = []
    for rank, idx in enumerate(selected_indices):
        cand = dict(candidates[idx])
        # Compute final MMR metric score
        cand["score_mmr"] = float(query_sims[idx])
        result_candidates.append(cand)

    logger.info(f"MMR selected {len(result_candidates)} diverse chunks from {len(candidates)} candidates (Lambda={lambda_mult}).")
    return result_candidates
