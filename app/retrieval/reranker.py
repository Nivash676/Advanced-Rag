import logging
from typing import List, Dict, Any, Tuple
from app.config.settings import settings

logger = logging.getLogger(__name__)


class RerankerService:
    def __init__(self, model_name: str = settings.RERANKER_MODEL):
        self.model_name = model_name
        self._model = None

    @property
    def model(self):
        """Lazy load CrossEncoder model."""
        if self._model is None:
            try:
                from sentence_transformers.cross_encoder import CrossEncoder
                logger.info(f"Loading Cross-Encoder re-ranker model: {self.model_name}...")
                self._model = CrossEncoder(self.model_name)
                logger.info("Cross-Encoder re-ranker loaded successfully.")
            except Exception as e:
                logger.error(f"Failed to load Cross-Encoder model '{self.model_name}': {e}")
                self._model = False
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = settings.RERANK_TOP_K
    ) -> List[Dict[str, Any]]:
        """
        Re-rank candidate chunks using Cross-Encoder model.
        Pair format: (query, candidate_text)
        Returns top_k re-ranked candidates with score_rerank added.
        """
        if not candidates:
            return []

        model = self.model
        if not model or model is False:
            logger.warning("Cross-Encoder model not available. Returning top candidates based on previous scores.")
            return candidates[:top_k]

        pairs = [(query, c["chunk"]["text"]) for c in candidates]

        try:
            import numpy as np
            scores = model.predict(pairs, show_progress_bar=False)

            # Apply sigmoid to convert raw logits into normalized probabilities [0, 1]
            if isinstance(scores, np.ndarray):
                normalized_scores = 1.0 / (1.0 + np.exp(-scores))
            else:
                normalized_scores = [1.0 / (1.0 + math.exp(-s)) for s in scores]

            reranked_candidates = []
            for cand, norm_score in zip(candidates, normalized_scores):
                c_copy = dict(cand)
                c_copy["score_rerank"] = float(norm_score)
                reranked_candidates.append(c_copy)

            # Sort descending by cross-encoder score
            reranked_candidates.sort(key=lambda x: x["score_rerank"], reverse=True)

            logger.info(f"Cross-Encoder re-ranked {len(candidates)} candidates into top {min(top_k, len(reranked_candidates))}.")
            return reranked_candidates[:top_k]

        except Exception as e:
            logger.error(f"Error during re-ranking execution: {e}")
            return candidates[:top_k]


reranker_service = RerankerService()
