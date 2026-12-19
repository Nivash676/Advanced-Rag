import logging
from typing import Dict, List, Optional
from app.config.settings import settings

logger = logging.getLogger(__name__)


class QueryService:
    def __init__(self):
        # session_id -> list of {"question": str, "answer": str}
        self.sessions: Dict[str, List[Dict[str, str]]] = {}

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        """Retrieve conversation history for a session."""
        return self.sessions.get(session_id, [])

    def add_turn(self, session_id: str, question: str, answer: str):
        """Add question and answer turn to session memory."""
        if not session_id:
            return
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        self.sessions[session_id].append({"question": question, "answer": answer})
        # Keep last 5 turns
        if len(self.sessions[session_id]) > 5:
            self.sessions[session_id] = self.sessions[session_id][-5:]

    def rewrite_query(self, question: str, session_id: Optional[str] = None, llm_client=None) -> tuple[str, bool]:
        """
        Rewrite query using conversation history if available.
        Returns: (rewritten_query_string, was_rewritten_boolean)
        """
        if not session_id or session_id not in self.sessions or not self.sessions[session_id]:
            return question, False

        history = self.sessions[session_id]

        # Basic rule check for follow-up pronouns/references
        follow_up_triggers = {"it", "its", "their", "they", "he", "she", "that", "this", "there", "his", "her", "where", "when", "why", "who"}
        words = set(question.lower().split())

        # If question is long and has no reference pronouns, no rewrite needed
        if len(words) > 7 and not words.intersection(follow_up_triggers):
            return question, False

        # Attempt LLM rewrite if client is provided
        if llm_client:
            try:
                history_text = "\n".join([f"User: {turn['question']}\nAssistant: {turn['answer']}" for turn in history])
                prompt = (
                    f"Given the following conversation history and follow-up question, rewrite the follow-up question "
                    f"to be a complete, self-contained search query. Return ONLY the rewritten query text.\n\n"
                    f"Conversation History:\n{history_text}\n\n"
                    f"Follow-up Question: {question}\n\n"
                    f"Standalone Search Query:"
                )
                rewritten = llm_client.generate_completion(prompt, max_tokens=100)
                if rewritten and rewritten.strip():
                    clean_rewritten = rewritten.strip().strip('"\'')
                    logger.info(f"Query rewritten: '{question}' -> '{clean_rewritten}'")
                    return clean_rewritten, True
            except Exception as e:
                logger.warning(f"LLM Query rewriting failed: {e}. Falling back to context concatenation.")

        # Heuristic fallback: combine last question topic with current question
        last_turn = history[-1]
        fallback_query = f"{last_turn['question']} - {question}"
        logger.info(f"Heuristic query rewrite: '{question}' -> '{fallback_query}'")
        return fallback_query, True


query_service = QueryService()
