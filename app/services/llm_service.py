import os
import re
import logging
from typing import Dict, Any, List, Optional
from app.config.settings import settings

logger = logging.getLogger(__name__)

GROUNDED_SYSTEM_PROMPT = """You are a highly precise grounded RAG assistant.

Your task is to answer the user's question using ONLY the facts explicitly stated in the supplied context documents below.

Strict Accuracy Rules:
1. Provide a direct, concise, and factually exact answer.
2. Focus on specific numbers, dates, locations, entities, and actions asked by the question.
3. If the answer cannot be determined from the context, respond EXACTLY:
   "I could not find this information in the provided documents."
4. Do NOT make assumptions, extrapolate, or invent facts outside the text.
5. Keep your response clear and professional without boilerplate phrases.
"""


def extract_accurate_fallback_answer(question: str, sources: List[Dict[str, Any]]) -> str:
    """
    Intelligent sentence-level precision extraction fallback when offline (no LLM API key).
    Identifies the exact sentence(s) in retrieved sources that best answer the question.
    """
    if not sources:
        return "I could not find this information in the provided documents."

    query_words = set(re.findall(r'\w+', question.lower())) - {
        "what", "where", "when", "who", "why", "how", "is", "are", "was", "were", "the", "a", "an", "in", "of", "and", "or", "its", "it", "to", "for"
    }

    best_sentence = ""
    best_score = 0
    best_source_file = ""
    best_page = None

    for src in sources:
        text = src.get("text", "")
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', text)
        for sent in sentences:
            sent_words = set(re.findall(r'\w+', sent.lower()))
            overlap = len(query_words.intersection(sent_words))
            if overlap > best_score:
                best_score = overlap
                best_sentence = sent.strip()
                best_source_file = src.get("filename", "")
                best_page = src.get("page_number")

    if best_sentence and best_score > 0:
        page_info = f" (page {best_page})" if best_page else ""
        return f"{best_sentence} [Source: {best_source_file}{page_info}]"

    # Fallback to top source text
    top_src = sources[0]
    return f"{top_src['text'][:250]}... [Source: {top_src['filename']}]"


class LLMService:
    def __init__(self, api_key: str = settings.GROQ_API_KEY, model_name: str = settings.LLM_MODEL):
        self.api_key = api_key
        self.model_name = model_name
        self._client = None
        self._init_client()

    def _init_client(self):
        """Initialize Groq SDK client if valid API key is configured in .env."""
        if self.api_key and len(self.api_key.strip()) > 10 and not self.api_key.startswith("your_"):
            try:
                from groq import Groq
                self._client = Groq(api_key=self.api_key)
                logger.info(f"Initialized Groq API client with model: {self.model_name}")
            except Exception as e:
                logger.error(f"Failed to initialize Groq client: {e}")
                self._client = None
        else:
            logger.info("Running in local high-precision sentence extraction synthesis mode (GROQ_API_KEY not set).")
            self._client = None

    def generate_completion(self, prompt: str, system_prompt: str = GROUNDED_SYSTEM_PROMPT, max_tokens: int = 1000) -> Optional[str]:
        """Call Groq API for completion."""
        if self._client:
            try:
                response = self._client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.0,  # Zero temperature for maximum factual precision
                    max_tokens=max_tokens
                )
                content = response.choices[0].message.content.strip()
                if content:
                    return content
            except Exception as e:
                logger.error(f"Groq API call error: {e}. Falling back to precise local synthesis.")

        return None

    def generate_grounded_answer(
        self,
        question: str,
        context: str,
        sources: List[Dict[str, Any]]
    ) -> str:
        """
        Generate grounded answer based strictly on compressed context.
        """
        if not context or not sources:
            return "I could not find this information in the provided documents."

        user_prompt = f"Supplied Context:\n{context}\n\nUser Question: {question}\n\nAnswer:"

        llm_response = self.generate_completion(user_prompt, system_prompt=GROUNDED_SYSTEM_PROMPT)

        if llm_response:
            return llm_response

        # Accurate sentence-matching extraction synthesis when offline / API key absent
        return extract_accurate_fallback_answer(question, sources)


llm_service = LLMService()
