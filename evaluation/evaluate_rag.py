import os
import sys
import logging
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("evaluate_rag")


def evaluate_context_relevance(context: str, query: str) -> float:
    """
    Measures ratio of query-relevant words present in compressed context.
    """
    if not context or not query:
        return 0.0
    query_words = set(query.lower().split())
    context_words = set(context.lower().split())

    matches = query_words.intersection(context_words)
    return len(matches) / float(len(query_words)) if query_words else 0.0


def evaluate_answer_faithfulness(answer: str, context: str) -> float:
    """
    Measures percentage of answer tokens grounded in context text.
    """
    if not answer or not context:
        return 0.0
    answer_words = set(w for w in answer.lower().split() if len(w) > 3)
    context_words = set(context.lower().split())

    if not answer_words:
        return 1.0

    grounded_words = answer_words.intersection(context_words)
    return len(grounded_words) / float(len(answer_words))


def run_rag_eval():
    sample_context = "ABC Technologies was founded in 2015 and is headquartered in Chennai."
    sample_query = "Where is ABC Technologies located?"
    sample_answer = "ABC Technologies is headquartered in Chennai."

    rel = evaluate_context_relevance(sample_context, sample_query)
    faith = evaluate_answer_faithfulness(sample_answer, sample_context)

    print("=" * 60)
    print("             PRO RAG ANSWER & CONTEXT EVALUATION            ")
    print("=" * 60)
    print(f"  - Context Relevance Score  : {rel:.4f}")
    print(f"  - Answer Faithfulness Score: {faith:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    run_rag_eval()
