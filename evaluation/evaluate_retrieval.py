import os
import sys
import logging
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.retrieval.hybrid_retriever import hybrid_retriever
from app.retrieval.reranker import reranker_service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("evaluate_retrieval")

from app.services.document_service import document_service
from app.vectorstore.faiss_store import vector_store

# Synthetic or benchmark evaluation test cases
EVALUATION_DATASET = [
    {
        "query": "Where is ABC Technologies headquartered?",
        "ground_truth_doc": "company_info.txt",
        "relevant_keywords": ["headquartered", "chennai", "founded"]
    },
    {
        "query": "What was the revenue growth of the firm in 2023?",
        "ground_truth_doc": "annual_report.txt",
        "relevant_keywords": ["revenue", "growth", "2023", "percent"]
    }
]


def seed_evaluation_data():
    """Ingest benchmark documents into FAISS vector store for testing."""
    sample_files = [
        ("company_info.txt", "ABC Technologies was founded in 2015 and is headquartered in Chennai."),
        ("annual_report.txt", "In 2023, the firm reported revenue growth of 18 percent year over year.")
    ]

    tmp_dir = os.path.join(os.path.dirname(__file__), "tmp_eval")
    os.makedirs(tmp_dir, exist_ok=True)

    for fname, content in sample_files:
        fpath = os.path.join(tmp_dir, fname)
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(content)

        doc_summary, chunks = document_service.process_file(
            filepath=fpath,
            original_filename=fname,
            file_ext=".txt"
        )
        vector_store.add_document(doc_summary, chunks)


def calculate_metrics(k: int = 5):
    """
    Compute Recall@K, Precision@K, and Mean Reciprocal Rank (MRR) across evaluation dataset.
    """
    seed_evaluation_data()
    recalls = []
    precisions = []
    reciprocal_ranks = []

    for sample in EVALUATION_DATASET:
        query = sample["query"]
        target_doc = sample["ground_truth_doc"]
        keywords = sample["relevant_keywords"]

        # Run retrieval pipeline
        candidates = hybrid_retriever.retrieve(query, top_k=20)
        reranked = reranker_service.rerank(query, candidates, top_k=k)

        hits = 0
        first_hit_rank = 0

        for rank, cand in enumerate(reranked, start=1):
            chunk_text = cand["chunk"]["text"].lower()
            filename = cand["chunk"]["filename"].lower()

            # Relevant if matching filename or containing relevant keywords
            is_relevant = target_doc.lower() in filename or any(kw in chunk_text for kw in keywords)
            if is_relevant:
                hits += 1
                if first_hit_rank == 0:
                    first_hit_rank = rank

        precision_at_k = hits / float(k)
        recall_at_k = 1.0 if hits > 0 else 0.0
        mrr = (1.0 / first_hit_rank) if first_hit_rank > 0 else 0.0

        precisions.append(precision_at_k)
        recalls.append(recall_at_k)
        reciprocal_ranks.append(mrr)

    mean_precision = float(np.mean(precisions)) if precisions else 0.0
    mean_recall = float(np.mean(recalls)) if recalls else 0.0
    mean_mrr = float(np.mean(reciprocal_ranks)) if reciprocal_ranks else 0.0

    print("=" * 60)
    print("           PRO RAG RETRIEVAL EVALUATION RESULTS           ")
    print("=" * 60)
    print(f"  - Metrics Evaluated At K  : {k}")
    print(f"  - Precision@{k}             : {mean_precision:.4f}")
    print(f"  - Recall@{k}                : {mean_recall:.4f}")
    print(f"  - Mean Reciprocal Rank    : {mean_mrr:.4f}")
    print("=" * 60)

    # Clean up tmp_eval directory
    tmp_dir = os.path.join(os.path.dirname(__file__), "tmp_eval")
    if os.path.exists(tmp_dir):
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "precision_at_k": mean_precision,
        "recall_at_k": mean_recall,
        "mrr": mean_mrr
    }


if __name__ == "__main__":
    calculate_metrics(k=5)
