import os
import pytest
from app.vectorstore.faiss_store import FAISSVectorStore


def test_faiss_vector_store_crud(tmp_path):
    idx_path = os.path.join(tmp_path, "test_index.faiss")
    meta_path = os.path.join(tmp_path, "test_metadata.pkl")

    store = FAISSVectorStore(index_path=idx_path, metadata_path=meta_path)

    doc_summary = {
        "document_id": "test_doc_101",
        "filename": "test_file.txt",
        "file_type": "txt",
        "extracted_text_length": 120,
        "num_chunks": 1
    }

    chunks = [{
        "chunk_id": "test_doc_101_p1_c1",
        "document_id": "test_doc_101",
        "filename": "test_file.txt",
        "file_type": "txt",
        "page_number": 1,
        "source": "test_file.txt",
        "extraction_method": "direct_text",
        "text": "ABC Technologies was founded in 2015 in Chennai."
    }]

    # Ingest document
    success = store.add_document(doc_summary, chunks)
    assert success is True
    assert len(store.get_all_documents()) == 1

    # Search
    from app.services.embedding_service import embedding_service
    q_vector = embedding_service.embed_query("Chennai")
    results = store.search_vector(q_vector, top_k=1)
    assert len(results) == 1
    assert results[0][0]["document_id"] == "test_doc_101"

    # Delete
    del_success = store.delete_document("test_doc_101")
    assert del_success is True
    assert len(store.get_all_documents()) == 0
