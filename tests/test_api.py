import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "indexed_documents" in data


def test_upload_txt_file(tmp_path):
    import uuid
    test_filename = f"company_info_test_{uuid.uuid4().hex[:6]}.txt"
    content = b"ABC Technologies was founded in 2015 and is headquartered in Chennai."
    files = {"file": (test_filename, content, "text/plain")}

    response = client.post("/upload", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["filename"] == test_filename
    assert data["file_type"] == "txt"
    assert data["num_chunks"] > 0
    doc_id = data["document_id"]

    # Query endpoint test
    q_response = client.post("/query", json={"question": "Where is ABC Technologies headquartered?"})
    assert q_response.status_code == 200
    q_data = q_response.json()
    assert "answer" in q_data
    assert len(q_data["sources"]) > 0

    # Search debug endpoint test
    s_response = client.post("/search", json={"question": "headquarters Chennai"})
    assert s_response.status_code == 200
    s_data = s_response.json()
    assert "dense_candidates" in s_data
    assert "bm25_candidates" in s_data

    # Clean up document
    d_response = client.delete(f"/documents/{doc_id}")
    assert d_response.status_code == 200
