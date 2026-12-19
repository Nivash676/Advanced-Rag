# Production-Ready Pro RAG (Advanced RAG) Backend

A complete, production-ready Advanced RAG application built using **Python + FastAPI**, **FAISS**, **SentenceTransformers**, **Rank-BM25**, **Cross-Encoders**, and **Groq LLM**. It features multimodal text extraction (`.txt`, `.pdf`, and `.png`, `.jpg`, `.jpeg`, `.webp` images via OCR), dense & sparse hybrid retrieval, Reciprocal Rank Fusion (RRF), Maximal Marginal Relevance (MMR) diversification, cross-encoder re-ranking, context compression, grounded generation, citations, and evaluation metrics.

---

## 1. Project Overview

Basic RAG systems rely solely on naive vector similarity search, often retrieving redundant or irrelevant context passages that lead to LLM hallucination.

**Pro RAG** implements a multi-stage advanced retrieval and generation architecture:
- **Multimodal Ingestion**: Parses `.txt`, selectable/scanned `.pdf` pages, and image formats with OCR (`pytesseract` / `easyocr`).
- **Hybrid Retrieval**: Combines dense semantic vector search (FAISS) with sparse keyword search (BM25).
- **Reciprocal Rank Fusion (RRF)**: Merges dense and sparse rankings into unified candidate scores.
- **Maximal Marginal Relevance (MMR)**: Maximizes query relevance while reducing chunk redundancy and increasing information diversity.
- **Cross-Encoder Re-ranking**: Evaluates full query-document interactions to select the top passages.
- **Context Compression**: Deduplicates and truncates passages to fit within LLM context windows.
- **Grounded LLM Generation**: Instructs Groq LLM to strictly cite source files and page numbers without hallucination.

---

## 2. Architecture & Pipeline Diagram

```text
               User Query / Upload File
                          │
  ┌───────────────────────┴───────────────────────┐
  │                                               │
Upload File                                  User Query
  │                                               │
Parser / OCR (Tesseract/EasyOCR)             Query Rewriting (Session History)
  │                                               │
Recursive Chunking (Size 800, Overlap 150)       Dense FAISS Search (Top 20) + Sparse BM25 Search (Top 20)
  │                                               │
Sentence Transformer Embeddings                  Reciprocal Rank Fusion (RRF)
  │                                               │
FAISS Index & Metadata Storage                   Maximal Marginal Relevance (MMR)
                                                  │
                                                 Cross-Encoder Re-ranking (Top 5)
                                                  │
                                                 Context Compression & Formatting
                                                  │
                                                 Grounded LLM Generation (Groq)
                                                  │
                                                 Grounded Answer + Citations
```

---

## 3. Key Concepts Explained

### 3.1 Similarity Search vs. Re-ranking
- **Similarity Search (Bi-Encoder)**: Separately embeds query $q$ and document $d$ into vector space ($E(q)$ and $E(d)$) and calculates dot product / cosine distance. Fast ($O(\text{index size})$), but ignores fine-grained token-level cross-interactions.
- **Re-ranking (Cross-Encoder)**: Feeds query and document jointly into a full transformer self-attention layer $(q, d)$. Learns complex semantic nuance and negation. Slower, so it is applied only to top candidates returned by similarity search.

### 3.2 Maximal Marginal Relevance (MMR)
MMR balances relevance and diversity to prevent returning multiple identical chunks:
$$\text{MMR} = \arg \max_{d_i \in R \setminus S} \left[ \lambda \text{Sim}_1(d_i, q) - (1 - \lambda) \max_{d_j \in S} \text{Sim}_2(d_i, d_j) \right]$$
where $\lambda = 0.7$ sets the balance between relevance ($\lambda \to 1$) and novelty ($\lambda \to 0$).

### 3.3 Hybrid Search & Reciprocal Rank Fusion (RRF)
Combines dense semantic vector retrieval (FAISS) and sparse keyword matching (BM25):
$$\text{RRF\_Score}(d) = \frac{1}{60 + \text{Rank}_{\text{Dense}}(d)} + \frac{1}{60 + \text{Rank}_{\text{BM25}}(d)}$$

### 3.4 OCR & Image Understanding Pipeline
When images (`.png`, `.jpg`, `.jpeg`, `.webp`) or scanned PDF pages (selectable text < 30 chars) are uploaded:
1. Image is auto-rotated and preprocessed (EXIF handling, RGB conversion).
2. `pytesseract` extracts text lines; if Tesseract binary is missing, `easyocr` (CPU mode) executes as a fallback.
3. Extracted text is cleaned and split using recursive chunking with metadata tag `extraction_method: "ocr"`.

---

## 4. Installation & Environment Setup

### Prerequisites
- Python 3.10+
- Tesseract OCR (Optional for `pytesseract`; `easyocr` is used as fallback).

### Step 1: Clone & Setup Virtual Environment
```bash
git clone <repository_url>
cd pro-rag

python -m venv venv
# On Windows PowerShell:
.\venv\Scripts\Activate.ps1
# On Linux/macOS:
source venv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Configure Environment Variables
Copy `.env.example` to `.env` and fill in your settings:
```bash
cp .env.example .env
```

`.env` configuration details:
```env
GROQ_API_KEY=your_groq_api_key_here
LLM_MODEL=llama-3.3-70b-versatile

EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2

CHUNK_SIZE=800
CHUNK_OVERLAP=150

TOP_K=20
RERANK_TOP_K=5
MMR_LAMBDA=0.7

FAISS_INDEX_PATH=data/faiss/index.faiss
METADATA_PATH=data/faiss/metadata.pkl

UPLOAD_DIR=data/uploads
EXTRACTED_DIR=data/extracted
```

---

## 5. Running the Application Locally

Start the FastAPI application with Uvicorn:
```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
- Interactive Swagger API Documentation: `http://localhost:8000/docs`
- ReDoc API Documentation: `http://localhost:8000/redoc`

---

## 6. REST API Endpoints & Example Curl Requests

### 1. Health Check
```http
GET /health
```
```bash
curl -X GET "http://localhost:8000/health"
```

### 2. Upload & Ingest Document
```http
POST /upload
```
```bash
curl -X POST "http://localhost:8000/upload" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@sample_document.pdf"
```

### 3. Query RAG System
```http
POST /query
```
```bash
curl -X POST "http://localhost:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Where is ABC Technologies headquartered?",
    "session_id": "session_123"
  }'
```

Response:
```json
{
  "answer": "ABC Technologies is headquartered in Chennai.",
  "rewritten_query": null,
  "sources": [
    {
      "filename": "company_info.pdf",
      "file_type": "pdf",
      "page_number": 1,
      "chunk_id": "doc_a1b2_p1_c1",
      "document_id": "doc_a1b2",
      "score": 0.9412,
      "source": "company_info.pdf",
      "extraction_method": "direct_text"
    }
  ]
}
```

### 4. Search & Debug Endpoint (Pipeline Evaluation without LLM)
```http
POST /search
```
```bash
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{
    "question": "headquarters location",
    "top_k": 20,
    "rerank_top_k": 5,
    "mmr_lambda": 0.7
  }'
```

### 5. List Indexed Documents
```http
GET /documents
```
```bash
curl -X GET "http://localhost:8000/documents"
```

### 6. Delete Document
```http
DELETE /documents/{document_id}
```
```bash
curl -X DELETE "http://localhost:8000/documents/doc_a1b2"
```

---

## 7. Running with Docker

Build Docker image:
```bash
docker build -t pro-rag-app .
```

Run Docker container:
```bash
docker run -d -p 8000:8000 --env-file .env --name pro-rag-container pro-rag-app
```

The application will bind automatically to `$PORT` or `8000`.

---

## 8. RAG Evaluation Metrics

Run automated retrieval precision/recall and MRR benchmark:
```bash
python evaluation/evaluate_retrieval.py
```

Run context relevance and faithfulness evaluator:
```bash
python evaluation/evaluate_rag.py
```

Run test suite:
```bash
pytest tests/
```

---

## 9. Project Directory Structure

```text
pro-rag/
│
├── app/
│   ├── main.py                # FastAPI application entrypoint & startup
│   ├── api/
│   │   ├── upload.py          # Document upload & ingestion endpoint
│   │   ├── query.py           # Grounded RAG query endpoint
│   │   ├── documents.py       # Document management (list, delete)
│   │   ├── health.py          # System health check endpoint
│   │   └── search.py          # Debug/retrieval inspection endpoint
│   │
│   ├── services/
│   │   ├── document_service.py # Text parsing & document-aware chunking
│   │   ├── pdf_service.py      # PDF text extraction & OCR fallback
│   │   ├── ocr_service.py      # Tesseract / EasyOCR image reader
│   │   ├── embedding_service.py# SentenceTransformers embedding model
│   │   ├── llm_service.py      # Groq LLM & grounded completion generator
│   │   └── query_service.py    # Conversation memory & query rewriter
│   │
│   ├── retrieval/
│   │   ├── dense_retriever.py  # Vector similarity retriever (FAISS)
│   │   ├── bm25_retriever.py   # Sparse keyword retriever (BM25)
│   │   ├── hybrid_retriever.py # Reciprocal Rank Fusion (RRF)
│   │   ├── mmr.py              # Maximal Marginal Relevance (MMR)
│   │   ├── reranker.py         # Cross-Encoder re-ranker
│   │   └── context_compressor.py# Context compressor & citation formatter
│   │
│   ├── vectorstore/
│   │   └── faiss_store.py      # Persistent FAISS index manager
│   │
│   ├── models/
│   │   └── schemas.py          # Pydantic data transfer objects
│   │
│   ├── config/
│   │   └── settings.py         # Environmental settings manager
│   │
│   └── utils/
│       └── file_utils.py       # File validation & security helpers
│
├── data/                      # Persistent storage directories
│   ├── uploads/
│   ├── faiss/
│   └── extracted/
│
├── evaluation/                # RAG Evaluation Suite
│   ├── evaluate_retrieval.py
│   └── evaluate_rag.py
│
├── tests/                     # Unit & integration test cases
│   ├── test_ocr.py
│   ├── test_faiss.py
│   ├── test_retrieval.py
│   └── test_api.py
│
├── .env                       # Environment variables configuration
├── .env.example               # Environmental template
├── .gitignore                 # Git exclusion patterns
├── requirements.txt           # Python dependencies
├── README.md                  # System documentation
└── Dockerfile                 # Production container setup
```
