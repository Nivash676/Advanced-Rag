import logging
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from app.config.settings import settings
from app.api import health, upload, query, documents, search
from app.vectorstore.faiss_store import vector_store

from contextlib import asynccontextmanager

# Configure structured logging
logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
)
logger = logging.getLogger("pro_rag")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan handler: ensure storage directories exist and pre-warm vector store index."""
    logger.info("Initializing Pro RAG Backend Service...")
    settings.ensure_directories()
    vector_store.load_index()
    logger.info(f"Pro RAG Service Ready. Indexed Documents: {len(vector_store.get_all_documents())}")
    yield


app = FastAPI(
    title="Production-Ready Pro RAG API",
    description="Advanced RAG pipeline with Hybrid Search, BM25, RRF, MMR, Cross-Encoder Reranking, OCR, and Grounded Citations.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan
)

# Enable CORS for web frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Routers
app.include_router(health.router)
app.include_router(upload.router)
app.include_router(query.router)
app.include_router(documents.router)
app.include_router(search.router)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler for unhandled errors."""
    logger.error(f"Unhandled server exception: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred. Please check system logs for details."}
    )
