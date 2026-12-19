import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # API & LLM
    GROQ_API_KEY: str = "your groq api key"
    LLM_MODEL: str = "gpt-oss-120b"

    # Embedding & Reranker Models
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    RERANKER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # Document Processing & Chunking
    CHUNK_SIZE: int = 800
    CHUNK_OVERLAP: int = 150

    # Retrieval Pipeline Parameters
    TOP_K: int = 20
    RERANK_TOP_K: int = 5
    MMR_LAMBDA: float = 0.7

    # Data & Persistence Paths
    FAISS_INDEX_PATH: str = "data/faiss/index.faiss"
    METADATA_PATH: str = "data/faiss/metadata.pkl"
    UPLOAD_DIR: str = "data/uploads"
    EXTRACTED_DIR: str = "data/extracted"

    # System & Logging
    LOG_LEVEL: str = "INFO"
    ENVIRONMENT: str = "development"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    def ensure_directories(self):
        """Create storage directories if they do not exist."""
        for path_str in [self.UPLOAD_DIR, self.EXTRACTED_DIR, os.path.dirname(self.FAISS_INDEX_PATH)]:
            if path_str:
                Path(path_str).mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_directories()
