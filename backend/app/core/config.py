from pydantic_settings import BaseSettings
from pydantic import ConfigDict
from functools import lru_cache


class Settings(BaseSettings):
    PROJECT_NAME: str = "docsChat"
    API_V1_STR: str = "/api/v1"
    VERSION: str = "1.0.0"

    # Database
    POSTGRES_SERVER: str = "localhost"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "postgres"
    POSTGRES_DB: str = "docschat"

    # LLM — Groq (free tier, no credit card)
    GROQ_API_KEY: str = ""
    GROQ_MODEL: str = "llama-3.3-70b-versatile"

    # Embeddings — fastembed (100% local, no API key)
    EMBEDDING_MODEL: str = "BAAI/bge-small-en-v1.5"
    EMBEDDING_DIM: int = 384  # bge-small-en-v1.5 output dim

    # RAG tuning
    CHUNK_SIZE: int = 400       # tokens per chunk
    CHUNK_OVERLAP: int = 80     # token overlap between chunks
    TOP_K_CHUNKS: int = 5       # number of chunks to retrieve
    MAX_CONTEXT_TOKENS: int = 6000  # max context fed to LLM

    @property
    def DATABASE_URL(self) -> str:
        return (
            f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}"
            f"@{self.POSTGRES_SERVER}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"
        )

    model_config = ConfigDict(case_sensitive=True, env_file=".env", extra="ignore")


@lru_cache()
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
