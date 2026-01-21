import os
from pathlib import Path
from dotenv import load_dotenv
from pydantic_settings import BaseSettings

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
VECTORSTORE_DIR = DATA_DIR / "vectorstore"


class Settings(BaseSettings):
    
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    llm_model: str = os.getenv("LLM_MODEL", "llama-3.1-8b-instant")
    
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    
    top_k_results: int = int(os.getenv("TOP_K_RESULTS", "4"))
    
    class Config:
        env_file = ".env"
        extra = "allow"


def get_settings() -> Settings:
    return Settings()


def validate_settings() -> tuple[bool, str]:
    settings = get_settings()
    
    if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
        return False, "Groq API key not configured. Get a FREE key at https://console.groq.com"
    
    return True, "Configuration valid."
