import os
from langchain_ollama import ChatOllama, OllamaEmbeddings


LLM_MODEL = os.getenv("LLM_MODEL", "gemma4:e2b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text:latest")

# Захисні обмеження для ReAct-агента
MAX_STEPS = 10
TIMEOUT_SECONDS = 120.0
SQLITE_DB_PATH = "travel_checkpoints.db"
TRAJECTORY_LOG_PATH = "trajectory.json"


def get_llm(temperature: float = 0.0) -> ChatOllama:
    """Повертає екземпляр LLM для агента."""
    return ChatOllama(model=LLM_MODEL, temperature=temperature)


def get_embeddings() -> OllamaEmbeddings:
    """Повертає модель ембедингів для ChromaDB."""
    return OllamaEmbeddings(model=EMBED_MODEL)