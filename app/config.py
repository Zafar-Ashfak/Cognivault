import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # -------- GEMINI EMBEDDINGS --------
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

    # -------- VECTOR DATABASE (ZILLIZ) --------
    ZILLIZ_CLOUD_URI = os.getenv("ZILLIZ_CLOUD_URI")
    ZILLIZ_CLOUD_TOKEN = os.getenv("ZILLIZ_CLOUD_TOKEN")
    ZILLIZ_COLLECTION = os.getenv("ZILLIZ_COLLECTION", "cognivault")

    # -------- REASONING ENGINE (GROQ) --------
    GROQ_API_KEY = os.getenv("GROQ_API_KEY")
    GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    GROQ_FALLBACK_MODEL = os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")

    # -------- LLM GATEWAY (PORTKEY) --------
    PORTKEY_API_KEY = os.getenv("PORTKEY_API_KEY")
    GROQ_SLUG = os.getenv("GROQ_SLUG", "rag")
    GROQ_SLUG_2 = os.getenv("GROQ_SLUG_2", "brag")

    # -------- OBSERVABILITY (LANGSMITH) --------
    LANGSMITH_TRACING = os.getenv("LANGSMITH_TRACING", "false").lower() == "true"
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "cognivault")
    LANGSMITH_ENDPOINT = os.getenv(
        "LANGSMITH_ENDPOINT",
        "https://api.smith.langchain.com"
    )


settings = Settings()
