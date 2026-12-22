import logfire
from portkey_ai import createHeaders, PORTKEY_GATEWAY_URL
from langchain_openai import ChatOpenAI

from app.config import settings


# -------- PORTKEY GATEWAY CONFIG --------
GATEWAY_CONFIG = {
    "strategy": {
        "mode": "fallback"
    },

    "cache": {
        "mode": "simple"
    },

    "retry": {
        "attempts": 2,
        "on_status_codes": [429, 503]
    },

    "targets": [
        {
            "override_params": {
                "model": f"@{settings.GROQ_SLUG}/{settings.GROQ_MODEL}"
            }
        },
        {
            "override_params": {
                "model": (
                    f"@{settings.GROQ_SLUG_2}/"
                    f"{settings.GROQ_FALLBACK_MODEL}"
                )
            }
        }
    ]
}


def get_langchain_llm(feature: str = "rag") -> ChatOpenAI:
    """
    Returns a Portkey-backed ChatOpenAI instance.

    Portkey handles provider routing, retries, fallback,
    and caching. LangChain handles application orchestration.
    """

    if not settings.PORTKEY_API_KEY:
        raise ValueError("PORTKEY_API_KEY is missing")

    if not settings.GROQ_SLUG or not settings.GROQ_SLUG_2:
        raise ValueError("Portkey provider slugs are missing")

    try:
        return ChatOpenAI(
            api_key=settings.PORTKEY_API_KEY,
            base_url=PORTKEY_GATEWAY_URL,
            model=(
                f"@{settings.GROQ_SLUG}/"
                f"{settings.GROQ_MODEL}"
            ),
            temperature=0,
            default_headers=createHeaders(
                api_key=settings.PORTKEY_API_KEY,
                config=GATEWAY_CONFIG,
                metadata={
                    "feature": feature,
                    "_user": "rag_system",
                    "environment": "production"
                }
            )
        )

    except Exception:
        logfire.exception("Failed to initialize Portkey LLM")
        raise
