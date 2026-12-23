
import logfire
from portkey_ai import Portkey, createHeaders, PORTKEY_GATEWAY_URL
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from groq import Groq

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


# Portkey is optional: without a key, call Groq directly.
USE_PORTKEY = bool(settings.PORTKEY_API_KEY)

if not USE_PORTKEY and not settings.GROQ_API_KEY:
    raise ValueError("Set PORTKEY_API_KEY or GROQ_API_KEY in .env")


# -------- NATIVE CLIENT --------
if USE_PORTKEY:
    portkey_client = Portkey(
        api_key=settings.PORTKEY_API_KEY,
        config=GATEWAY_CONFIG
    )
else:
    logfire.warning("PORTKEY_API_KEY is empty. Calling Groq directly (no gateway cache).")
    groq_client = Groq(api_key=settings.GROQ_API_KEY, max_retries=2)


def create_completion(messages: list[dict], temperature: float = 0.1):
    """Chat completion through Portkey, or Groq with a backup model."""

    if USE_PORTKEY:
        return portkey_client.chat.completions.create(
            model=f"@{settings.GROQ_SLUG}/{settings.GROQ_MODEL}",
            messages=messages,
            temperature=temperature
        )

    try:
        return groq_client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=messages,
            temperature=temperature
        )
    except Exception as e:
        logfire.warning(f"Primary model failed: {e}. Trying the backup model.")
        return groq_client.chat.completions.create(
            model=settings.GROQ_FALLBACK_MODEL,
            messages=messages,
            temperature=temperature
        )


# -------- LANGCHAIN CLIENT --------
def get_langchain_llm(feature: str = "rag"):
    """
    Returns a Portkey-backed ChatOpenAI, or ChatGroq when there is no Portkey key.
    """

    if not USE_PORTKEY:
        primary = ChatGroq(
            api_key=settings.GROQ_API_KEY,
            model=settings.GROQ_MODEL,
            temperature=0
        )
        backup = ChatGroq(
            api_key=settings.GROQ_API_KEY,
            model=settings.GROQ_FALLBACK_MODEL,
            temperature=0
        )
        return primary.with_fallbacks([backup])

    if not settings.GROQ_SLUG:
        raise ValueError("GROQ_SLUG is missing")

    return ChatOpenAI(
        api_key=settings.PORTKEY_API_KEY,
        base_url=PORTKEY_GATEWAY_URL,
        model=f"@{settings.GROQ_SLUG}/{settings.GROQ_MODEL}",
        temperature=0,
        default_headers=createHeaders(
            api_key=settings.PORTKEY_API_KEY,
            config=GATEWAY_CONFIG,
            metadata={
                "feature": feature,
                "_user": "rag_system",
                "environment": "development"
            }
        )
    )


# -------- CACHE STATUS --------
def extract_cache_status(response) -> str | None:
    """
    Extracts the Portkey cache status from response headers.
    """

    for attr in ("_raw_response", "_response", "_http_response"):
        raw_response = getattr(response, attr, None)

        if raw_response is not None:
            headers = getattr(raw_response, "headers", {})

            status = headers.get("x-portkey-cache-status")

            if status:
                return status.upper()

    return None
