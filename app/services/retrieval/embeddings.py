import time
import logfire
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from app.config import settings

BATCH_SIZE = 50
_GEMINI_DIM = 3072
_FALLBACK_DIM = 768

_active_model = None
_model_type: str | None = None


def _probe_gemini():
    """
    Try one embed call to verify Gemini is reachable. Returns model or None.
    """
    try:
        embedding_model = GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-2-preview",
            google_api_key=settings.GEMINI_API_KEY
        )

        embedding_model.embed_query("probe")
        logfire.info("Gemini embeddings ready (gemini-embedding-2-preview, 3072-dim).")
        return embedding_model

    except Exception as e:
        logfire.warning(f"Gemini probe failed: {e}. Will use sentence-transformers fallback.")
        return None


def _load_fallback():
    from sentence_transformers import SentenceTransformer
    logfire.info("Loading sentence-transformers fallback (all-mpnet-base-v2, 768-dim).")
    return SentenceTransformer("all-mpnet-base-v2")


def _init():
    """Initialize the embedding model once per process."""

    global _active_model, _model_type

    if _active_model is not None:
        return

    gemini = _probe_gemini()

    if gemini:
        _active_model = gemini
        _model_type = "gemini"
    else:
        _active_model = _load_fallback()
        _model_type = "fallback"


def get_embedding_dim() -> int:
    """Return the embedding dimension of the active model."""

    _init()

    return _GEMINI_DIM if _model_type == "gemini" else _FALLBACK_DIM


def _embed_batch(batch: list[str]) -> list[list[float]]:
    """Generate embeddings with retry handling for Gemini rate limits."""

    if _model_type == "gemini":
        max_attempts = 4

        for attempt in range(max_attempts):
            try:
                return _active_model.embed_documents(batch)

            except Exception as e:
                err = str(e).lower()

                is_rate_limit = any(
                    keyword in err
                    for keyword in (
                        "429",
                        "rate",
                        "quota",
                        "resource_exhausted"
                    )
                )

                if not is_rate_limit:
                    raise

                if attempt == max_attempts - 1:
                    logfire.error(
                        f"Gemini rate limit persisted: {e}"
                    )
                    raise

                # Gemini's error can specify a retry delay.
                wait = 60 * (attempt + 1)

                logfire.warning(
                    f"Gemini rate limit hit. "
                    f"Retrying in {wait}s "
                    f"(attempt {attempt + 1}/{max_attempts})."
                )

                time.sleep(wait)

    return _active_model.encode(
        batch,
        show_progress_bar=False
    ).tolist()


def embed_query(query: str) -> list[float]:
    """Generate an embedding for a single query using the active model."""

    _init()

    if _model_type == "gemini":
        return _active_model.embed_query(query)

    return _active_model.encode(
        [query],
        show_progress_bar=False
    )[0].tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for multiple texts in batches."""

    if not texts:
        return []

    _init()
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), BATCH_SIZE):
        batch = texts[i: i + BATCH_SIZE]

        with logfire.span(
                "Embed batch",
                model=_model_type,
                start=i,
                size=len(batch)
        ):
            all_embeddings.extend(_embed_batch(batch))

    return all_embeddings
