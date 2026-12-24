import logfire
from pymilvus import MilvusClient
from app.config import settings
from app.services.retrieval.embeddings import embed_query


# Initialize Zilliz Client
client = MilvusClient(
    uri=settings.ZILLIZ_CLOUD_URI,
    token=settings.ZILLIZ_CLOUD_TOKEN,
    timeout=30
)


def search_enterprise_knowledge(query: str, limit: int = 8):
    """
    Performs a similarity search in the enterprise knowledge base
    using Zilliz Cloud.
    """
    try:
        query_vector = embed_query(query)

        response = client.search(
            collection_name=settings.ZILLIZ_COLLECTION,
            data=[query_vector],
            limit=limit,
            output_fields=["text", "source", "source_type"],
            search_params={
                "metric_type": "COSINE",
                "params": {}
            }
        )

        results = []

        for hit in response[0]:
            results.append({
                "content": hit.get("entity", {}).get("text", ""),
                "source": hit.get("entity", {}).get("source", "Unknown"),
                "source_type": hit.get("entity", {}).get("source_type", "Unknown"),
                "score": hit.get("distance", 0.0)
            })

        return results

    except Exception as e:
        logfire.error(f"Zilliz search failed: {e}")
        return []
