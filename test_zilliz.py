from pymilvus import MilvusClient
from app.config import settings

client = MilvusClient(
    uri=settings.ZILLIZ_CLOUD_URI,
    token=settings.ZILLIZ_CLOUD_TOKEN
)

collection = settings.ZILLIZ_COLLECTION

print("Collection exists:", client.has_collection(collection))
print("Total vectors:", client.get_collection_stats(collection))