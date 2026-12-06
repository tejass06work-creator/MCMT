from qdrant_client import AsyncQdrantClient
from qdrant_client.models import Distance, VectorParams
from app.core.config import settings

qdrant_client = AsyncQdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)

APPEARANCE_COLLECTION = "appearance_embeddings"
FACE_COLLECTION = "face_embeddings"

async def init_qdrant_collections():
    existing = await qdrant_client.get_collections()
    existing_names = {col.name for col in existing.collections}

    if APPEARANCE_COLLECTION not in existing_names:
        await qdrant_client.create_collection(
            collection_name=APPEARANCE_COLLECTION,
            vectors_config=VectorParams(size=256, distance=Distance.COSINE),
        )

    if FACE_COLLECTION not in existing_names:
        await qdrant_client.create_collection(
            collection_name=FACE_COLLECTION,
            vectors_config=VectorParams(size=512, distance=Distance.COSINE),
        )