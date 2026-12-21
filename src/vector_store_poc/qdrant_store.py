import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    Range,
    VectorParams,
)
from vector_store_poc.schemas import Product, SearchHit

load_dotenv()

COLLECTION_NAME = "d2c_products"


class QdrantVectorStore:
    def __init__(self) -> None:
        self._client = QdrantClient(
            url=os.environ["QDRANT_URL"],
            api_key=os.environ["QDRANT_API_KEY"],
        )
        self._init_collection()

    def _init_collection(self) -> None:
        if not self._client.collection_exists(COLLECTION_NAME):
            self._client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=768, distance=Distance.COSINE),
            )
            # Production Best Practice: Filterable payload fields par index banayein
            self._client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name="in_stock",
                field_schema=PayloadSchemaType.BOOL,
            )
            self._client.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name="price_inr",
                field_schema=PayloadSchemaType.INTEGER,
            )

    def upsert_products(self, items: list[tuple[Product, list[float]]]) -> None:
        # PointStruct mein json ko as batch call insert kar deta jo postgres mein loop se fast hota hain
        points = [
            PointStruct(
                id=product.id,
                vector=vector,
                payload=product.model_dump(),
            )
            for product, vector in items
        ]
        self._client.upsert(collection_name=COLLECTION_NAME, points=points)

    def search(self, query_vec: list[float], max_price: int, top_k: int = 3) -> list[SearchHit]:
        response = self._client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vec,
            query_filter=Filter(
                must=[
                    FieldCondition(key="in_stock", match=MatchValue(value=True)),
                    FieldCondition(key="price_inr", range=Range(lte=max_price)),
                ]
            ),
            limit=top_k,
        )

        return [
            SearchHit(
                product_id=int(hit.id),
                name=hit.payload["name"],
                price_inr=int(hit.payload["price_inr"]),
                score=round(float(hit.score), 4),
            )
            for hit in response.points
        ]