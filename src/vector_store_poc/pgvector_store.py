import os
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from schemas import Product, SearchHit

load_dotenv()   


class PgVectorStore:
    def __init__(self) -> None:
        self._dsn = os.environ["NEON_DATABASE_URL"]
        self._init_schema()

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self._dsn, autocommit=True)
        register_vector(conn)
        return conn

    def _init_schema(self) -> None:
        # Pehle extension enable karo, uske baad table aur HNSW index banao
        with psycopg.connect(self._dsn, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS products (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    category TEXT NOT NULL,
                    price_inr INTEGER NOT NULL,
                    in_stock BOOLEAN NOT NULL,
                    embedding vector(768) NOT NULL
                );
                """
            )
            # Production Index: HNSW fast approximate vector search ke liye
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS products_embedding_hnsw_idx
                ON products USING hnsw (embedding vector_cosine_ops);
                """
            )

    def upsert_products(self, items: list[tuple[Product, list[float]]]) -> None:
        with self._connect() as conn:
            for product, vector in items:
                conn.execute(
                    """
                    INSERT INTO products (id, name, description, category, price_inr, in_stock, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        name = EXCLUDED.name,
                        description = EXCLUDED.description,
                        price_inr = EXCLUDED.price_inr,
                        in_stock = EXCLUDED.in_stock,
                        embedding = EXCLUDED.embedding;
                    """,
                    (
                        product.id,
                        product.name,
                        product.description,
                        product.category,
                        product.price_inr,
                        product.in_stock,
                        vector,
                    ),
                )

    def search(self, query_vec: list[float], max_price: int, top_k: int = 3) -> list[SearchHit]:
        # Database se temporary connection kholta hai.
        # with ka fayda yeh hai ki kaam khatam hote hi connection automatically band ho jata hai (memory/connection leak nahi hota).
        with self._connect() as conn:
            # `<=>` cosine distance deta hai (0 = exact match), isliye `1 - distance` = similarity score
            # yahan embedding <=> %s::vector Cosine Distance hain
            # ye <=> pgvector ka special operator hai jo do vectors ke beech ka distance (faasla) nikalta hai.
            # 0 ka matlab = exact same meaning (0 distance).
            # Jitna bada number = utna alag product.
            # ::vector ka matlab hai Python ki list ko SQL mein vector type ki tarah treat karo.
            # 1 - (embedding <=> %s::vector) AS score
            # Insaan ke liye "distance" se zyada "similarity score" samajhna aasaan hota hai (jaise 0.92 matlab 92% match)
            # Agar distance 0 (exact match) -> 1 - 0 = 1.0 (100% match)
            # Agar distance 0.2 -> 1 - 0.2 = 0.8 (80% match)
            # ORDER BY embedding <=> %s::vector LIMIT %s; Distance ke hisaab se chhote se bade order (ascending) mein sort karo — matlab sabse close match sabse upar.
            rows = conn.execute(
                """
                SELECT id, name, price_inr, 1 - (embedding <=> %s::vector) AS score
                FROM products
                WHERE in_stock = TRUE AND price_inr <= %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
                """,
                (query_vec, max_price, query_vec, top_k),
              ).fetchall()    
        return [
            SearchHit(product_id=r[0], name=r[1], price_inr=r[2], score=round(float(r[3]), 4))
            for r in rows
        ]