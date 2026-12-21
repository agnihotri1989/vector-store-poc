import time
from rich.console import Console
from rich.table import Table

from vector_store_poc.embedder import embed_text
from vector_store_poc.pgvector_store import PgVectorStore
from vector_store_poc.qdrant_store import QdrantVectorStore
from vector_store_poc.schemas import Product, SearchHit

console = Console()


def show_table(title: str, hits: list[SearchHit], latency_ms: float) -> None:
    table = Table(title=f"{title}  ({latency_ms:.1f} ms)")
    table.add_column("ID", style="cyan", justify="center")
    table.add_column("Product", style="white")
    table.add_column("Price (₹)", style="yellow", justify="right")
    table.add_column("Cosine Score", style="green", justify="right")

    for h in hits:
        table.add_row(str(h.product_id), h.name, f"₹{h.price_inr}", f"{h.score:.4f}")
    console.print(table)
    console.print()

def main() -> None:
    catalog = [
        Product(
            id=1,
            name="Peri-Peri Roasted Makhana (100g)",
            description="Low calorie crunchy foxnuts, high protein guilt-free desk snack for office.",
            category="snacks",
            price_inr=249,
            in_stock=True,
        ),
        Product(
            id=2,
            name="Dark Chocolate Whey Protein Bar (Pack of 6)",
            description="20g protein per bar, zero added sugar, energy bar for gym and work.",
            category="snacks",
            price_inr=599,  # Filter se bahar hoga (> ₹400)
            in_stock=True,
        ),
        Product(
            id=3,
            name="Roasted Almonds & Pumpkin Seeds Mix",
            description="Healthy trail mix rich in plant protein and omega-3 for evening hunger.",
            category="snacks",
            price_inr=349,
            in_stock=True,
        ),
        Product(
            id=4,
            name="Millet Protein Cookies (Zero Maida)",
            description="Healthy jowar and ragi protein biscuits for tea time.",
            category="snacks",
            price_inr=199,
            in_stock=False,  # Filter se bahar hoga (out of stock!)
        ),
        Product(
            id=5,
            name="Stainless Steel Insulated Coffee Mug",
            description="Leak-proof travel tumbler keeps chai and coffee hot for 6 hours.",
            category="accessories",
            price_inr=399,
            in_stock=True,
        ),
    ]

    console.print("[bold magenta]1. Generating Gemini Embeddings (ek hi baar dono stores ke liye)...[/bold magenta]")
    embedded_items = [
        (p, embed_text(f"{p.name}. {p.description}", task_type="RETRIEVAL_DOCUMENT"))
        for p in catalog
    ]
    console.print("[bold magenta]2. Upserting into Neon pgvector Cloud & Qdrant Cloud...[/bold magenta]")
    pg_store = PgVectorStore()
    qdrant_store = QdrantVectorStore()

    pg_store.upsert_products(embedded_items)
    qdrant_store.upsert_products(embedded_items)
    console.print("[green]✔ Dono cloud vector stores synced![/green]\n")

    query = "office mein khane ke liye healthy protein snack"
    max_price = 400
    console.print(f"[bold cyan]Query:[/bold cyan] '{query}'  |  [bold yellow]Filter:[/bold yellow] in_stock=True & price <= ₹{max_price}\n")

    query_vec = embed_text(query, task_type="RETRIEVAL_QUERY")

    # Test A: Neon pgvector Cloud
    t0 = time.perf_counter()
    pg_hits = pg_store.search(query_vec, max_price=max_price, top_k=3)
    pg_ms = (time.perf_counter() - t0) * 1000
    show_table("NEON PGVECTOR CLOUD (SQL + Vector)", pg_hits, pg_ms)

    # Test B: Qdrant Cloud
    t1 = time.perf_counter()
    qdrant_hits = qdrant_store.search(query_vec, max_price=max_price, top_k=3)
    qdrant_ms = (time.perf_counter() - t1) * 1000
    show_table("QDRANT CLOUD (Purpose-Built Vector DB)", qdrant_hits, qdrant_ms)

if __name__ == "__main__":
    main()