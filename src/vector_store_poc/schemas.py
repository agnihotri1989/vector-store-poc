from pydantic import BaseModel, Field


class Product(BaseModel):
    id: int = Field(ge=1)  # Integer ID: Postgres PRIMARY KEY aur Qdrant Point ID dono mein clean chalta hai
    name: str
    description: str
    category: str
    price_inr: int = Field(gt=0)
    in_stock: bool = True


class SearchHit(BaseModel):
    product_id: int
    name: str
    price_inr: int
    score: float