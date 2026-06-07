from pydantic import BaseModel, Field
from typing import List, Optional


class FormRecommendRequest(BaseModel):
    recipient: Optional[str] = None
    age: Optional[int] = None
    occasion: Optional[str] = None

    budget_min: Optional[int] = None
    budget_max: Optional[int] = None

    interests: List[str] = Field(default_factory=list)
    gift_style: List[str] = Field(default_factory=list)
    favorite_brands: List[str] = Field(default_factory=list)
    exclusions: List[str] = Field(default_factory=list)
    already_has: List[str] = Field(default_factory=list)

    comment: Optional[str] = None
    top_k: int = 10


class RecommendationItem(BaseModel):
    item_id: int | str
    title: str
    brand: str | None = None
    category: str | None = None
    price: float | None = None
    rating: float | None = None
    feedbacks: int | float | None = None
    url: str | None = None

    similarity_score: float
    final_score: float

    reasons: List[str] = Field(default_factory=list)


class FormRecommendResponse(BaseModel):
    profile_text: str
    profile_core_text: str
    recommendations: List[RecommendationItem]