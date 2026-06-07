from fastapi import FastAPI, HTTPException
from app.schemas import FormRecommendRequest, FormRecommendResponse
from app.recommender import GiftRecommender


app = FastAPI(
    title="Gift Recommendation API",
    description="API для рекомендательной системы выбора подарков",
    version="0.1.0",
)

recommender: GiftRecommender | None = None


@app.on_event("startup")
def startup_event():
    global recommender
    recommender = GiftRecommender()


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/recommend/form", response_model=FormRecommendResponse)
def recommend_form(request: FormRecommendRequest):
    if recommender is None:
        raise HTTPException(status_code=500, detail="Рекомендательная система не инициализирована")

    try:
        return recommender.recommend_by_form(request.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))