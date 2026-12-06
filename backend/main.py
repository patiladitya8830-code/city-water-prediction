from fastapi import FastAPI

from backend.routes.prediction import router as prediction_router

app = FastAPI(
    title="City Water Prediction API",
    version="1.0.0",
)

app.include_router(prediction_router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
