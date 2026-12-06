from fastapi import APIRouter, HTTPException

from backend.schemas.prediction_schema import (
    PredictionRequest,
    PredictionResponse,
)
from backend.services.prediction_service import PredictionService

router = APIRouter(prefix="/predictions", tags=["predictions"])
prediction_service = PredictionService()


@router.post("", response_model=PredictionResponse)
def create_prediction(request: PredictionRequest) -> PredictionResponse:
    try:
        prediction = prediction_service.predict(request.model_dump())
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return PredictionResponse(predicted_consumption_mld=prediction)
