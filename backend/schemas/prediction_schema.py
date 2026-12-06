from datetime import date

from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    Date: date
    City_Area: str = Field(min_length=1)
    Population: float = Field(gt=0)
    Temperature_C: float = Field(ge=-10, le=60)
    Rainfall_mm: float = Field(ge=0)
    Humidity_pct: float = Field(ge=0, le=100)


class PredictionResponse(BaseModel):
    predicted_consumption_mld: float
