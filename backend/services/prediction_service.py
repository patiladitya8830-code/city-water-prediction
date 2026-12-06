import json
from pathlib import Path

import joblib

from ml.data_preprocessing import prepare_features, validate_prediction_input


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "ml" / "models" / "best_water_model.joblib"
META_PATH = PROJECT_ROOT / "ml" / "models" / "model_metadata.json"


class PredictionService:
    def __init__(self) -> None:
        self.model = None
        self.metadata = None

    def load(self) -> None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run python train_model.py."
            )
        if not META_PATH.exists():
            raise FileNotFoundError(
                f"Model metadata not found at {META_PATH}. Run python train_model.py."
            )
        self.model = joblib.load(MODEL_PATH)
        self.metadata = json.loads(META_PATH.read_text(encoding="utf-8"))

    def predict(self, data: dict) -> float:
        if self.model is None:
            self.load()

        raw = validate_prediction_input(data)
        prediction = float(self.model.predict(prepare_features(raw))[0])
        return max(prediction, 0.0)
