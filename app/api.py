"""REST API for EcoVision.

Run with: uvicorn app.api:app --reload
"""

import io
from functools import lru_cache

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from app import database
from app.config import Settings, get_settings
from app.model import Classifier, load_classifier

app = FastAPI(
    title="EcoVision API",
    description="Image classification with prediction history.",
    version="0.1.0",
)


@lru_cache
def get_classifier() -> Classifier:
    """Load the model once and reuse it for every request."""
    return load_classifier(get_settings().checkpoint_path)


def get_app_settings() -> Settings:
    return get_settings()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    classifier: Classifier = Depends(get_classifier),
    settings: Settings = Depends(get_app_settings),
) -> dict:
    """Classify an uploaded image and store the top result in the history."""
    content = await file.read()
    try:
        image = Image.open(io.BytesIO(content))
        image.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="The file is not a valid image.")

    predictions = classifier.predict(image, top_k=settings.top_k)
    best = predictions[0]

    connection = database.connect(settings.database_path)
    try:
        prediction_id = database.save_prediction(
            connection,
            filename=file.filename or "upload",
            model_name=classifier.model_name,
            label=best.label,
            confidence=best.confidence,
        )
    finally:
        connection.close()

    return {
        "id": prediction_id,
        "filename": file.filename,
        "model": classifier.model_name,
        "predictions": [
            {"label": p.label, "confidence": round(p.confidence, 4)} for p in predictions
        ],
    }


@app.get("/predictions")
def predictions(
    limit: int = Query(50, ge=1, le=500),
    settings: Settings = Depends(get_app_settings),
) -> list[dict]:
    """Return the most recent predictions."""
    connection = database.connect(settings.database_path)
    try:
        return database.list_predictions(connection, limit=limit)
    finally:
        connection.close()
