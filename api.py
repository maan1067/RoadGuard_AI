from __future__ import annotations

from io import BytesIO

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError

from detector import predict

app = FastAPI(title="RoadGuard AI API", version="1.0.0",
              description="Road damage image detection for educational prototypes")
MAX_BYTES = 12 * 1024 * 1024


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict_image(file: UploadFile = File(...),
                        engine: str = Query("auto", pattern="^(auto|yolo|opencv)$"),
                        confidence: float = Query(0.10, ge=0.05, le=0.95)):
    content = await file.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "Image exceeds 12 MB limit")
    try:
        image = Image.open(BytesIO(content)).convert("RGB")
        if image.width * image.height > 25_000_000:
            raise HTTPException(413, "Image exceeds 25 megapixels")
    except UnidentifiedImageError:
        raise HTTPException(400, "Uploaded file is not a readable image")
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(400, "Could not read image") from exc
    try:
        return predict(image, engine=engine, confidence=confidence)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, f"Inference failed: {exc}") from exc
