from fastapi import FastAPI, File, UploadFile, HTTPException
from app.schemas import PredictResponse
from app.inference import predict_image_bytes

app = FastAPI(title="MNIST Digit Classifier (Aravind)", version="2.0.0")

@app.get("/health")
def health():
    return {"status": "alles klar!"}

@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    if file.content_type not in {"image/png", "image/jpeg", "image/jpg", "image/bmp", "image/webp"}:
        raise HTTPException(status_code=415, detail=f"Unsupported content type: {file.content_type}")

    image_bytes = await file.read()
    pred, probs = predict_image_bytes(image_bytes)
    return PredictResponse(predicted_class=pred, probabilities=probs)

