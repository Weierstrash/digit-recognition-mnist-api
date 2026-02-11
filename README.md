# Digit MNIST Classifier API

A Machine Learning project that trains a Convolutional Neural Network (CNN) on the **MNIST handwritten digits dataset** and exposes a **FastAPI** endpoint to predict digit probabilities from an uploaded image. The project is containerized with **Docker** for easy deployment and reproducibility.

---

## Features

- Train a CNN on MNIST digits (0–9)
- REST API for predictions (`/predict`)
- Returns class probabilities
- Automatic image preprocessing
- Swagger UI for interactive testing
- Docker support for deployment
- Clean project structure

---

## Project Structure

```
digit-mnist-api/
├─ app/
│  ├─ __init__.py
│  ├─ main.py          # FastAPI entrypoint
│  ├─ inference.py     # Model loading + prediction logic
│  └─ schemas.py       # Pydantic response models
├─ ml/
│  ├─ __init__.py
│  ├─ model.py         # CNN architecture
│  └─ train.py         # Training script
├─ saved_models/
│  └─ model.keras      # Saved model (generated after training)
├─ tests/
├─ Dockerfile
├─ requirements.txt
├─ .dockerignore
└─ README.md
```

---

## Requirements

- Python **3.10 – 3.12**
- pip
- Docker (optional)

---

## Installation (Local Development)

### 1. Create Virtual Environment

```bash
python -m venv .venv
source .venv/bin/activate   # macOS/Linux
.venv\Scripts\activate      # Windows
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Train the Model

This downloads MNIST automatically and saves the trained model to the `saved_models/` folder.

```bash
python -m ml.train
```

Verify:

```bash
ls saved_models
```

---

## Run the API Locally

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open in browser:

```
http://localhost:8000/docs
```

---

## API Endpoints

### Health Check

```
GET /health
```

Response:

```json
{"status": "ok"}
```

---

### Predict Digit

```
POST /predict
```

Form-data:
- `file`: image file (PNG, JPG, BMP, WEBP)

Response example:

```json
{
  "predicted_class": 3,
  "probabilities": [0.01, 0.02, 0.05, 0.80, 0.03, 0.02, 0.01, 0.03, 0.02, 0.01]
}
```

---

## Image Guidelines

- Color or grayscale images both work
- Digit should be centered
- High contrast improves accuracy
- Avoid multiple digits in one image

---

## Docker Usage

### Build Docker Image

```bash
docker build -t digit-mnist-api .
```

### Run Container

```bash
docker run -p 8000:8000 digit-mnist-api
```

Open:

```
http://localhost:8000/docs
```

---

## Stopping the Server

Local:

```
Ctrl + C
```

Docker:

```bash
docker ps
docker stop <container_id>
```

---

## Testing with curl

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@digit.png"
```

---

## Technologies Used

- TensorFlow / Keras
- FastAPI
- Pydantic
- Uvicorn
- Docker
- Python

---

## Notes

- Model size: ~1–5 MB
- Docker image size: ~700 MB – 1 GB
- Port `8000` is a common development default
- Any image format is automatically converted to grayscale

---

## Possible Improvements

- Batch prediction endpoint
- GPU acceleration
- Model versioning
- Authentication
- Web frontend UI

---

## License

MIT License 

---

**Workflow Summary:**  
Train model → Run API → Upload image → Receive digit probabilities.
