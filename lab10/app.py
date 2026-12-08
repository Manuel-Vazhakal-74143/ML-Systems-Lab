import hashlib
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any, List

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "model.onnx")
LOG_PATH = os.path.join(os.path.dirname(__file__), "logs", "requests.jsonl")

state = {"session": None, "input_name": None}


def preprocess_input(raw_image: Any) -> np.ndarray:
    try:
        arr = np.asarray(raw_image, dtype=np.float32)
    except (ValueError, TypeError):
        raise ValueError("Input must be a 28x28 numeric array.")

    if arr.shape != (28, 28):
        raise ValueError(f"Expected shape (28, 28), got {arr.shape}.")

    if not np.all(np.isfinite(arr)):
        raise ValueError("Input contains NaN or infinite values.")

    if float(arr.min()) < -1.0 or float(arr.max()) > 1.0:
        raise ValueError(
            f"Input values must be normalized in [-1.0, 1.0], got [{float(arr.min()):.4f}, {float(arr.max()):.4f}]."
        )

    return arr.reshape(1, 1, 28, 28)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def log_request(input_tensor: np.ndarray, prediction: int, confidence: float, latency_ms: float):
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    input_hash = hashlib.sha256(input_tensor.tobytes()).hexdigest()[:16]
    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "input_hash": input_hash,
        "prediction": prediction,
        "confidence": round(confidence, 6),
        "latency_ms": round(latency_ms, 4),
    }
    with open(LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")


@asynccontextmanager
async def lifespan(app: FastAPI):
    session = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
    state["session"] = session
    state["input_name"] = session.get_inputs()[0].name
    yield
    state["session"] = None


app = FastAPI(title="Fashion-MNIST Inference Service", lifespan=lifespan)


class PredictRequest(BaseModel):
    image: Any


class PredictResponse(BaseModel):
    probabilities: List[float]
    prediction: int
    confidence: float


@app.get("/health")
def health():
    loaded = state["session"] is not None
    return {"status": "ok" if loaded else "uninitialized", "model_loaded": loaded}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    if state["session"] is None:
        raise HTTPException(status_code=503, detail="Model not loaded.")

    try:
        tensor = preprocess_input(req.image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    t0 = time.perf_counter()
    logits = state["session"].run(None, {state["input_name"]: tensor})[0][0]
    latency_ms = (time.perf_counter() - t0) * 1000.0

    probs = softmax(logits)
    pred_class = int(np.argmax(probs))
    confidence = float(probs[pred_class])

    log_request(tensor, pred_class, confidence, latency_ms)

    return PredictResponse(
        probabilities=[round(float(p), 6) for p in probs],
        prediction=pred_class,
        confidence=round(confidence, 6),
    )
