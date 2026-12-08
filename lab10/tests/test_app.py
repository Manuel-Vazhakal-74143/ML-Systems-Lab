import os
import sys
import numpy as np
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import app as service

LAB8_ACCURACY = 0.9999
REGRESSION_THRESHOLD = LAB8_ACCURACY - 0.02


def test_preprocess_valid():
    img = np.zeros((28, 28), dtype=np.float32)
    tensor = service.preprocess_input(img.tolist())
    assert tensor.shape == (1, 1, 28, 28)
    assert tensor.dtype == np.float32


def test_preprocess_invalid_shape():
    img = np.zeros((14, 14), dtype=np.float32)
    with pytest.raises(ValueError, match="Expected shape"):
        service.preprocess_input(img.tolist())


def test_preprocess_out_of_range():
    img = np.full((28, 28), 2.5, dtype=np.float32)
    with pytest.raises(ValueError, match="normalized"):
        service.preprocess_input(img.tolist())


def test_preprocess_nan():
    img = np.zeros((28, 28), dtype=np.float32)
    img[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        service.preprocess_input(img.tolist())


def test_health_endpoint():
    with TestClient(service.app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True


def test_predict_valid():
    data = np.load(os.path.join(os.path.dirname(__file__), "..", "data", "test_1000.npz"))
    sample = data["images"][0].tolist()
    with TestClient(service.app) as client:
        res = client.post("/predict", json={"image": sample})
        assert res.status_code == 200
        body = res.json()
        assert len(body["probabilities"]) == 10
        assert abs(sum(body["probabilities"]) - 1.0) < 1e-4
        assert 0 <= body["prediction"] <= 9
        assert 0.0 <= body["confidence"] <= 1.0


def test_predict_bad_input_returns_400():
    bad_img = np.zeros((10, 10), dtype=np.float32).tolist()
    with TestClient(service.app) as client:
        res = client.post("/predict", json={"image": bad_img})
        assert res.status_code == 400
        assert "Expected shape" in res.json()["detail"]


def test_regression_accuracy_1000():
    data = np.load(os.path.join(os.path.dirname(__file__), "..", "data", "test_1000.npz"))
    images = data["images"]
    labels = data["labels"]

    correct = 0
    with TestClient(service.app) as client:
        for i in range(len(images)):
            res = client.post("/predict", json={"image": images[i].tolist()})
            assert res.status_code == 200
            if res.json()["prediction"] == int(labels[i]):
                correct += 1

    acc = correct / len(images)
    assert acc >= REGRESSION_THRESHOLD, f"Accuracy {acc:.4f} below threshold {REGRESSION_THRESHOLD:.4f}"
