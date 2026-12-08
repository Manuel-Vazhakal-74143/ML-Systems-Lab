# Lab 10: Deployment and MLOps

**Student:** Manuel Vazhakal (ID: 74143)  
**Model Artifact:** `lab10/models/model.onnx` (Fashion-MNIST `OversizedCNN` exported from Lab 8, 91.67% test accuracy)  
**Input Schema:** `28×28` grayscale `float32` array normalized to `[-1.0, 1.0]`  
**Output Schema:** 10 class probabilities (softmax), predicted class index (`0–9`), and confidence score  

---

## 1. Service Architecture & Testing (Tasks 1–3)
- **FastAPI Service (`app.py`):** Loads `models/model.onnx` once at startup via FastAPI `lifespan`, exposes `GET /health` and `POST /predict`, validates shape/range/finiteness (returning HTTP `400` on invalid input), and appends every prediction (`time`, `input_hash`, `prediction`, `confidence`, `latency_ms`) to `logs/requests.jsonl`.
- **Pytest Suite (`tests/test_app.py`):** 8/8 tests passing locally and in GitHub Actions CI (`test_preprocess_*`, `test_health_endpoint`, `test_predict_*`, and `test_regression_accuracy_1000` asserting accuracy $\ge 0.8967$, i.e., Lab 8 accuracy `0.9167 - 0.02`).

---

## 2. Online Load-Test Results vs. Lab 9 Offline Latency (Task 4)

| Concurrency (Users) | Total Requests | Failures | Throughput (req/s) | p50 (ms) | p95 (ms) | p99 (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | 421 | 0 | 28.64 | 3 | 6 | 13 |
| **10** | 3,862 | 0 | 261.56 | 7 | 14 | 18 |
| **50** | 6,142 | 0 | 413.66 | 86 | 120 | 140 |
| **100** | 6,378 | 0 | 427.85 | 200 | 250 | 290 |

**Comparison with Lab 9 Offline ONNX Runtime (`p50 = 0.1467 ms`, `p95 = 0.1674 ms`, `p99 = 0.1934 ms`):**
- Even at 1 concurrent user, online `p50` latency (**3 ms**) is **~20× higher** than offline inference (`0.1467 ms`) due to HTTP transport, JSON deserialization of 784 floats, Pydantic validation, and synchronous JSONL disk logging.
- Between 50 and 100 concurrent users, the single Uvicorn worker saturates around **~414–428 req/s**; additional concurrency queues requests, pushing `p50` from `86 ms` to `200 ms` and `p99` to `290 ms`.

---

## 3. Drift Detection & Alerting Demonstration (Task 6)

Comparison against the 2,000-image training reference (`data/train_ref.npy`) using `scipy.stats.ks_2samp` and Population Stability Index (PSI), logged to `logs/drift_alerts.jsonl`:

| Scenario | KS Statistic | p-value | PSI | Status |
| :--- | :---: | :---: | :---: | :---: |
| `normal_traffic` (500 test images) | 0.017053 | 0.0 | 0.002134 | `DRIFT_ALERT` (KS large-$N$ sensitivity) |
| `simulated_shift_+0.35` (shifted inputs) | 0.574682 | 0.0 | **9.003182** | **`DRIFT_ALERT`** |

**Observation:** On `simulated_shift_+0.35`, both KS (`0.5747`) and PSI (`9.0032 >> 0.2`) strongly confirm severe covariate shift. On `normal_traffic`, PSI (`0.0021 << 0.2`) confirms no practical drift, while the KS p-value dropped to `0.0` due to massive flattened pixel sample size ($N = 392{,}000$)—demonstrating why production monitoring pairs statistical tests with effect-size metrics like PSI.

**Sample Alert Log (`logs/drift_alerts.jsonl`):**
```json
{"time": "2026-12-08T17:13:55.848906+00:00", "scenario": "simulated_shift_+0.35", "ks_statistic": 0.574682, "p_value": 0.0, "psi": 9.003182, "alert_triggered": true, "status": "DRIFT_ALERT"}
