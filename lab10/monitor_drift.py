import json
import os
from datetime import datetime, timezone
import numpy as np
from scipy.stats import ks_2samp

REF_PATH = "data/train_ref.npy"
TEST_PATH = "data/test_1000.npz"
ALERT_LOG_PATH = "logs/drift_alerts.jsonl"
RESULT_PATH = "results/drift_results.json"


def compute_psi(expected, actual, bins=10):
    breakpoints = np.linspace(-1.0, 1.0, bins + 1)
    exp_counts, _ = np.histogram(expected, bins=breakpoints)
    act_counts, _ = np.histogram(actual, bins=breakpoints)

    exp_pct = np.clip(exp_counts / len(expected), 1e-6, None)
    act_pct = np.clip(act_counts / len(actual), 1e-6, None)

    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def evaluate_drift(ref_flat, recent_flat, label):
    ks_stat, p_value = ks_2samp(ref_flat, recent_flat)
    psi = compute_psi(ref_flat, recent_flat)
    alert = bool((p_value < 0.01) or (psi > 0.2))

    record = {
        "time": datetime.now(timezone.utc).isoformat(),
        "scenario": label,
        "ks_statistic": round(float(ks_stat), 6),
        "p_value": float(f"{p_value:.4e}"),
        "psi": round(psi, 6),
        "alert_triggered": alert,
        "status": "DRIFT_ALERT" if alert else "OK",
    }

    os.makedirs("logs", exist_ok=True)
    with open(ALERT_LOG_PATH, "a") as f:
        f.write(json.dumps(record) + "\n")

    return record


def main():
    os.makedirs("results", exist_ok=True)
    ref_images = np.load(REF_PATH)
    test_images = np.load(TEST_PATH)["images"]

    ref_flat = ref_images.flatten()
    normal_flat = test_images[:500].flatten()
    drifted_flat = np.clip(test_images[:500] + 0.35, -1.0, 1.0).flatten()

    normal_res = evaluate_drift(ref_flat, normal_flat, "normal_traffic")
    drifted_res = evaluate_drift(ref_flat, drifted_flat, "simulated_shift_+0.35")

    print("--- Drift Detection Results ---")
    print(json.dumps(normal_res, indent=2))
    print(json.dumps(drifted_res, indent=2))

    with open(RESULT_PATH, "w") as f:
        json.dump({"normal": normal_res, "drifted": drifted_res}, f, indent=2)
    print(f"\nLogged alerts to '{ALERT_LOG_PATH}' and saved '{RESULT_PATH}'")


if __name__ == "__main__":
    main()
