import json
import os
import random
import time
import warnings
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

warnings.filterwarnings("ignore")

SEED = 42
WARMUP = 10
REPS = 100


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class OversizedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(128 * 7 * 7, 150),
            nn.ReLU(),
            nn.Linear(150, 10)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


def load_sample_batch(size=128):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    testset = torchvision.datasets.FashionMNIST(
        root="../lab07/data", train=False, download=True, transform=transform
    )
    loader = torch.utils.data.DataLoader(testset, batch_size=size, shuffle=False, num_workers=0)
    inputs, _ = next(iter(loader))
    return inputs


def summarize_ms(times_ms):
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_ms": round(float(np.mean(arr)), 4),
        "std_ms": round(float(np.std(arr, ddof=1)), 4),
    }


def task2_single_sample_latency(model, x_single):
    cold_ms = []
    steady_ms = []
    with torch.no_grad():
        for _ in range(WARMUP):
            t0 = time.perf_counter()
            model(x_single)
            cold_ms.append((time.perf_counter() - t0) * 1000.0)
        for _ in range(REPS):
            t0 = time.perf_counter()
            model(x_single)
            steady_ms.append((time.perf_counter() - t0) * 1000.0)

    stats = summarize_ms(steady_ms)
    stats["first_cold_ms"] = round(cold_ms[0], 4)
    stats["warmup_mean_ms"] = round(float(np.mean(cold_ms)), 4)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].hist(steady_ms, bins=25, color="steelblue", edgecolor="black", alpha=0.8)
    axes[0].axvline(stats["p50_ms"], color="green", linestyle="--", label=f"p50: {stats['p50_ms']:.3f} ms")
    axes[0].axvline(stats["p95_ms"], color="orange", linestyle="--", label=f"p95: {stats['p95_ms']:.3f} ms")
    axes[0].axvline(stats["p99_ms"], color="red", linestyle="--", label=f"p99: {stats['p99_ms']:.3f} ms")
    axes[0].set_title("Single-Sample Steady-State Latency Distribution")
    axes[0].set_xlabel("Latency (ms)")
    axes[0].set_ylabel("Count")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    all_runs = cold_ms + steady_ms
    axes[1].plot(range(1, WARMUP + 1), cold_ms, marker="o", color="crimson", label="Warm-up (Cold Start)")
    axes[1].plot(range(WARMUP + 1, WARMUP + REPS + 1), steady_ms, color="steelblue", label="Steady State")
    axes[1].axvline(WARMUP + 0.5, color="black", linestyle=":", alpha=0.7)
    axes[1].set_title("Cold-Start vs. Steady-State Latency")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Latency (ms)")
    axes[1].legend()
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("plots/latency_histogram.png", dpi=150)
    plt.close()
    return stats, steady_ms


def task3_throughput_scaling(model, x_full):
    batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
    rows = []
    with torch.no_grad():
        for bs in batch_sizes:
            xb = x_full[:bs]
            for _ in range(WARMUP):
                model(xb)
            times = []
            for _ in range(REPS):
                t0 = time.perf_counter()
                model(xb)
                times.append(time.perf_counter() - t0)
            med_s = float(np.median(times))
            throughput = bs / med_s
            rows.append({
                "batch_size": bs,
                "p50_ms": round(med_s * 1000.0, 3),
                "throughput_samples_s": round(throughput, 2),
            })

    df = pd.DataFrame(rows)
    plt.figure(figsize=(7.5, 4.8))
    plt.plot(df["batch_size"], df["throughput_samples_s"], marker="o", linewidth=2, color="darkorange")
    plt.xscale("log", base=2)
    plt.xticks(batch_sizes, [str(b) for b in batch_sizes])
    plt.xlabel("Batch Size")
    plt.ylabel("Throughput (samples / sec)")
    plt.title("Inference Throughput vs. Batch Size")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("plots/throughput_scaling.png", dpi=150)
    plt.close()
    return df


def task4_thread_scaling(model, x_batch):
    max_threads = os.cpu_count() or 1
    thread_counts = sorted(list({t for t in [1, 2, 4, 8, max_threads] if t <= max_threads}))
    rows = []
    base_ms = None

    with torch.no_grad():
        for t in thread_counts:
            torch.set_num_threads(t)
            for _ in range(WARMUP):
                model(x_batch)
            times_ms = []
            for _ in range(REPS):
                t0 = time.perf_counter()
                model(x_batch)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
            med_ms = float(np.median(times_ms))
            if base_ms is None:
                base_ms = med_ms
            speedup = base_ms / med_ms
            rows.append({
                "threads": t,
                "p50_ms": round(med_ms, 3),
                "speedup": round(speedup, 3),
                "ideal_speedup": t,
            })

    torch.set_num_threads(max_threads)
    df = pd.DataFrame(rows)

    plt.figure(figsize=(7.5, 4.8))
    plt.plot(df["threads"], df["speedup"], marker="o", linewidth=2, label="Measured Speedup")
    plt.plot(df["threads"], df["ideal_speedup"], linestyle="--", color="gray", label="Ideal Linear Speedup")
    plt.xticks(thread_counts)
    plt.xlabel("CPU Threads")
    plt.ylabel("Speedup (vs. 1 Thread)")
    plt.title("CPU Thread Scaling (Batch Size = 64)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("plots/thread_scaling.png", dpi=150)
    plt.close()
    return df


def task7_runtime_comparison(model, x_single):
    max_threads = os.cpu_count() or 1
    torch.set_num_threads(max_threads)

    pt_ms = []
    with torch.no_grad():
        for _ in range(WARMUP):
            model(x_single)
        for _ in range(REPS):
            t0 = time.perf_counter()
            model(x_single)
            pt_ms.append((time.perf_counter() - t0) * 1000.0)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = max_threads
    session = ort.InferenceSession(
        "../lab08/models/baseline.onnx",
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    x_np = x_single.numpy()

    ort_ms = []
    for _ in range(WARMUP):
        session.run(None, {input_name: x_np})
    for _ in range(REPS):
        t0 = time.perf_counter()
        session.run(None, {input_name: x_np})
        ort_ms.append((time.perf_counter() - t0) * 1000.0)

    pt_stats = summarize_ms(pt_ms)
    ort_stats = summarize_ms(ort_ms)

    diff_mean = abs(pt_stats["mean_ms"] - ort_stats["mean_ms"])
    combined_std = float(np.sqrt(pt_stats["std_ms"] ** 2 + ort_stats["std_ms"] ** 2))
    exceeds_variation = bool(diff_mean > combined_std)

    comparison = {
        "pytorch_fp32": pt_stats,
        "onnx_runtime_fp32": ort_stats,
        "mean_diff_ms": round(diff_mean, 4),
        "combined_std_ms": round(combined_std, 4),
        "speedup_p50": round(pt_stats["p50_ms"] / ort_stats["p50_ms"], 3),
        "exceeds_run_to_run_variation": exceeds_variation,
    }
    return comparison


def main():
    set_seed()
    os.makedirs("plots", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    model = OversizedCNN()
    model.load_state_dict(
        torch.load("../lab07/checkpoints/teacher_model.pth", map_location="cpu", weights_only=True)
    )
    model.eval()

    x_full = load_sample_batch(128)
    x_single = x_full[:1]
    x_batch64 = x_full[:64]

    print("--- Task 2: Single-Sample Latency & Cold Start ---")
    t2_stats, _ = task2_single_sample_latency(model, x_single)
    print(json.dumps(t2_stats, indent=2))

    print("\n--- Task 3: Throughput vs. Batch Size ---")
    t3_df = task3_throughput_scaling(model, x_full)
    print(t3_df.to_string(index=False))

    print("\n--- Task 4: CPU Thread Scaling (Batch Size = 64) ---")
    t4_df = task4_thread_scaling(model, x_batch64)
    print(t4_df.to_string(index=False))

    print("\n--- Task 7: PyTorch vs. ONNX Runtime (Single-Sample) ---")
    t7_comp = task7_runtime_comparison(model, x_single)
    print(json.dumps(t7_comp, indent=2))

    summary = {
        "task2_single_sample": t2_stats,
        "task3_throughput": t3_df.to_dict(orient="records"),
        "task4_thread_scaling": t4_df.to_dict(orient="records"),
        "task7_runtime_comparison": t7_comp,
    }
    with open("results/bench_inference.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved results to 'results/bench_inference.json' and plots to 'plots/'")


if __name__ == "__main__":
    main()
