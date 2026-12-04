import json
import os
import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

SEED = 42
WARMUP = 5
REPS = 30

PEAK_GFLOPS_BASE = 441.6
PEAK_GFLOPS_BOOST = 806.4
PEAK_BW_GBS = 51.2


def benchmark_matmul():
    sizes = [128, 256, 512, 1024, 2048]
    rows = []
    ridge_point = PEAK_GFLOPS_BASE / PEAK_BW_GBS

    for n in sizes:
        a = torch.randn((n, n), dtype=torch.float32)
        b = torch.randn((n, n), dtype=torch.float32)

        for _ in range(WARMUP):
            _ = torch.matmul(a, b)

        times = []
        for _ in range(REPS):
            t0 = time.perf_counter()
            _ = torch.matmul(a, b)
            times.append(time.perf_counter() - t0)

        med_s = float(np.median(times))
        flops = 2.0 * (n ** 3)
        bytes_moved = 3.0 * 4.0 * (n ** 2)
        ai = flops / bytes_moved
        achieved_gflops = (flops / med_s) / 1e9
        pct_peak_base = (achieved_gflops / PEAK_GFLOPS_BASE) * 100.0
        bound = "Compute-Bound" if ai >= ridge_point else "Memory-Bound"

        rows.append({
            "workload": f"MatMul {n}x{n}",
            "n": n,
            "p50_ms": round(med_s * 1000.0, 4),
            "arithmetic_intensity": round(ai, 2),
            "achieved_gflops": round(achieved_gflops, 2),
            "pct_peak_base": round(pct_peak_base, 2),
            "classification": bound,
        })

    return pd.DataFrame(rows)


def benchmark_elementwise_add(n_elements=20_000_000):
    a = torch.randn(n_elements, dtype=torch.float32)
    b = torch.randn(n_elements, dtype=torch.float32)

    for _ in range(WARMUP):
        _ = a + b

    times = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        _ = a + b
        times.append(time.perf_counter() - t0)

    med_s = float(np.median(times))
    bytes_moved = 3.0 * 4.0 * n_elements
    flops = float(n_elements)
    ai = flops / bytes_moved
    achieved_bw_gbs = (bytes_moved / med_s) / 1e9
    achieved_gflops = (flops / med_s) / 1e9
    pct_peak_bw = (achieved_bw_gbs / PEAK_BW_GBS) * 100.0

    return {
        "workload": f"ElemWise Add (N={n_elements:,})",
        "n_elements": n_elements,
        "p50_ms": round(med_s * 1000.0, 4),
        "arithmetic_intensity": round(ai, 4),
        "achieved_bw_gbs": round(achieved_bw_gbs, 2),
        "achieved_gflops": round(achieved_gflops, 3),
        "pct_peak_bw": round(pct_peak_bw, 2),
        "classification": "Memory-Bound",
    }


def plot_roofline(mm_df, add_res):
    ai_vals = np.logspace(-2, 3, 500)
    roof_base = np.minimum(PEAK_GFLOPS_BASE, ai_vals * PEAK_BW_GBS)
    roof_boost = np.minimum(PEAK_GFLOPS_BOOST, ai_vals * PEAK_BW_GBS)

    plt.figure(figsize=(8.5, 5.5))
    plt.loglog(ai_vals, roof_boost, linestyle="--", color="gray", label=f"Boost Ceiling ({PEAK_GFLOPS_BOOST} GFLOP/s)")
    plt.loglog(ai_vals, roof_base, linewidth=2.2, color="black", label=f"Base Ceiling ({PEAK_GFLOPS_BASE} GFLOP/s, {PEAK_BW_GBS} GB/s)")

    plt.scatter(mm_df["arithmetic_intensity"], mm_df["achieved_gflops"], s=75, color="tab:blue", zorder=5, label="MatMul (FP32)")
    for _, row in mm_df.iterrows():
        plt.annotate(
            f"{row['n']}",
            (row["arithmetic_intensity"], row["achieved_gflops"]),
            textcoords="offset points",
            xytext=(6, -4),
            fontsize=8,
        )

    plt.scatter([add_res["arithmetic_intensity"]], [add_res["achieved_gflops"]], s=90, color="crimson", marker="D", zorder=5, label="Element-Wise Add")
    plt.annotate(
        "ElemAdd",
        (add_res["arithmetic_intensity"], add_res["achieved_gflops"]),
        textcoords="offset points",
        xytext=(6, 6),
        fontsize=8,
    )

    ridge_ai = PEAK_GFLOPS_BASE / PEAK_BW_GBS
    plt.axvline(ridge_ai, color="green", linestyle=":", alpha=0.7, label=f"Ridge Point ({ridge_ai:.2f} FLOP/Byte)")

    plt.xlabel("Arithmetic Intensity (FLOPs / Byte)")
    plt.ylabel("Performance (GFLOP/s)")
    plt.title("Roofline Model — AMD Ryzen 5 PRO 5650U")
    plt.legend(loc="lower right", fontsize=8.5)
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig("plots/roofline.png", dpi=150)
    plt.close()


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    os.makedirs("plots", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    print("--- Task 5a: Matrix Multiplication (Compute) ---")
    mm_df = benchmark_matmul()
    print(mm_df.to_string(index=False))

    print("\n--- Task 5b: Element-Wise Addition (Memory Bandwidth) ---")
    add_res = benchmark_elementwise_add()
    print(json.dumps(add_res, indent=2))

    plot_roofline(mm_df, add_res)

    summary = {
        "cpu_model": "AMD Ryzen 5 PRO 5650U",
        "peak_gflops_base": PEAK_GFLOPS_BASE,
        "peak_gflops_boost": PEAK_GFLOPS_BOOST,
        "peak_bw_gbs": PEAK_BW_GBS,
        "ridge_point_flops_per_byte": round(PEAK_GFLOPS_BASE / PEAK_BW_GBS, 2),
        "matmul": mm_df.to_dict(orient="records"),
        "elementwise_add": add_res,
    }
    with open("results/roofline.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved 'results/roofline.json' and 'plots/roofline.png'")


if __name__ == "__main__":
    main()
