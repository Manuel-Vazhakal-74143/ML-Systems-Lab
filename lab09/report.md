# Lab 9: Benchmarking and Acceleration Concepts

**Student:** Manuel Vazhakal (ID: 74143)  
**Hardware:** AMD Ryzen 5 PRO 5650U (Zen 3, 6 cores / 12 threads, 2.3 GHz base / 4.2 GHz boost, AVX2/FMA3, DDR4-3200)  
**Workload:** Fashion-MNIST `OversizedCNN` (~1.02M FP32 parameters, Labs 7–8)  

---

## 1. Benchmark Protocol
All measurements followed the pre-written protocol in [`protocol.md`](protocol.md): fixed seed `42`, `10` warm-up iterations, `100` timed steady-state repetitions (`time.perf_counter()`), laptop connected to AC power, background apps minimized, and in-memory tensors to isolate compute from disk I/O.

---

## 2. Single-Sample Latency & Cold-Start Effects (Task 2)
![Single-Sample Latency Histogram and Cold-Start](plots/latency_histogram.png)

| Metric | Value (ms) |
| :--- | :---: |
| First Cold-Start Iteration | 12.5709 |
| Warm-up Mean (10 runs) | 1.6439 |
| Steady-State Mean ± Std | 0.3867 ± 0.0238 |
| Steady-State p95 | 0.4390 |
| Steady-State p99 | 0.4750 |

**Analysis:** The first inference call took **12.5709 ms**—over **32× slower** than the steady-state mean (**0.3867 ms**)—due to one-time kernel initialization, memory allocation, and cold L1/L2/L3 caches. Reporting a single un-warmed run would severely misrepresent production latency. Once warmed up, latency remained tightly clustered (`std = 0.0238 ms`, `p99 = 0.4750 ms`).

---

## 3. Throughput Scaling vs. Batch Size (Task 3)
![Throughput vs. Batch Size](plots/throughput_scaling.png)

| Batch Size | p50 Latency (ms) | Throughput (samples/s) |
| :---: | :---: | :---: |
| 1 | 0.323 | 3,098.87 |
| 2 | 0.485 | 4,126.10 |
| 4 | 0.729 | 5,487.08 |
| 8 | 1.238 | 6,461.48 |
| **16** | **2.321** | **6,892.20 (Peak)** |
| 32 | 10.615 | 3,014.56 |
| 64 | 20.535 | 3,116.65 |
| 128 | 40.022 | 3,198.25 |

**Analysis:** Throughput scaled steadily from `3,098.87` samples/s at batch size 1 up to a peak of **6,892.20 samples/s at batch size 16** by amortizing Python/framework dispatch overhead and improving SIMD utilization. At **batch size 32**, throughput dropped sharply to `3,014.56` samples/s and plateaued through `128`. This cliff occurs when the working set of intermediate feature maps spills out of the CPU's fast L2/L3 cache into main DDR4 memory, shifting the workload toward memory-bandwidth saturation.

---

## 4. CPU Thread Scaling (Task 4)
![CPU Thread Scaling](plots/thread_scaling.png)

| Threads | p50 Latency (ms) | Measured Speedup | Ideal Linear Speedup |
| :---: | :---: | :---: | :---: |
| 1 | 39.475 | 1.000× | 1× |
| 2 | 23.467 | 1.682× | 2× |
| 4 | 15.559 | 2.537× | 4× |
| 8 | 15.089 | 2.616× | 8× |
| 12 | 13.060 | 3.023× | 12× |

**Analysis:** Scaling is sub-linear across all thread counts, reaching **2.537× at 4 threads** and topping out at **3.023× at 12 threads** (far below the ideal 12×). Beyond the 6 physical cores (8–12 logical SMT threads), threads compete for shared execution units, L3 cache capacity, and DDR4 memory bandwidth, while OpenMP synchronization overhead eats into parallel gains (Amdahl's Law).

---

## 5. Roofline-Style Analysis (Task 5)
![Roofline Model](plots/roofline.png)

**CPU Published Reference Peaks (AMD Ryzen 5 PRO 5650U):**
- **Theoretical FP32 Peak (Base 2.3 GHz):** `6 cores × 2.3 GHz × 32 FLOPs/cycle = 441.6 GFLOP/s` (up to `806.4 GFLOP/s` at 4.2 GHz boost).
- **Theoretical Memory Bandwidth (Dual-Channel DDR4-3200):** `51.2 GB/s`.
- **Ridge Point:** `441.6 / 51.2 = 8.63 FLOPs/Byte`.

| Workload | p50 (ms) | Arithmetic Intensity (FLOP/B) | Achieved Performance | % of Peak | Classification |
| :--- | :---: | :---: | :---: | :---: | :---: |
| MatMul `128×128` | 0.0250 | 21.33 | 167.59 GFLOP/s | 37.95% (Compute) | **Compute-Bound** |
| MatMul `256×256` | 0.0954 | 42.67 | 351.67 GFLOP/s | 79.64% (Compute) | **Compute-Bound** |
| MatMul `512×512` | 0.6769 | 85.33 | 396.55 GFLOP/s | 89.80% (Compute) | **Compute-Bound** |
| MatMul `1024×1024` | 5.2459 | 170.67 | **409.37 GFLOP/s** | **92.70% (Compute)** | **Compute-Bound** |
| MatMul `2048×2048` | 49.7814 | 341.33 | 345.11 GFLOP/s | 78.15% (Compute) | **Compute-Bound** |
| ElemWise Add (`N=20M`) | 28.2657 | 0.0833 | 0.708 GFLOP/s (8.49 GB/s) | 16.58% (BW) | **Memory-Bound** |

**Analysis:** All matrix multiplications sit well to the right of the `8.63 FLOP/Byte` ridge point and achieve up to **92.70%** of the base compute ceiling (`409.37 GFLOP/s` at `1024×1024`), confirming they are **compute-bound**. The slight dip at `2048×2048` (`345.11 GFLOP/s`) reflects L3 cache spilling. Conversely, element-wise addition performs only 1 FLOP per 12 bytes transferred (`0.0833 FLOP/Byte`), achieving just `0.708 GFLOP/s` (`8.49 GB/s` sustained single-stream bandwidth), proving it is strictly **memory-bound**.

---

## 6. Energy & Carbon Estimation (Task 6)

| Workload | Duration (s) | Total Energy (kWh) | CPU Energy (kWh) | RAM Energy (kWh) | Est. Emissions (g CO₂e) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1-Epoch Training (60k samples, BS=128) | 62.943 | 0.00022786 | 0.00005306 | 0.00017480 | 0.13413 |
| Single-Sample Inference (1,000 samples, BS=1) | 0.341 | 0.00000126 | 0.00000031 | 0.00000095 | 0.00074 |

**Why These Are Estimates (Limitations):**
1. **Hardware Power Modeling:** On Linux laptops without direct wall-plug metering, CodeCarbon estimates CPU/RAM power using RAPL counters or TDP-based heuristics (notice RAM energy is modeled using a fixed constant per GB of installed RAM, which overestimates RAM share relative to CPU).
2. **Grid Carbon Intensity:** Uses a static country-level average for Poland (`POL`) rather than real-time marginal grid intensity, which fluctuates by hour and season.
3. **Excluded System Overhead:** Excludes display, SSD, motherboard VRMs, AC adapter conversion losses, and embodied carbon from hardware manufacturing.
4. **Training vs. Inference Scale (Reddi §18.3.4):** While 1 epoch of training used ~181× more energy than 1,000 inferences, in production a single model may serve millions of inferences over its lifetime—making inference dominate total lifecycle carbon.

---

## 7. Fair Runtime Comparison: PyTorch vs. ONNX Runtime (Task 7)

| Runtime (FP32, Single-Sample) | p50 (ms) | p95 (ms) | p99 (ms) | Mean ± Std (ms) |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch CPU | 0.3582 | 0.9215 | 3.3382 | 0.5303 ± 0.7606 |
| ONNX Runtime CPU | 0.1467 | 0.1674 | 0.1934 | 0.1492 ± 0.0122 |

**Statistical Verdict:**
- **Median Speedup (`p50`):** ONNX Runtime is **2.442× faster** (`0.1467 ms` vs. `0.3582 ms`) and has **62× lower variance** (`std: 0.0122 ms` vs. `0.7606 ms`).
- **Run-to-Run Variation Check:** `|mean_diff| = 0.3811 ms` vs. `combined_std = 0.7607 ms` (`exceeds_run_to_run_variation: false`). Because PyTorch suffered occasional severe tail spikes (`p99 = 3.3382 ms`), its large standard deviation inflates the parametric combined standard deviation above the mean difference. Using robust non-parametric percentiles (`p50`, `p95`, `p99`), however, ONNX Runtime's entire distribution sits cleanly below PyTorch's median, demonstrating a genuine latency and tail-stability advantage.
