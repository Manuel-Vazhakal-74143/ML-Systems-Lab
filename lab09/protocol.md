# Lab 9: Controlled Benchmark Protocol

## 1. Benchmark Objective & Workload
- **Primary Workload:** Single-sample (`batch_size = 1`) and batched (`batch_size ∈ [1, 2, 4, 8, 16, 32, 64, 128]`) CPU inference on the Fashion-MNIST CNN (`OversizedCNN`, ~1.02M FP32 parameters) from Labs 7–8.
- **Secondary Workloads:**
  - Roofline microbenchmarks: FP32 matrix multiplication (`n ∈ [128, 256, 512, 1024, 2048]`) and FP32 element-wise vector addition.
  - Energy & carbon estimation: 1-epoch Fashion-MNIST training run vs. 1,000-sample inference run using CodeCarbon.
  - Runtime comparison: PyTorch (FP32) vs. ONNX Runtime (FP32) under identical inputs and repetition counts.

## 2. Metrics & Reporting
- **Latency:** Wall-clock time via `time.perf_counter()` reported as **p50 (median)**, **p95**, **p99**, mean, and standard deviation (ms), rather than a single run. Cold-start latency (first 10 iterations) is logged separately from steady-state measurements.
- **Throughput:** `samples / second` across batch sizes `[1, 2, 4, 8, 16, 32, 64, 128]`.
- **Thread Scaling:** Speedup relative to 1 thread across `[1, 2, 4, 8, 12]` CPU threads compared against ideal linear scaling.
- **Roofline Metrics:** Achieved compute (`2 * n^3 / time` in GFLOP/s) and achieved memory bandwidth (`3 * 4 * N / time` in GB/s).
- **Energy & Carbon:** Estimated kWh and kg CO₂e via CodeCarbon (with stated estimation limitations).

## 3. Experimental Controls (Reddi Ch. 12.4 Checklist)
- **Random Seed:** Fixed to `42` across Python, NumPy, and PyTorch (`torch.manual_seed(42)`).
- **Warm-up & Repetitions:** `10` warm-up iterations (recorded separately to inspect cold-start effects), followed by `100` timed steady-state repetitions.
- **Power State:** Laptop plugged into AC power adapter for the entire duration of all runs to prevent battery-mode CPU frequency throttling.
- **System Isolation:** Non-essential background applications closed; no concurrent heavy downloads, video playback, or compilation tasks during measurement.
- **DataLoader Overhead:** Pre-loaded in-memory tensors used for inference timing so disk/DataLoader I/O does not contaminate compute latency.

## 4. Hardware & Software Environment
- **CPU:** AMD Ryzen 5 PRO 5650U with Radeon Graphics (Zen 3, 6 physical cores / 12 logical threads, 2.3 GHz base / 4.2 GHz boost, 16 MB L3 cache, 15 W TDP, AVX2 + FMA3).
- **Theoretical CPU Peak (FP32):**
  - Zen 3 executes up to 2 × 256-bit FMA instructions per core per cycle (32 FP32 FLOPs/cycle/core).
  - At 2.3 GHz base: `6 × 2.3 × 32 = 441.6 GFLOP/s` (up to `806.4 GFLOP/s` at 4.2 GHz boost).
- **Memory Subsystem:** Dual-channel DDR4-3200 (~51.2 GB/s theoretical peak bandwidth).
- **OS & Runtime:** Arch Linux (x86_64), Python virtual environment (`../lab05/.venv`), PyTorch CPU, ONNX Runtime (`CPUExecutionProvider`), CodeCarbon.
