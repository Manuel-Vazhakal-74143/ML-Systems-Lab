# Lab 8: Quantization and Export

## 1. Manual Tensor Quantization Analysis (Task 1)
Symmetric quantization ($\text{zero-point} = 0$, $\text{scale} = \frac{\max(|w|)}{2^{b-1}-1}$) was applied to `features.3.weight` from the Lab 7 baseline CNN (shape `(128, 64, 3, 3)`, 73,728 elements, range `[-0.391587, 0.335861]`).

| Bits | Scheme | Scale Count | MSE | Max Abs Error | MSE Reduction |
| :--- | :--- | :---: | :---: | :---: | :---: |
| 8 | Per-Tensor | 1 | `7.95317703e-07` | `0.001542` | - |
| 8 | Per-Channel | 128 | `2.73853345e-07` | `0.001539` | `65.57%` |
| 4 | Per-Tensor | 1 | `2.61886977e-04` | `0.027970` | - |
| 4 | Per-Channel | 128 | `9.07729191e-05` | `0.027951` | `65.34%` |
| 2 | Per-Tensor | 1 | `3.74877779e-03` | `0.195745` | - |
| 2 | Per-Channel | 128 | `2.90269870e-03` | `0.195663` | `22.57%` |

**Takeaway:**
- **Bit-width degradation:** Dropping from 8-bit to 4-bit increases MSE by over 300x, and dropping to 2-bit pushes MSE into the $10^{-3}$ range (only 3 discrete levels: $\{-1, 0, 1\}$), causing severe weight distortion.
- **Per-tensor vs. per-channel:** Per-channel scaling cuts MSE by ~65% at both 8-bit and 4-bit by assigning an independent scale to each of the 128 output filters. A single outlier weight in one channel no longer stretches the quantization grid for all other channels.

---

## 2. Dynamic & Static Post-Training Quantization (Tasks 2 & 3)
- **Quantization Backend:** `fbgemm` (x86/AMD CPU)
- **Dynamic PTQ:** Quantizes `nn.Linear` weights to INT8 offline and computes activation scales on the fly. Size dropped from `3.883 MB` to `1.188 MB`, while batch latency barely changed (`29.60 ms` to `28.75 ms`) because `Conv2d` layers remain in FP32.
- **Static PTQ (500-image calibration):** Fuses `Conv+ReLU` and `Linear+ReLU` layers and quantizes both weights and activations to INT8. Size dropped ~4x (`0.985 MB`) and batch latency dropped ~2.5x (`11.62 ms`) with zero accuracy loss (`91.78%`).

### Why the Calibration Subset Must Represent Real Data
Static quantization locks in fixed activation scales and zero-points during the calibration pass. If the 500-image subset is biased or does not reflect real production traffic:
1. **Clipping distortion:** Real inputs with larger activation magnitudes get clipped at the calibrated bounds, discarding useful signal.
2. **Wasted resolution:** If the calibration set contains unnatural outliers, the integer range stretches too wide, causing normal activations to collapse into only a few discrete INT8 bins.

---

## 3. ONNX Export & Runtime Validation (Task 4)
The FP32 baseline CNN was exported to `models/baseline.onnx` (opset 17) and verified with `onnx.checker.check_model`.

- **Max Absolute Difference:** `3.81469727e-06`
- **Mean Absolute Difference:** `5.91095898e-07`
- **Matches within `1e-4`:** `True`

| Runtime | Accuracy (%) | Size (MB) | Batch Latency (ms / 64) | Single Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| PyTorch (FP32) | 91.67 | 3.883 | 29.87 | 0.503 |
| ONNX Runtime (FP32) | 91.67 | 3.881 | 20.44 | 0.404 |

ONNX Runtime delivered a **31.6% batch speedup** and **19.7% single-sample speedup** with identical accuracy due to static graph optimization and lower Python dispatch overhead.

---

## 4. Model Variant Comparison & Deployment Decisions (Task 5)

| Variant | Accuracy (%) | Size (MB) | Batch Latency (ms / 64) | Single Latency (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (FP32) | 91.67 | 3.883 | 29.60 | 0.514 |
| Pruned (95% FP32) | 91.83 | 3.883 | 29.23 | 0.535 |
| Distilled (FP32) | 89.46 | 0.408 | 9.38 | 0.334 |
| Dynamic Quant (INT8) | 91.72 | 1.188 | 28.75 | 0.558 |
| Static Quant (INT8) | 91.78 | 0.985 | 11.62 | 0.453 |
| Pruned + Static Quant | 91.93 | 0.985 | 11.00 | 0.453 |
| Distilled + Static Quant | 89.37 | 0.112 | 8.74 | 0.412 |

![Accuracy vs Latency and Size](plots/accuracy_vs_latency_size.png)

### Deployment Recommendations by Target Platform
- **Cloud:** **Pruned + Static Quant (INT8)** (or **Baseline FP32 via ONNX Runtime** if strict FP32 fidelity is required). `Pruned + Static Quant` achieves the highest accuracy (`91.93%`) while running 2.7x faster per batch (`11.00 ms`) than FP32 PyTorch, maximizing server throughput per core.
- **Edge (e.g., Raspberry Pi / Industrial Gateway):** **Pruned + Static Quant (INT8)**. At `0.985 MB` and `11.00 ms/batch` (`0.453 ms/image`), it fits easily in edge memory and preserves full teacher-level accuracy (`91.93%`) while leveraging INT8 CPU vector instructions.
- **Mobile (Smartphone):** **Distilled (FP32)** for ultra-low single-request latency (`0.334 ms`, `0.408 MB`), or **Distilled + Static Quant (INT8)** (`0.112 MB`, `8.74 ms/batch`) when minimizing app bundle size and battery draw on mobile NPUs/DSPs takes priority over ~2.3% accuracy.
- **TinyML (Microcontroller / MCU):** **Distilled + Static Quant (INT8)**. At just `0.112 MB` (~115 KB) with pure INT8 weights and activations, it is the only variant small enough to fit inside strict microcontroller Flash/SRAM budgets (typically 256 KB–1 MB) and run without a hardware floating-point unit (FPU).