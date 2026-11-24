import os
import copy
import time
import warnings
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import pandas as pd
import matplotlib.pyplot as plt
from torch.ao.quantization import QuantStub, DeQuantStub

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

BACKEND = "fbgemm"
torch.backends.quantized.engine = BACKEND

class OversizedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant = QuantStub()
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
        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        x = self.dequant(x)
        return x

class StudentCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant = QuantStub()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )
        self.dequant = DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        x = self.dequant(x)
        return x

def load_clean_state_dict(path):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    clean = {}
    for k, v in raw.items():
        if k.endswith("_orig"):
            base = k[:-5]
            clean[base] = v * raw[base + "_mask"]
        elif k.endswith("_mask"):
            continue
        else:
            clean[k] = v
    return clean

def get_loaders():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    trainset = torchvision.datasets.FashionMNIST(
        root="../lab07/data", train=True, download=True, transform=transform
    )
    testset = torchvision.datasets.FashionMNIST(
        root="../lab07/data", train=False, download=True, transform=transform
    )
    g = torch.Generator().manual_seed(42)
    indices = torch.randperm(len(trainset), generator=g)[:500].tolist()
    calib_subset = torch.utils.data.Subset(trainset, indices)
    calib_loader = torch.utils.data.DataLoader(
        calib_subset, batch_size=64, shuffle=False, num_workers=0
    )
    test_loader = torch.utils.data.DataLoader(
        testset, batch_size=64, shuffle=False, num_workers=0
    )
    single_loader = torch.utils.data.DataLoader(
        testset, batch_size=1, shuffle=False, num_workers=0
    )
    return calib_loader, test_loader, single_loader

def apply_static_ptq(fp32_model, calib_loader):
    model = copy.deepcopy(fp32_model).eval()
    torch.ao.quantization.fuse_modules(model.features, [["0", "1"], ["3", "4"]], inplace=True)
    torch.ao.quantization.fuse_modules(model.classifier, [["0", "1"]], inplace=True)
    model.qconfig = torch.ao.quantization.get_default_qconfig(BACKEND)
    torch.ao.quantization.prepare(model, inplace=True)
    with torch.no_grad():
        for inputs, _ in calib_loader:
            model(inputs)
    torch.ao.quantization.convert(model, inplace=True)
    return model

def apply_dynamic_ptq(fp32_model):
    model = copy.deepcopy(fp32_model).eval()
    return torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)

def evaluate_model(model, test_loader, single_loader, save_path):
    model.eval()
    torch.save(model.state_dict(), save_path)
    size_mb = os.path.getsize(save_path) / (1024 * 1024)

    with torch.no_grad():
        for i, (inputs, _) in enumerate(test_loader):
            model(inputs)
            if i >= 4:
                break

    correct = 0
    total = 0
    start = time.perf_counter()
    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    batch_ms = ((time.perf_counter() - start) / len(test_loader)) * 1000
    acc = 100.0 * correct / total

    single_runs = 200
    with torch.no_grad():
        for i, (inputs, _) in enumerate(single_loader):
            if i == 10:
                t0 = time.perf_counter()
            model(inputs)
            if i == 10 + single_runs - 1:
                single_ms = ((time.perf_counter() - t0) / single_runs) * 1000
                break

    return acc, size_mb, batch_ms, single_ms

def plot_results(df):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].scatter(df["Batch_Latency_ms"], df["Accuracy_%"], s=80, color="tab:blue")
    for _, row in df.iterrows():
        axes[0].annotate(
            row["Variant"],
            (row["Batch_Latency_ms"], row["Accuracy_%"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8
        )
    axes[0].set_xlabel("Batch Latency (ms / 64 images)")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].set_title("Accuracy vs. Latency")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    axes[1].scatter(df["Size_MB"], df["Accuracy_%"], s=80, color="tab:orange")
    for _, row in df.iterrows():
        axes[1].annotate(
            row["Variant"],
            (row["Size_MB"], row["Accuracy_%"]),
            textcoords="offset points",
            xytext=(5, 5),
            fontsize=8
        )
    axes[1].set_xlabel("Model Size (MB)")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].set_title("Accuracy vs. Model Size")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig("plots/accuracy_vs_latency_size.png", dpi=150)

def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("plots", exist_ok=True)
    print(f"Quantization Backend: {torch.backends.quantized.engine}\n")

    calib_loader, test_loader, single_loader = get_loaders()

    baseline = OversizedCNN()
    baseline.load_state_dict(load_clean_state_dict("../lab07/checkpoints/teacher_model.pth"))

    pruned = OversizedCNN()
    pruned.load_state_dict(load_clean_state_dict("../lab07/checkpoints/pruned_dense.pth"))

    distilled = StudentCNN()
    distilled.load_state_dict(load_clean_state_dict("../lab07/checkpoints/student_model.pth"))

    variants = [
        ("Baseline (FP32)", baseline, "models/baseline.pth"),
        ("Pruned (95% FP32)", pruned, "models/pruned.pth"),
        ("Distilled (FP32)", distilled, "models/distilled.pth"),
        ("Dynamic Quant (INT8)", apply_dynamic_ptq(baseline), "models/dynamic_quant.pth"),
        ("Static Quant (INT8)", apply_static_ptq(baseline, calib_loader), "models/static_quant.pth"),
        ("Pruned + Static Quant", apply_static_ptq(pruned, calib_loader), "models/pruned_quant.pth"),
        ("Distilled + Static Quant", apply_static_ptq(distilled, calib_loader), "models/distilled_quant.pth"),
    ]

    results = []
    for name, model, path in variants:
        acc, size_mb, batch_ms, single_ms = evaluate_model(model, test_loader, single_loader, path)
        results.append({
            "Variant": name,
            "Accuracy_%": round(acc, 2),
            "Size_MB": round(size_mb, 3),
            "Batch_Latency_ms": round(batch_ms, 2),
            "Single_Latency_ms": round(single_ms, 3)
        })

    df = pd.DataFrame(results)
    print(df.to_string(index=False))
    df.to_csv("models/variant_comparison.csv", index=False)
    plot_results(df)
    print("\nSaved comparison plot to 'plots/accuracy_vs_latency_size.png'")

if __name__ == "__main__":
    main()