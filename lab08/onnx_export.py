import inspect
import os
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
import onnx
import onnxruntime as ort

warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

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

def get_test_loaders():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    testset = torchvision.datasets.FashionMNIST(
        root="../lab07/data", train=False, download=True, transform=transform
    )
    batch_loader = torch.utils.data.DataLoader(
        testset, batch_size=64, shuffle=False, num_workers=0
    )
    single_loader = torch.utils.data.DataLoader(
        testset, batch_size=1, shuffle=False, num_workers=0
    )
    return batch_loader, single_loader

def export_to_onnx(model, onnx_path):
    dummy_input = torch.randn(1, 1, 28, 28)
    export_kwargs = {
        "export_params": True,
        "opset_version": 17,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["output"],
        "dynamic_axes": {"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    torch.onnx.export(model, dummy_input, onnx_path, **export_kwargs)
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

def benchmark_pytorch(model, batch_loader, single_loader):
    model.eval()
    with torch.no_grad():
        for i, (inputs, _) in enumerate(batch_loader):
            model(inputs)
            if i >= 4:
                break

    correct = 0
    total = 0
    start = time.perf_counter()
    with torch.no_grad():
        for inputs, labels in batch_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    batch_ms = ((time.perf_counter() - start) / len(batch_loader)) * 1000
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

    return acc, batch_ms, single_ms

def benchmark_ort(session, input_name, batch_loader, single_loader):
    for i, (inputs, _) in enumerate(batch_loader):
        session.run(None, {input_name: inputs.numpy()})
        if i >= 4:
            break

    correct = 0
    total = 0
    start = time.perf_counter()
    for inputs, labels in batch_loader:
        outputs = session.run(None, {input_name: inputs.numpy()})[0]
        predicted = np.argmax(outputs, axis=1)
        total += labels.size(0)
        correct += int(np.sum(predicted == labels.numpy()))
    batch_ms = ((time.perf_counter() - start) / len(batch_loader)) * 1000
    acc = 100.0 * correct / total

    single_runs = 200
    for i, (inputs, _) in enumerate(single_loader):
        if i == 10:
            t0 = time.perf_counter()
        session.run(None, {input_name: inputs.numpy()})
        if i == 10 + single_runs - 1:
            single_ms = ((time.perf_counter() - t0) / single_runs) * 1000
            break

    return acc, batch_ms, single_ms

def main():
    os.makedirs("models", exist_ok=True)
    batch_loader, single_loader = get_test_loaders()

    model = OversizedCNN()
    model.load_state_dict(
        torch.load("../lab07/checkpoints/teacher_model.pth", map_location="cpu", weights_only=True)
    )
    model.eval()

    onnx_path = "models/baseline.onnx"
    export_to_onnx(model, onnx_path)
    print(f"Exported and verified ONNX graph: {onnx_path}")

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    sample_inputs, _ = next(iter(batch_loader))
    with torch.no_grad():
        pt_out = model(sample_inputs).numpy()
    ort_out = session.run(None, {input_name: sample_inputs.numpy()})[0]

    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    mean_abs_diff = float(np.mean(np.abs(pt_out - ort_out)))
    within_tol = max_abs_diff < 1e-4

    print(f"Max Abs Difference:  {max_abs_diff:.8e}")
    print(f"Mean Abs Difference: {mean_abs_diff:.8e}")
    print(f"Matches within 1e-4: {within_tol}\n")

    pt_size = os.path.getsize("../lab07/checkpoints/teacher_model.pth") / (1024 * 1024)
    onnx_size = os.path.getsize(onnx_path) / (1024 * 1024)

    pt_acc, pt_batch_ms, pt_single_ms = benchmark_pytorch(model, batch_loader, single_loader)
    ort_acc, ort_batch_ms, ort_single_ms = benchmark_ort(session, input_name, batch_loader, single_loader)

    df = pd.DataFrame([
        {
            "Runtime": "PyTorch (FP32)",
            "Accuracy_%": round(pt_acc, 2),
            "Size_MB": round(pt_size, 3),
            "Batch_Latency_ms": round(pt_batch_ms, 2),
            "Single_Latency_ms": round(pt_single_ms, 3),
        },
        {
            "Runtime": "ONNX Runtime (FP32)",
            "Accuracy_%": round(ort_acc, 2),
            "Size_MB": round(onnx_size, 3),
            "Batch_Latency_ms": round(ort_batch_ms, 2),
            "Single_Latency_ms": round(ort_single_ms, 3),
        },
    ])
    print(df.to_string(index=False))

if __name__ == "__main__":
    main()