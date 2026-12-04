import json
import os
import random
import time
import warnings
import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from codecarbon import OfflineEmissionsTracker

warnings.filterwarnings("ignore")

SEED = 42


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


def run_training_benchmark(train_loader):
    model = OversizedCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    tracker = OfflineEmissionsTracker(
        project_name="lab09_training",
        country_iso_code="POL",
        output_dir="results",
        output_file="emissions_train.csv",
        log_level="error",
    )

    tracker.start()
    t0 = time.perf_counter()
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
    duration_s = time.perf_counter() - t0
    emissions_kg = tracker.stop()
    data = tracker.final_emissions_data

    return {
        "workload": "1-Epoch Training (60,000 samples, batch_size=128)",
        "duration_s": round(duration_s, 3),
        "energy_kwh": round(float(data.energy_consumed), 8),
        "cpu_energy_kwh": round(float(data.cpu_energy), 8),
        "ram_energy_kwh": round(float(data.ram_energy), 8),
        "emissions_kg_co2e": round(float(emissions_kg), 8),
        "emissions_g_co2e": round(float(emissions_kg) * 1000.0, 5),
    }


def run_inference_benchmark(x_test):
    model = OversizedCNN()
    model.load_state_dict(
        torch.load("../lab07/checkpoints/teacher_model.pth", map_location="cpu", weights_only=True)
    )
    model.eval()

    tracker = OfflineEmissionsTracker(
        project_name="lab09_inference",
        country_iso_code="POL",
        output_dir="results",
        output_file="emissions_infer.csv",
        log_level="error",
    )

    tracker.start()
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(len(x_test)):
            _ = model(x_test[i:i + 1])
    duration_s = time.perf_counter() - t0
    emissions_kg = tracker.stop()
    data = tracker.final_emissions_data

    return {
        "workload": f"Single-Sample Inference ({len(x_test)} samples, batch_size=1)",
        "duration_s": round(duration_s, 3),
        "energy_kwh": round(float(data.energy_consumed), 8),
        "cpu_energy_kwh": round(float(data.cpu_energy), 8),
        "ram_energy_kwh": round(float(data.ram_energy), 8),
        "emissions_kg_co2e": round(float(emissions_kg), 8),
        "emissions_g_co2e": round(float(emissions_kg) * 1000.0, 5),
    }


def main():
    set_seed()
    os.makedirs("results", exist_ok=True)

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

    train_loader = torch.utils.data.DataLoader(
        trainset, batch_size=128, shuffle=True, num_workers=0
    )
    test_loader = torch.utils.data.DataLoader(
        testset, batch_size=1000, shuffle=False, num_workers=0
    )
    x_test, _ = next(iter(test_loader))

    print("--- Task 6a: Training Energy & Carbon (1 Epoch) ---")
    train_res = run_training_benchmark(train_loader)
    print(json.dumps(train_res, indent=2))

    print("\n--- Task 6b: Inference Energy & Carbon (1,000 Samples) ---")
    infer_res = run_inference_benchmark(x_test)
    print(json.dumps(infer_res, indent=2))

    summary = {
        "country_grid": "POL (Poland)",
        "training": train_res,
        "inference": infer_res,
    }
    with open("results/energy_carbon.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved 'results/energy_carbon.json'")


if __name__ == "__main__":
    main()
