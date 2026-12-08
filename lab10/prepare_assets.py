import os
import numpy as np
import torchvision
import torchvision.transforms as transforms


def main():
    os.makedirs("data", exist_ok=True)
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

    test_images = []
    test_labels = []
    for i in range(1000):
        img, label = testset[i]
        test_images.append(img.squeeze(0).numpy())
        test_labels.append(label)

    np.savez_compressed(
        "data/test_1000.npz",
        images=np.stack(test_images).astype(np.float32),
        labels=np.array(test_labels, dtype=np.int64)
    )

    train_ref = []
    for i in range(2000):
        img, _ = trainset[i]
        train_ref.append(img.squeeze(0).numpy())

    np.save("data/train_ref.npy", np.stack(train_ref).astype(np.float32))
    print("Saved 'data/test_1000.npz' (1000 images) and 'data/train_ref.npy' (2000 images)")


if __name__ == "__main__":
    main()
