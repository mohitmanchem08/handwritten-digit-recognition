import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from digit_recognition.ocr import load_digit_model


def main():
    parser = argparse.ArgumentParser(description="Measure a saved CNN on the MNIST test split.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch size must be positive")

    test_set = datasets.MNIST(
        args.data_dir, train=False, download=True, transform=transforms.ToTensor()
    )
    loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
    model, device, _ = load_digit_model(args.checkpoint)
    correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(dim=1)
            correct += (predictions == labels.to(device)).sum().item()
            total += labels.numel()

    print(f"Correct: {correct}/{total}")
    print(f"Accuracy: {correct / total:.2%}")


if __name__ == "__main__":
    main()
