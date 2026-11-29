import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

from digit_recognition.models.torch_models import CNN


def choose_smallest_near_best(trials, tolerance):
    top_accuracy = max(trial["validation_accuracy"] for trial in trials)
    eligible = [
        trial for trial in trials
        if top_accuracy - trial["validation_accuracy"] <= tolerance
    ]
    return min(eligible, key=lambda trial: trial["parameters"])


def evaluate(model, loader, device):
    model.eval()
    loss_sum = correct = total = 0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss_sum += criterion(logits, labels).item()
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += labels.numel()
    return loss_sum / total, correct / total


def fit_width(width, train_loader, validation_loader, epochs, patience, learning_rate, device, seed):
    torch.manual_seed(seed)
    model = CNN(width=width).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    best_accuracy = 0.0
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()

        _, accuracy = evaluate(model, validation_loader, device)
        print(f"width={width:2d} epoch={epoch:2d} validation_accuracy={accuracy:.4%}", flush=True)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    if device.type == "mps":
        torch.mps.synchronize()
    duration = time.perf_counter() - start
    parameters = sum(parameter.numel() for parameter in model.parameters())
    return model, {
        "width": width,
        "parameters": parameters,
        "best_epoch": best_epoch,
        "validation_accuracy": best_accuracy,
        "search_seconds": duration,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Tune CNN width using validation data, then evaluate the selected model once on MNIST test data."
    )
    parser.add_argument("--target-accuracy", type=float, default=0.995)
    parser.add_argument("--accuracy-tolerance", type=float, default=0.005,
                        help="if target is missed, allow this validation-accuracy gap from the best to favor a smaller CNN")
    parser.add_argument("--widths", type=int, nargs="+", default=[4, 6, 8, 12, 16])
    parser.add_argument("--max-epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--validation-size", type=int, default=5000)
    parser.add_argument("--augment", action="store_true",
                        help="apply mild rotation and shift to training images only")
    parser.add_argument("--skip-test", action="store_true",
                        help="do not inspect the test split during exploratory tuning")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/tuning"))
    args = parser.parse_args()
    if not 0 < args.target_accuracy < 1 or not 0 <= args.accuracy_tolerance < 1:
        parser.error("target accuracy must be between 0 and 1")
    if min(args.widths) < 1 or args.max_epochs < 1 or args.patience < 1 or args.batch_size < 1:
        parser.error("widths, epochs, patience, and batch size must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS is not available in this PyTorch installation")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    dataset = datasets.MNIST(args.data_dir, train=True, download=True, transform=transforms.ToTensor())
    if args.augment:
        augmented_dataset = datasets.MNIST(
            args.data_dir, train=True, download=False,
            transform=transforms.Compose([
                transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
                transforms.ToTensor(),
            ]),
        )
    else:
        augmented_dataset = dataset
    test_set = datasets.MNIST(args.data_dir, train=False, download=True, transform=transforms.ToTensor())
    train_set, validation_set = random_split(
        dataset,
        [len(dataset) - args.validation_size, args.validation_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    validation_loader = DataLoader(validation_set, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    trials = []
    models = {}
    selected_width = None
    for width in sorted(set(args.widths)):
        train_loader = DataLoader(
            Subset(augmented_dataset, train_set.indices), batch_size=args.batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(args.seed),
        )
        candidate, result = fit_width(
            width, train_loader, validation_loader, args.max_epochs, args.patience,
            args.learning_rate, device, args.seed,
        )
        trials.append(result)
        models[width] = candidate
        if result["validation_accuracy"] >= args.target_accuracy:
            selected_width = width
            print("Target reached; stopping at the smallest tested width that met it.", flush=True)
            break

    if selected_width is None:
        best_result = choose_smallest_near_best(trials, args.accuracy_tolerance)
        selected_width = best_result["width"]
        print(
            f"Target not reached; selecting the smallest model within "
            f"{args.accuracy_tolerance:.2%} of the best validation score.",
            flush=True,
        )
    else:
        best_result = next(trial for trial in trials if trial["width"] == selected_width)
    best_model = models[selected_width]

    if args.skip_test:
        test_loss = test_accuracy = None
    else:
        test_loss, test_accuracy = evaluate(best_model, test_loader, device)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    with (args.results_dir / "width_search.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(trials[0]) + ["selected"])
        writer.writeheader()
        for trial in trials:
            writer.writerow({**trial, "selected": trial["width"] == best_result["width"]})
    torch.save(
        {
            "model_state_dict": best_model.cpu().state_dict(),
            "width": best_result["width"],
            "parameters": best_result["parameters"],
            "best_epoch": best_result["best_epoch"],
            "validation_accuracy": best_result["validation_accuracy"],
            "augmentation": args.augment,
            "test_accuracy": test_accuracy,
            "seed": args.seed,
        },
        args.results_dir / "best_cnn.pt",
    )
    print(f"Selected width: {best_result['width']} ({best_result['parameters']:,} parameters)")
    print(f"Best validation accuracy: {best_result['validation_accuracy']:.4%}")
    if args.skip_test:
        print("MNIST test split not evaluated (exploratory tuning).")
    else:
        print(f"MNIST test accuracy: {test_accuracy:.4%} (loss {test_loss:.4f})")
    print(f"Saved search table and model under {args.results_dir}")


if __name__ == "__main__":
    main()
