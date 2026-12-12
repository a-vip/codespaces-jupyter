"""Train and evaluate a CIFAR-10 residual CNN with automatic stopping."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm


CLASSES = (
    "plane",
    "car",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.shortcut = (
            nn.Identity()
            if stride == 1 and in_channels == out_channels
            else nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(self.layers(inputs) + self.shortcut(inputs))


class CifarResidualNet(nn.Module):
    """A small ResNet-style model designed for 32x32 CIFAR-10 images."""

    def __init__(self, num_classes: int = len(CLASSES)) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            ResidualBlock(32, 32),
            ResidualBlock(32, 64, stride=2),
            ResidualBlock(64, 64),
            ResidualBlock(64, 128, stride=2),
            ResidualBlock(128, 128),
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, num_classes))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(inputs))


def metrics_from_confusion_matrix(confusion: torch.Tensor) -> dict[str, list[float]]:
    """Calculate per-class precision, recall and F1 from a confusion matrix."""
    confusion = confusion.to(dtype=torch.float64)
    true_positive = confusion.diag()
    precision = true_positive / confusion.sum(dim=0).clamp_min(1)
    recall = true_positive / confusion.sum(dim=1).clamp_min(1)
    f1 = 2 * precision * recall / (precision + recall).clamp_min(1e-12)
    return {
        "precision": precision.tolist(),
        "recall": recall.tolist(),
        "f1": f1.tolist(),
    }


def evaluate(
    model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device
) -> tuple[float, float, torch.Tensor]:
    model.eval()
    total_loss = 0.0
    total = 0
    confusion = torch.zeros((len(CLASSES), len(CLASSES)), dtype=torch.int64)

    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * labels.size(0)
            predictions = outputs.argmax(dim=1)
            encoded = labels * len(CLASSES) + predictions
            confusion += torch.bincount(
                encoded.cpu(), minlength=len(CLASSES) ** 2
            ).reshape(len(CLASSES), len(CLASSES))
            total += labels.size(0)

    accuracy = 100.0 * confusion.diag().sum().item() / max(total, 1)
    return total_loss / max(total, 1), accuracy, confusion


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    max_epochs: int,
) -> float:
    model.train()
    total_loss = 0.0
    total = 0
    progress = tqdm(loader, desc=f"Epoch {epoch}/{max_epochs}", leave=False)

    for images, labels in progress:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        total += labels.size(0)
        progress.set_postfix(loss=f"{loss.item():.3f}")

    return total_loss / max(total, 1)


def plot_results(history: list[dict[str, float]], metrics: dict[str, list[float]], output_dir: Path) -> None:
    epochs = [int(item["epoch"]) for item in history]
    train_losses = [item["train_loss"] for item in history]
    validation_losses = [item["validation_loss"] for item in history]
    validation_accuracies = [item["validation_accuracy"] for item in history]

    figure, loss_axis = plt.subplots(figsize=(8, 5))
    accuracy_axis = loss_axis.twinx()
    loss_axis.plot(epochs, train_losses, marker="o", label="Training loss")
    loss_axis.plot(epochs, validation_losses, marker="o", label="Validation loss")
    accuracy_axis.plot(
        epochs, validation_accuracies, color="green", marker="s", label="Validation accuracy"
    )
    loss_axis.set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Training progress")
    accuracy_axis.set_ylabel("Accuracy (%)")
    lines = loss_axis.lines + accuracy_axis.lines
    loss_axis.legend(lines, [line.get_label() for line in lines], loc="center right")
    figure.tight_layout()
    figure.savefig(output_dir / "training_curves.png", dpi=160)
    plt.close(figure)

    figure = plt.figure(figsize=(8, 6))
    axis = figure.add_subplot(111, projection="3d")
    axis.plot(epochs, train_losses, validation_accuracies, marker="o", linewidth=2)
    axis.set(
        xlabel="Epoch",
        ylabel="Training loss",
        zlabel="Validation accuracy (%)",
        title="3D training trajectory",
    )
    figure.tight_layout()
    figure.savefig(output_dir / "training_trajectory_3d.png", dpi=160)
    plt.close(figure)

    figure = plt.figure(figsize=(14, 8))
    axis = figure.add_subplot(111, projection="3d")
    metric_names = ("precision", "recall", "f1")
    colors = ("#4c78a8", "#f58518", "#54a24b")
    for metric_index, (name, color) in enumerate(zip(metric_names, colors)):
        heights = np.asarray(metrics[name])
        axis.bar3d(
            np.arange(len(CLASSES)),
            np.full(len(CLASSES), metric_index),
            np.zeros(len(CLASSES)),
            0.65,
            0.65,
            heights,
            color=color,
            alpha=0.85,
            shade=True,
        )
    axis.set_xticks(np.arange(len(CLASSES)) + 0.325, CLASSES, rotation=25, ha="right")
    axis.set_yticks(np.arange(len(metric_names)) + 0.325, metric_names)
    axis.set_zlim(0, 1)
    axis.set_zlabel("Score")
    axis.set_title("3D per-class test-set performance")
    figure.subplots_adjust(left=0.02, right=0.95, bottom=0.2, top=0.9)
    figure.savefig(output_dir / "class_metrics_3d.png", dpi=160)
    plt.close(figure)


def make_loaders(
    data_dir: Path,
    batch_size: int,
    num_workers: int,
    max_train_samples: int | None,
    max_test_samples: int | None,
    seed: int,
    device: torch.device,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
        ]
    )
    evaluation_transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)]
    )
    train_dataset = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=train_transform
    )
    validation_dataset = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=evaluation_transform
    )
    test_dataset = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=evaluation_transform
    )
    (data_dir / "cifar-10-python.tar.gz").unlink(missing_ok=True)

    validation_count = 5000
    train_count = len(train_dataset) - validation_count
    if max_train_samples is not None:
        train_count = min(train_count, max_train_samples)
    if train_count < 1:
        raise ValueError("The training subset must contain at least one sample.")

    indices = torch.randperm(
        len(train_dataset), generator=torch.Generator().manual_seed(seed)
    ).tolist()
    validation_indices = indices[:validation_count]
    train_indices = indices[validation_count : validation_count + train_count]

    if max_test_samples is not None:
        test_dataset = Subset(test_dataset, range(min(max_test_samples, len(test_dataset))))

    loader_options = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(
        Subset(train_dataset, train_indices),
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        **loader_options,
    )
    validation_loader = DataLoader(
        Subset(validation_dataset, validation_indices), shuffle=False, **loader_options
    )
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_options)
    return train_loader, validation_loader, test_loader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-accuracy", type=float, default=85.0, help="Validation target in percent.")
    parser.add_argument("--max-epochs", type=int, default=30, help="Safety cap on training epochs.")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--max-train-samples", type=int, help="Optional smaller training subset for a quick run.")
    parser.add_argument("--max-test-samples", type=int, help="Optional smaller test subset for a quick run.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).parent / "data"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).parent / "results"
    )
    args = parser.parse_args()
    if not 0 < args.target_accuracy <= 100:
        parser.error("--target-accuracy must be between 0 and 100.")
    if args.max_epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        parser.error("--max-epochs and --batch-size must be positive; --num-workers cannot be negative.")
    if args.max_train_samples is not None and args.max_train_samples < 1:
        parser.error("--max-train-samples must be positive.")
    if args.max_test_samples is not None and args.max_test_samples < 1:
        parser.error("--max-test-samples must be positive.")
    return args


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
    torch.set_num_threads(min(4, torch.get_num_threads()))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_loader, validation_loader, test_loader = make_loaders(
        args.data_dir,
        args.batch_size,
        args.num_workers,
        args.max_train_samples,
        args.max_test_samples,
        args.seed,
        device,
    )

    model = CifarResidualNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=5e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.max_epochs
    )
    history: list[dict[str, float]] = []
    best_accuracy = -1.0
    best_validation_loss = float("inf")
    best_model_path = args.output_dir / "best_model.pth"
    started_at = time.monotonic()

    print(f"Training on {device}; target validation accuracy: {args.target_accuracy:.1f}%")
    for epoch in range(1, args.max_epochs + 1):
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, args.max_epochs
        )
        validation_loss, validation_accuracy, _ = evaluate(
            model, validation_loader, criterion, device
        )
        scheduler.step()
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
            }
        )
        print(
            f"Epoch {epoch:02d}/{args.max_epochs}: "
            f"train loss={train_loss:.4f}, validation loss={validation_loss:.4f}, "
            f"validation accuracy={validation_accuracy:.2f}%"
        )

        if validation_accuracy > best_accuracy or (
            validation_accuracy == best_accuracy and validation_loss < best_validation_loss
        ):
            best_accuracy = validation_accuracy
            best_validation_loss = validation_loss
            torch.save(model.state_dict(), best_model_path)

        if validation_accuracy >= args.target_accuracy:
            print(f"Reached the validation target after {epoch} epoch(s).")
            break
    else:
        print(
            f"Stopped at the {args.max_epochs}-epoch safety cap; "
            f"the {args.target_accuracy:.1f}% validation target was not reached."
        )

    model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
    test_loss, test_accuracy, confusion = evaluate(model, test_loader, criterion, device)
    class_metrics = metrics_from_confusion_matrix(confusion)
    plot_results(history, class_metrics, args.output_dir)
    results = {
        "seed": args.seed,
        "device": str(device),
        "target_validation_accuracy": args.target_accuracy,
        "target_reached": best_accuracy >= args.target_accuracy,
        "epochs_trained": len(history),
        "best_validation_accuracy": best_accuracy,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "class_metrics": class_metrics,
        "confusion_matrix": confusion.tolist(),
        "history": history,
        "elapsed_seconds": time.monotonic() - started_at,
        "best_model": str(best_model_path),
    }
    results_path = args.output_dir / "metrics.json"
    results_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(
        f"Final held-out test accuracy: {test_accuracy:.2f}% "
        f"(best validation accuracy: {best_accuracy:.2f}%)."
    )
    print(f"Metrics and graphs saved to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
