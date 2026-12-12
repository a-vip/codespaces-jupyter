"""Compare the notebook CNN with the residual CNN on a shared CIFAR-10 split."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Callable, TypedDict

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from train_image_classifier import (
    CLASSES,
    CifarResidualNet,
    evaluate,
    make_loaders,
    train_epoch,
)


class NotebookCNN(nn.Module):
    """The original CNN architecture from image-classifier.ipynb."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, len(CLASSES))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        inputs = self.pool(torch.relu(self.conv1(inputs)))
        inputs = self.pool(torch.relu(self.conv2(inputs)))
        inputs = torch.flatten(inputs, 1)
        inputs = torch.relu(self.fc1(inputs))
        inputs = torch.relu(self.fc2(inputs))
        return self.fc3(inputs)


class EpochMetrics(TypedDict):
    epoch: int
    train_loss: float
    validation_loss: float
    validation_accuracy: float


class ModelMetrics(TypedDict):
    parameters: int
    best_validation_accuracy: float
    best_validation_loss: float
    test_loss: float
    test_accuracy: float
    class_accuracy: list[float]
    confusion_matrix: list[list[int]]
    history: list[EpochMetrics]
    elapsed_seconds: float


class ComparisonResults(TypedDict):
    seed: int
    device: str
    epochs: int
    train_samples: int
    validation_samples: int
    test_samples: int
    test_accuracy_difference_percentage_points: float
    comparison_note: str
    models: dict[str, ModelMetrics]


def train_and_evaluate(
    name: str,
    model_factory: Callable[[], nn.Module],
    train_loader: torch.utils.data.DataLoader,
    validation_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epochs: int,
    seed: int,
) -> ModelMetrics:
    torch.manual_seed(seed)
    model = model_factory().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    if train_loader.generator is None:
        raise RuntimeError("The training loader must use a seeded generator.")
    train_loader.generator.manual_seed(seed)
    torch.manual_seed(seed)
    history: list[dict[str, float]] = []
    best_accuracy = -1.0
    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    started_at = time.monotonic()

    for epoch in range(1, epochs + 1):
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, epochs
        )
        validation_loss, validation_accuracy, _ = evaluate(
            model, validation_loader, criterion, device
        )
        if scheduler is not None:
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
            f"{name} epoch {epoch}/{epochs}: "
            f"validation loss={validation_loss:.4f}, "
            f"validation accuracy={validation_accuracy:.2f}%"
        )

        if validation_accuracy > best_accuracy or (
            validation_accuracy == best_accuracy and validation_loss < best_loss
        ):
            best_accuracy = validation_accuracy
            best_loss = validation_loss
            best_state = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError(f"{name} did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    test_loss, test_accuracy, confusion = evaluate(
        model, test_loader, criterion, device
    )
    confusion_array = confusion.numpy()
    class_accuracy = (
        np.diag(confusion_array) / np.maximum(confusion_array.sum(axis=1), 1)
    ).tolist()

    return {
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "best_validation_accuracy": best_accuracy,
        "best_validation_loss": best_loss,
        "test_loss": test_loss,
        "test_accuracy": test_accuracy,
        "class_accuracy": class_accuracy,
        "confusion_matrix": confusion_array.tolist(),
        "history": history,
        "elapsed_seconds": time.monotonic() - started_at,
    }


def save_comparison_plots(results: ComparisonResults, output_dir: Path) -> None:
    models = results["models"]
    names = ("notebook_cnn", "residual_cnn")
    labels = ("Original notebook CNN", "Residual CNN")
    colors = ("#4c78a8", "#f58518")

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, label, color in zip(names, labels, colors):
        history = models[name]["history"]
        epochs = [item["epoch"] for item in history]
        axes[0].plot(
            epochs,
            [item["validation_accuracy"] for item in history],
            marker="o",
            label=label,
            color=color,
        )
        axes[1].plot(
            epochs,
            [item["validation_loss"] for item in history],
            marker="o",
            label=label,
            color=color,
        )
    axes[0].set(xlabel="Epoch", ylabel="Accuracy (%)", title="Validation accuracy")
    axes[1].set(xlabel="Epoch", ylabel="Cross-entropy loss", title="Validation loss")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "comparison_curves.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(14, 5))
    test_accuracies = [models[name]["test_accuracy"] for name in names]
    axes[0].bar(labels, test_accuracies, color=colors)
    axes[0].set(ylabel="Accuracy (%)", title="Held-out test accuracy")
    axes[0].tick_params(axis="x", rotation=12)
    x = np.arange(len(CLASSES))
    width = 0.38
    for index, (name, label, color) in enumerate(zip(names, labels, colors)):
        axes[1].bar(
            x + (index - 0.5) * width,
            np.asarray(models[name]["class_accuracy"]) * 100,
            width,
            label=label,
            color=color,
        )
    axes[1].set(
        xticks=x,
        xticklabels=CLASSES,
        ylabel="Accuracy (%)",
        title="Per-class held-out accuracy",
    )
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_dir / "comparison_test_accuracy.png", dpi=160)
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(12, 5))
    for axis, name, label in zip(axes, names, labels):
        matrix = np.asarray(models[name]["confusion_matrix"])
        image = axis.imshow(matrix, cmap="Blues")
        axis.set(
            xticks=np.arange(len(CLASSES)),
            yticks=np.arange(len(CLASSES)),
            xticklabels=CLASSES,
            yticklabels=CLASSES,
            xlabel="Predicted label",
            ylabel="True label",
            title=label,
        )
        axis.tick_params(axis="x", rotation=45)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output_dir / "comparison_confusion_matrices.png", dpi=160)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-train-samples", type=int, default=2000)
    parser.add_argument("--max-test-samples", type=int)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data-dir", type=Path, default=Path(__file__).parent / "data"
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).parent / "results"
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.max_train_samples < 1:
        parser.error("--epochs, --batch-size, and --max-train-samples must be positive.")
    if args.max_test_samples is not None and args.max_test_samples < 1:
        parser.error("--max-test-samples must be positive.")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative.")
    return args


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, validation_loader, test_loader = make_loaders(
        args.data_dir,
        args.batch_size,
        args.num_workers,
        args.max_train_samples,
        args.max_test_samples,
        args.seed,
        device,
    )
    criterion = nn.CrossEntropyLoss()
    model_factories: dict[str, Callable[[], nn.Module]] = {
        "notebook_cnn": NotebookCNN,
        "residual_cnn": CifarResidualNet,
    }
    models = {
        "notebook_cnn": train_and_evaluate(
            "notebook_cnn",
            model_factories["notebook_cnn"],
            train_loader,
            validation_loader,
            test_loader,
            criterion,
            device,
            args.epochs,
            args.seed,
        ),
        "residual_cnn": train_and_evaluate(
            "residual_cnn",
            model_factories["residual_cnn"],
            train_loader,
            validation_loader,
            test_loader,
            criterion,
            device,
            args.epochs,
            args.seed,
        ),
    }
    test_accuracy_difference = (
        models["residual_cnn"]["test_accuracy"]
        - models["notebook_cnn"]["test_accuracy"]
    )
    results: ComparisonResults = {
        "seed": args.seed,
        "device": str(device),
        "epochs": args.epochs,
        "train_samples": len(train_loader.dataset),
        "validation_samples": len(validation_loader.dataset),
        "test_samples": len(test_loader.dataset),
        "test_accuracy_difference_percentage_points": test_accuracy_difference,
        "comparison_note": (
            "Both architectures use the same seeded split, augmentation, "
            "normalization, AdamW optimizer, and cosine schedule. This isolates "
            "the architecture change in a controlled pilot; it is not a "
            "full-dataset benchmark."
        ),
        "models": models,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "comparison_metrics.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    save_comparison_plots(results, args.output_dir)
    print(
        f"Test accuracy: original CNN "
        f"{models['notebook_cnn']['test_accuracy']:.2f}%, residual CNN "
        f"{models['residual_cnn']['test_accuracy']:.2f}% "
        f"(difference: {test_accuracy_difference:+.2f} percentage points)."
    )
    print(f"Comparison metrics and graphs saved to {args.output_dir.resolve()}.")


if __name__ == "__main__":
    main()
