import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset

from train_image_classifier import (
    CifarResidualNet,
    evaluate,
    make_loaders,
    metrics_from_confusion_matrix,
    plot_results,
    train_epoch,
)


class FakeCifarDataset(Dataset):
    def __init__(self, train: bool) -> None:
        self.train = train

    def __len__(self) -> int:
        return 6000 if self.train else 1000

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return torch.zeros(3, 32, 32), 0


class ImageClassifierTests(unittest.TestCase):
    def test_model_returns_one_score_per_class(self) -> None:
        model = CifarResidualNet().eval()
        with torch.inference_mode():
            scores = model(torch.randn(2, 3, 32, 32))
        self.assertEqual(scores.shape, (2, 10))

    def test_class_metrics_handle_classes_without_predictions(self) -> None:
        confusion = torch.zeros((10, 10), dtype=torch.int64)
        confusion[0, 0] = 8
        confusion[0, 1] = 2
        metrics = metrics_from_confusion_matrix(confusion)
        self.assertAlmostEqual(metrics["precision"][0], 1.0)
        self.assertAlmostEqual(metrics["recall"][0], 0.8)
        self.assertAlmostEqual(metrics["f1"][0], 8 / 9)
        self.assertEqual(metrics["precision"][1], 0.0)
        self.assertEqual(metrics["recall"][1], 0.0)
        self.assertEqual(metrics["f1"][1], 0.0)

    def test_training_evaluation_and_graphs_work_on_a_small_batch(self) -> None:
        images = torch.randn(4, 3, 32, 32)
        labels = torch.tensor([0, 1, 0, 1])
        loader = DataLoader(TensorDataset(images, labels), batch_size=2)
        model = CifarResidualNet()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        device = torch.device("cpu")

        train_loss = train_epoch(model, loader, criterion, optimizer, device, 1, 1)
        validation_loss, validation_accuracy, confusion = evaluate(
            model, loader, criterion, device
        )
        self.assertTrue(torch.isfinite(torch.tensor(train_loss)))
        self.assertTrue(torch.isfinite(torch.tensor(validation_loss)))
        self.assertGreaterEqual(validation_accuracy, 0)
        self.assertEqual(confusion.sum().item(), len(labels))

        history = [
            {
                "epoch": 1,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_accuracy": validation_accuracy,
            }
        ]
        with TemporaryDirectory() as output_dir:
            plot_results(
                history, metrics_from_confusion_matrix(confusion), Path(output_dir)
            )
            for name in (
                "training_curves.png",
                "training_trajectory_3d.png",
                "class_metrics_3d.png",
            ):
                self.assertGreater((Path(output_dir) / name).stat().st_size, 0)

    def test_loader_removes_archive_after_datasets_load_successfully(self) -> None:
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "cifar-10-python.tar.gz"
            archive.write_bytes(b"download archive")
            with patch(
                "train_image_classifier.datasets.CIFAR10",
                side_effect=lambda root, train, **kwargs: FakeCifarDataset(train),
            ):
                make_loaders(
                    Path(directory),
                    batch_size=1,
                    num_workers=0,
                    max_train_samples=1,
                    max_test_samples=1,
                    seed=42,
                    device=torch.device("cpu"),
                )
            self.assertFalse(archive.exists())


if __name__ == "__main__":
    unittest.main()
