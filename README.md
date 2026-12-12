# CIFAR-10 Image Classification with PyTorch

An educational computer-vision project comparing a beginner CNN with a
residual convolutional neural network (CNN) on CIFAR-10. It includes a
reproducible training pipeline, validation-based checkpoint selection,
held-out evaluation, per-class metrics, and visual experiment reports.

## Pilot result

In the recorded 10-epoch pilot, the residual CNN scored **51.26%** accuracy on
the 10,000-image CIFAR-10 test set, compared with **35.93%** for the original
CNN: an improvement of **15.33 percentage points**. Both models used the same
seeded split, 2,000-image training subset, augmentation, optimizer, and
validation procedure.

This is promising pilot evidence, not a full-data benchmark or a claim of
state-of-the-art accuracy. The smaller training subset and single seed limit
generalization; run the full experiment and repeat seeds before drawing broader
conclusions.

![Held-out accuracy comparison for the original and residual CNN](notebooks/results/comparison_test_accuracy.png)

![Validation accuracy and loss across the pilot training run](notebooks/results/comparison_curves.png)

![Held-out confusion matrices for both models](notebooks/results/comparison_confusion_matrices.png)

## Quick start

Install the requirements in a Python environment, then launch
`notebooks/image-classifier.ipynb` in Jupyter or VS Code. CIFAR-10 is downloaded
to `notebooks/data/` on the first run and is not committed to this repository.

Run the pilot comparison from the repository root:

```bash
python notebooks/compare_image_classifiers.py --max-train-samples 2000 --epochs 10
```

The comparison uses a fixed 5,000-image validation split and the standard
10,000-image test set by default. It writes JSON metrics and validation,
accuracy, and confusion-matrix plots to `notebooks/results/`. Reduce
`--max-test-samples` for a faster pipeline check; reduced runs are not
benchmarks.

## Train the residual CNN

```bash
python notebooks/train_image_classifier.py --target-accuracy 85 --max-epochs 30
```

The CIFAR-10-specific residual CNN uses batch normalization, dropout, random
crops and horizontal flips, AdamW, and a cosine learning-rate schedule. The
trainer checks a fixed validation split after each epoch, saves the best
validation checkpoint, and evaluates the test set only after training.
Reaching the 85% validation target is a goal, not a guarantee; the run reports
if it stops at the 30-epoch cap first.

For a quick pipeline check, add
`--max-train-samples 2000 --max-test-samples 500 --max-epochs 2`. This is not an
accuracy benchmark. Training metrics, model checkpoint, and visualizations are
written to `notebooks/results/`.

The requirements select CPU-only PyTorch wheels for Codespaces. The downloaded
CIFAR-10 archive is removed after `torchvision` successfully loads the
extracted dataset.

## Data and scope

CIFAR-10 contains 60,000 32×32 color images across 10 object classes. It is
used here as a learning and model-comparison benchmark, not as evidence about
real-world safety or social fairness. Dataset details and original
documentation are available from the
[University of Toronto CIFAR-10 page](https://www.cs.toronto.edu/~kriz/cifar.html).
