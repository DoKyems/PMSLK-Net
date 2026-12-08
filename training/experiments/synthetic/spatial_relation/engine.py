"""Training and evaluation utilities for the synthetic experiment."""

from __future__ import annotations

import copy
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from utils.amp import require_finite_model_state


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def macro_f1_score(
    targets: torch.Tensor,
    predictions: torch.Tensor,
    num_classes: int = 2,
) -> float:
    scores = []
    for class_index in range(num_classes):
        true_positive = int(
            ((targets == class_index) & (predictions == class_index)).sum()
        )
        false_positive = int(
            ((targets != class_index) & (predictions == class_index)).sum()
        )
        false_negative = int(
            ((targets == class_index) & (predictions != class_index)).sum()
        )
        denominator = 2 * true_positive + false_positive + false_negative
        scores.append(
            0.0 if denominator == 0 else 2 * true_positive / denominator
        )
    return float(np.mean(scores))


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    loss_sum = 0.0
    targets = []
    predictions = []
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(inputs)
        loss = criterion(logits, labels)
        if not torch.isfinite(logits).all() or not torch.isfinite(loss):
            raise FloatingPointError("Synthetic evaluation produced nonfinite logits/loss")
        loss_sum += float(loss) * inputs.size(0)
        targets.append(labels.cpu())
        predictions.append(logits.argmax(dim=1).cpu())

    if not targets:
        raise ValueError("Synthetic evaluation loader is empty")
    all_targets = torch.cat(targets)
    all_predictions = torch.cat(predictions)
    return {
        "loss": loss_sum / len(loader.dataset),
        "accuracy": float((all_targets == all_predictions).float().mean()),
        "macro_f1": macro_f1_score(all_targets, all_predictions),
    }


def train_one_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    patience: int,
    verbose: bool = True,
) -> Tuple[Dict[str, float], List[Dict[str, float]], nn.Module]:
    """Train, restore the best validation checkpoint, then evaluate test once."""
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    best_state = copy.deepcopy(model.state_dict())
    best_val_accuracy = -1.0
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum = 0.0
        train_correct = 0
        train_total = 0
        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = criterion(logits, labels)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise FloatingPointError("Synthetic training produced nonfinite logits/loss")
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise FloatingPointError("Synthetic training produced nonfinite gradients")
            optimizer.step()

            train_loss_sum += float(loss.detach()) * inputs.size(0)
            train_correct += int((logits.argmax(dim=1) == labels).sum())
            train_total += inputs.size(0)

        if train_total == 0:
            raise ValueError("Synthetic training loader is empty")
        require_finite_model_state(model, context="Synthetic epoch state")
        val_metrics = evaluate(model, val_loader, criterion, device)
        row = {
            "epoch": float(epoch),
            "train_loss": train_loss_sum / train_total,
            "train_accuracy": train_correct / train_total,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)
        if verbose:
            print(
                f"  epoch={epoch:02d} "
                f"train_loss={row['train_loss']:.4f} "
                f"train_acc={row['train_accuracy']:.4f} "
                f"val_loss={row['val_loss']:.4f} "
                f"val_acc={row['val_accuracy']:.4f}"
            )

        accuracy_improved = val_metrics["accuracy"] > best_val_accuracy
        tie_with_lower_loss = (
            val_metrics["accuracy"] == best_val_accuracy
            and val_metrics["loss"] < best_val_loss
        )
        if accuracy_improved or tie_with_lower_loss:
            best_val_accuracy = val_metrics["accuracy"]
            best_val_loss = val_metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if patience > 0 and epochs_without_improvement >= patience:
                if verbose:
                    print(f"  early stopping after epoch {epoch}")
                break

    model.load_state_dict(best_state)
    test_metrics = evaluate(model, test_loader, criterion, device)
    test_metrics.update(
        {
            "best_val_accuracy": best_val_accuracy,
            "best_val_loss": best_val_loss,
            "best_epoch": float(
                max(
                    history,
                    key=lambda row: (
                        row["val_accuracy"],
                        -row["val_loss"],
                    ),
                )["epoch"]
            ),
        }
    )
    return test_metrics, history, model
