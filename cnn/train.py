import csv
import random
import time
from os.path import relpath
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

from cnn.dataset import ImageDataset
from cnn.model import SimpleCNN
from utils.dataset import load_split
from utils.evaluate import evaluate


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(labels)
        correct += (outputs.argmax(dim=1) == labels).sum().item()

    return total_loss / len(loader.dataset), correct / len(loader.dataset)


def evaluate_model(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item() * len(labels)
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(outputs.argmax(dim=1).cpu().tolist())

    scores = evaluate(all_labels, all_predictions)
    return total_loss / len(loader.dataset), scores, all_labels, all_predictions


def train(config, experiment_id="baseline", description="Baseline",
          result_dir=None, model_dir=None):
    root = Path(__file__).resolve().parents[1]
    dataset_dir = root / config["dataset_dir"]
    split_dir = root / config["split_dir"]
    result_dir = Path(result_dir) if result_dir is not None else root / "runs/cnn"
    model_dir = Path(model_dir) if model_dir is not None else root / "runs/cnn/models"
    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / f"{experiment_id}.pt"
    history_path = result_dir / f"{experiment_id}_history.csv"
    confusion_path = result_dir / f"{experiment_id}_confusion_matrix.csv"
    predictions_path = result_dir / f"{experiment_id}_predictions.csv"

    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train_paths, train_labels = load_split(dataset_dir, split_dir / "train.csv")
    val_paths, val_labels = load_split(dataset_dir, split_dir / "val.csv")
    class_names = sorted(set(train_labels.tolist()))
    train_data = ImageDataset(train_paths, train_labels, class_names, config["image_size"])
    val_data = ImageDataset(val_paths, val_labels, class_names, config["image_size"])
    train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=32, shuffle=False, num_workers=0)

    channels = config["channels"]
    model = SimpleCNN(config["image_size"], len(class_names), config["dropout"], channels).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    print(f"\n{experiment_id}: {description}", flush=True)
    print(f"Training device: {device}; inference device: cpu", flush=True)
    print(f"Training images: {len(train_data)}; validation images: {len(val_data)}", flush=True)
    print(f"LR: {config['learning_rate']}; batch: {config['batch_size']}; dropout: {config['dropout']}; "
          f"channels: {channels}; image size: {config['image_size']}; seed: {config['seed']}", flush=True)
    history = []
    best_macro_f1 = -1.0
    training_time = 0.0

    for epoch in range(1, config["epochs"] + 1):
        # Time training only, including loading and preprocessing training images.
        if device.type == "mps":
            torch.mps.synchronize()
        start = time.perf_counter()
        train_loss, train_accuracy = train_one_epoch(model, train_loader, criterion, optimizer, device)
        if device.type == "mps":
            torch.mps.synchronize()
        training_time += time.perf_counter() - start
        val_loss, val_scores, _, _ = evaluate_model(model, val_loader, criterion, device)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_accuracy": train_accuracy,
            "val_accuracy": val_scores["accuracy"],
            "val_macro_f1": val_scores["macro_f1"],
        })
        print(f"Epoch {epoch}/{config['epochs']} | train loss: {train_loss:.4f}, acc: {train_accuracy:.4f} | "
              f"val loss: {val_loss:.4f}, acc: {val_scores['accuracy']:.4f}, "
              f"F1: {val_scores['macro_f1']:.4f}", flush=True)

        # Keep the checkpoint with the best validation score across classes.
        if val_scores["macro_f1"] > best_macro_f1:
            best_macro_f1 = val_scores["macro_f1"]
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": config,
                "class_names": class_names,
                "best_epoch": epoch,
            }, model_path)

        with open(history_path, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

    # Load the best checkpoint and measure complete single-image predictions on CPU.
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    model = model.to("cpu")
    model.load_state_dict(checkpoint["model_state_dict"])
    train_eval_loader = DataLoader(train_data, batch_size=32, shuffle=False, num_workers=0)
    _, train_scores, _, _ = evaluate_model(model, train_eval_loader, criterion, torch.device("cpu"))
    model.eval()
    labels, predictions, inference_times_ms = [], [], []
    print("Measuring single-image validation latency on CPU", flush=True)
    with torch.no_grad():
        for index in range(len(val_data)):
            start = time.perf_counter()
            image, label = val_data[index]
            prediction = int(model(image.unsqueeze(0)).argmax(dim=1).item())
            inference_times_ms.append((time.perf_counter() - start) * 1000)
            labels.append(label)
            predictions.append(prediction)
    val_scores = evaluate(labels, predictions)

    matrix = confusion_matrix(labels, predictions, labels=list(range(len(class_names))))
    with open(confusion_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["actual / predicted"] + class_names)
        for name, row in zip(class_names, matrix):
            writer.writerow([name] + row.tolist())
    with open(predictions_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "actual", "predicted", "inference_time_ms"])
        for path, label, prediction, latency in zip(val_paths, labels, predictions, inference_times_ms):
            writer.writerow([Path(relpath(path, root)).as_posix(), class_names[label],
                             class_names[prediction], latency])

    results = {
        "experiment_id": experiment_id,
        "description": description,
        "learning_rate": config["learning_rate"],
        "batch_size": config["batch_size"],
        "dropout": config["dropout"],
        "channels": "-".join(str(c) for c in channels),
        "image_size": config["image_size"],
        "epochs": config["epochs"],
        "seed": config["seed"],
        "train_size": len(train_data),
        "val_size": len(val_data),
        "train_device": str(device),
        "inference_device": "cpu",
        "best_epoch": checkpoint["best_epoch"],
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "train_accuracy": train_scores["accuracy"],
        "val_accuracy": val_scores["accuracy"],
        "train_macro_f1": train_scores["macro_f1"],
        "val_macro_f1": val_scores["macro_f1"],
        "training_time_s": training_time,
        "inference_mean_ms": float(np.mean(inference_times_ms)),
        "inference_p95_ms": float(np.percentile(inference_times_ms, 95)),
        "model_size_mb": model_path.stat().st_size / (1024 * 1024),
        "model_path": Path(relpath(model_path, root)).as_posix(),
        "history_path": Path(relpath(history_path, root)).as_posix(),
        "confusion_matrix_path": Path(relpath(confusion_path, root)).as_posix(),
        "predictions_path": Path(relpath(predictions_path, root)).as_posix(),
    }
    with open(result_dir / f"{experiment_id}.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results))
        writer.writeheader()
        writer.writerow(results)

    print(f"Best epoch: {checkpoint['best_epoch']}; train accuracy: {train_scores['accuracy']:.4f}", flush=True)
    print(f"Validation accuracy: {val_scores['accuracy']:.4f}; Macro F1: {val_scores['macro_f1']:.4f}", flush=True)
    print(f"Mean/P95 latency: {results['inference_mean_ms']:.3f}/{results['inference_p95_ms']:.3f} ms; "
          f"model size: {results['model_size_mb']:.2f} MiB", flush=True)
    return results
