import csv
import time
from os.path import relpath
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import confusion_matrix

from traditional.bovw import build_vocabulary, encode_images
from traditional.sift import extract_sift
from traditional.svm import train_svm
from utils.dataset import load_split
from utils.evaluate import evaluate


def train(config, experiment_id="baseline", description="Baseline",
          result_dir=None, model_dir=None):
    root = Path(__file__).resolve().parents[1]
    dataset_dir = root / config["dataset_dir"]
    split_dir = root / config["split_dir"]
    result_dir = Path(result_dir) if result_dir is not None else root / "runs/traditional"
    model_dir = Path(model_dir) if model_dir is not None else root / "runs/traditional/models"
    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    normalisation = config["bovw"]["normalisation"]

    train_paths, train_labels = load_split(dataset_dir, split_dir / "train.csv")
    val_paths, val_labels = load_split(dataset_dir, split_dir / "val.csv")
    print(f"\n{experiment_id}: {description}", flush=True)
    print(f"Training images: {len(train_paths)}; validation images: {len(val_paths)}", flush=True)

    print("1. Extracting training SIFT descriptors", flush=True)
    start = time.perf_counter()
    train_descriptors = extract_sift(train_paths, config["sift"])
    feature_time = time.perf_counter() - start
    avg_keypoints = float(np.mean([len(d) for d in train_descriptors]))

    print("2. Building the training vocabulary", flush=True)
    start = time.perf_counter()
    vocabulary = build_vocabulary(
        train_descriptors, config["bovw"]["vocabulary_size"], config["seed"],
        config["bovw"]["n_init"], config["bovw"]["max_iter"],
    )
    vocabulary_time = time.perf_counter() - start

    print(f"3. Encoding training images using {normalisation}", flush=True)
    start = time.perf_counter()
    train_features = encode_images(train_descriptors, vocabulary, normalisation)
    encoding_time = time.perf_counter() - start

    print("4. Training the SVM", flush=True)
    start = time.perf_counter()
    classifier = train_svm(train_features, train_labels, config["svm"])
    svm_train_time = time.perf_counter() - start
    training_time = feature_time + vocabulary_time + encoding_time + svm_train_time
    train_scores = evaluate(train_labels, classifier.predict(train_features))

    # Time the complete prediction pipeline separately for each validation image.
    print("5. Predicting validation images and measuring latency", flush=True)
    val_predictions = []
    inference_times_ms = []
    for path in val_paths:
        start = time.perf_counter()
        descriptors = extract_sift([path], config["sift"])
        features = encode_images(descriptors, vocabulary, normalisation)
        prediction = classifier.predict(features)[0]
        inference_times_ms.append((time.perf_counter() - start) * 1000)
        val_predictions.append(prediction)

    val_scores = evaluate(val_labels, val_predictions)
    model_path = model_dir / f"{experiment_id}.joblib"
    confusion_path = result_dir / f"{experiment_id}_confusion_matrix.csv"
    predictions_path = result_dir / f"{experiment_id}_predictions.csv"

    joblib.dump(
        {"vocabulary": vocabulary, "classifier": classifier, "config": config},
        model_path,
    )
    matrix = confusion_matrix(val_labels, val_predictions, labels=classifier.classes_)
    with open(confusion_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["actual / predicted"] + list(classifier.classes_))
        for name, row in zip(classifier.classes_, matrix):
            writer.writerow([name] + row.tolist())

    with open(predictions_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image_path", "actual", "predicted", "inference_time_ms"])
        relative_paths = (Path(relpath(path, root)).as_posix() for path in val_paths)
        writer.writerows(zip(relative_paths, val_labels, val_predictions, inference_times_ms))

    results = {
        "experiment_id": experiment_id,
        "description": description,
        "nfeatures": config["sift"]["nfeatures"],
        "contrastThreshold": config["sift"]["contrastThreshold"],
        "edgeThreshold": config["sift"]["edgeThreshold"],
        "nOctaveLayers": config["sift"]["nOctaveLayers"],
        "sigma": config["sift"]["sigma"],
        "vocabulary_size": config["bovw"]["vocabulary_size"],
        "normalisation": normalisation,
        "kmeans_n_init": config["bovw"]["n_init"],
        "kmeans_max_iter": config["bovw"]["max_iter"],
        "kernel": config["svm"]["kernel"],
        "C": config["svm"]["C"],
        "gamma": config["svm"]["gamma"],
        "seed": config["seed"],
        "train_size": len(train_paths),
        "val_size": len(val_paths),
        "train_accuracy": train_scores["accuracy"],
        "val_accuracy": val_scores["accuracy"],
        "train_macro_f1": train_scores["macro_f1"],
        "val_macro_f1": val_scores["macro_f1"],
        "avg_keypoints": avg_keypoints,
        "feature_time_s": feature_time,
        "vocabulary_time_s": vocabulary_time,
        "encoding_time_s": encoding_time,
        "svm_train_time_s": svm_train_time,
        "training_time_s": training_time,
        "inference_mean_ms": float(np.mean(inference_times_ms)),
        "inference_p95_ms": float(np.percentile(inference_times_ms, 95)),
        "model_size_mb": model_path.stat().st_size / (1024 * 1024),
        "model_path": Path(relpath(model_path, root)).as_posix(),
        "confusion_matrix_path": Path(relpath(confusion_path, root)).as_posix(),
        "predictions_path": Path(relpath(predictions_path, root)).as_posix(),
    }
    with open(result_dir / f"{experiment_id}.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results))
        writer.writeheader()
        writer.writerow(results)

    print(f"Training accuracy: {train_scores['accuracy']:.4f}")
    print(f"Validation accuracy: {val_scores['accuracy']:.4f}")
    print(f"Validation Macro F1: {val_scores['macro_f1']:.4f}")
    print(f"Mean inference latency: {results['inference_mean_ms']:.3f} ms", flush=True)
    return results
