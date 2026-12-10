import copy
import csv
import shutil
from datetime import datetime
from pathlib import Path

import yaml

from traditional.train import train


RESULT_FIELDS = [
    "experiment_id", "description", "run_id", "reuse_from", "parameter_sources",
    "nfeatures", "contrastThreshold", "edgeThreshold", "nOctaveLayers", "sigma",
    "vocabulary_size", "normalisation", "kmeans_n_init", "kmeans_max_iter",
    "kernel", "C", "gamma", "seed", "train_size", "val_size",
    "train_accuracy", "val_accuracy", "train_macro_f1", "val_macro_f1",
    "avg_keypoints", "feature_time_s", "vocabulary_time_s", "encoding_time_s",
    "svm_train_time_s", "training_time_s", "inference_mean_ms", "inference_p95_ms",
    "model_size_mb", "model_path", "confusion_matrix_path", "predictions_path",
]


def make_config(base_config, row):
    config = copy.deepcopy(base_config)
    config["sift"]["nfeatures"] = int(row["nfeatures"])
    config["sift"]["contrastThreshold"] = float(row["contrastThreshold"])
    config["bovw"]["vocabulary_size"] = int(row["vocabulary_size"])
    config["bovw"]["normalisation"] = row["normalisation"]
    config["svm"]["kernel"] = row["kernel"]
    config["svm"]["C"] = float(row["C"])
    config["svm"]["gamma"] = float(row["gamma"])
    config["seed"] = int(row["seed"])
    return config


def save_result(results_file, result):
    write_header = not results_file.exists() or results_file.stat().st_size == 0
    with open(results_file, "a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(result)


def make_t9_row(results):
    parameter_names = [
        "nfeatures", "contrastThreshold", "vocabulary_size", "normalisation",
        "kernel", "C", "gamma", "seed",
    ]
    row = {name: results["T0"][name] for name in parameter_names}
    row.update(experiment_id="T9", description="Combined candidate", reuse_from="")
    sources = []
    groups = [
        ("nfeatures", ["T0", "T1a", "T1b"]),
        ("contrastThreshold", ["T0", "T2a", "T2b"]),
        ("vocabulary_size", ["T0", "T3a", "T3b"]),
        ("normalisation", ["T0", "T7a", "T7b"]),
    ]
    for parameter, experiment_ids in groups:
        winner = max(
            [results[name] for name in experiment_ids],
            key=lambda result: result["val_macro_f1"],
        )
        row[parameter] = winner[parameter]
        sources.append(f"{parameter}:{winner['experiment_id']}")

    # Keep kernel, C and gamma together as one tested classifier configuration.
    classifier_ids = ["T0", "T4"] + [f"T8{letter}" for letter in "abcdefghi"]
    winner = max(
        [results[name] for name in classifier_ids],
        key=lambda result: result["val_macro_f1"],
    )
    for parameter in ["kernel", "C", "gamma"]:
        row[parameter] = winner[parameter]
    sources.append(f"classifier:{winner['experiment_id']}")
    row["parameter_sources"] = "; ".join(sources)
    return row


def run_experiments(plan_file="config/traditional_experiments.csv",
                    config_file="config/traditional.yaml", run_t9=True):
    root = Path(__file__).resolve().parents[1]
    with open(root / config_file, encoding="utf-8") as file:
        base_config = yaml.safe_load(file)

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    result_dir = root / base_config["results_dir"] / run_id
    model_dir = root / base_config["models_dir"] / run_id
    results_file = root / base_config["results_file"]
    result_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_file.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(root / plan_file, result_dir / "experiment_plan.csv")
    with open(result_dir / "base_config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(base_config, file, sort_keys=False)

    print(f"Run ID: {run_id}", flush=True)
    print(f"Results CSV: {results_file}", flush=True)
    results = {}
    with open(root / plan_file, encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            experiment_id = row["experiment_id"]
            config = make_config(base_config, row)
            source = row["reuse_from"]

            # Reuse grid entries that match a configuration already tested.
            if source and config == make_config(base_config, results[source]):
                result = results[source].copy()
                result["experiment_id"] = experiment_id
                result["description"] = row["description"]
                result["reuse_from"] = source
                print(f"\n{experiment_id}: reusing {source}", flush=True)
            else:
                result = train(config, experiment_id, row["description"], result_dir, model_dir)
                result["reuse_from"] = ""

            result["run_id"] = run_id
            result["parameter_sources"] = ""
            save_result(results_file, result)
            results[experiment_id] = result

    if run_t9:
        row = make_t9_row(results)
        config = make_config(base_config, row)
        result = train(config, "T9", row["description"], result_dir, model_dir)
        result.update(run_id=run_id, reuse_from="", parameter_sources=row["parameter_sources"])
        save_result(results_file, result)
        results["T9"] = result

    # T9 is a candidate; retain an earlier model if it has a higher validation score.
    best = max(results.values(), key=lambda result: result["val_macro_f1"])
    shutil.copyfile(root / best["model_path"], model_dir / "best_model.joblib")
    best_config = make_config(base_config, best)
    best_config["selected_experiment"] = best["experiment_id"]
    best_config["selection_val_macro_f1"] = float(best["val_macro_f1"])
    with open(result_dir / "best_config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(best_config, file, sort_keys=False)

    print(f"\nSelected experiment: {best['experiment_id']}")
    print(f"Selected validation Macro F1: {best['val_macro_f1']:.4f}")
    print(f"Selected model: {model_dir / 'best_model.joblib'}")
    print(f"Results CSV: {results_file}", flush=True)
    return results
