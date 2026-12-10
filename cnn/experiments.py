import copy
import csv
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from cnn.train import train


RESULT_FIELDS = [
    "experiment_id", "description", "run_id", "stage", "reuse_from", "parameter_sources",
    "learning_rate", "batch_size", "dropout", "channels", "image_size", "epochs", "seed",
    "train_size", "val_size", "train_device", "inference_device", "best_epoch", "parameter_count",
    "train_accuracy", "val_accuracy", "train_macro_f1", "val_macro_f1", "training_time_s",
    "inference_mean_ms", "inference_p95_ms", "model_size_mb", "model_path", "history_path",
    "confusion_matrix_path", "predictions_path",
]
PARAMETER_FIELDS = ["learning_rate", "batch_size", "dropout", "channels", "image_size", "epochs"]


def make_config(base_config, row):
    config = copy.deepcopy(base_config)
    config["learning_rate"] = float(row["learning_rate"])
    config["batch_size"] = int(row["batch_size"])
    config["dropout"] = float(row["dropout"])
    config["channels"] = [int(c) for c in row["channels"].split("-")]
    config["image_size"] = int(row["image_size"])
    config["epochs"] = int(row["epochs"])
    config["seed"] = int(row["seed"])
    return config


def save_result(results_file, result):
    write_header = not results_file.exists() or results_file.stat().st_size == 0
    with open(results_file, "a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=RESULT_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(result)


def make_combined_row(results, row):
    row = row.copy()
    sources = []
    groups = [
        ("dropout", ["C0", "C3a", "C3b"]),
        ("channels", ["C0", "C4a", "C4b"]),
        ("image_size", ["C0", "C5a", "C5b"]),
    ]
    for parameter, ids in groups:
        winner = max([results[name] for name in ids], key=lambda r: r["val_macro_f1"])
        row[parameter] = winner[parameter]
        sources.append(f"{parameter}:{winner['experiment_id']}")

    # Select learning rate and batch size together from the tested grid.
    winner = max([results[f"C6{letter}"] for letter in "abcdefghi"], key=lambda r: r["val_macro_f1"])
    for parameter in ("learning_rate", "batch_size"):
        row[parameter] = winner[parameter]
    sources.append(f"learning_rate+batch_size:{winner['experiment_id']}")
    row["parameter_sources"] = "; ".join(sources)
    return row


def run_experiments(plan_file="config/cnn_experiments.csv", config_file="config/cnn.yaml"):
    root = Path(__file__).resolve().parents[1]
    with open(root / config_file, encoding="utf-8") as file:
        base_config = yaml.safe_load(file)
    with open(root / plan_file, encoding="utf-8-sig", newline="") as file:
        plan = list(csv.DictReader(file))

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
    best = None
    for number, row in enumerate(plan, start=1):
        experiment_id = row["experiment_id"]
        row["parameter_sources"] = ""
        if row["stage"] == "combined":
            row = make_combined_row(results, row)
        elif row["stage"] == "repeat":
            # Freeze the configuration before either seed repeat is run.
            if best is None:
                best = max(results.values(), key=lambda r: r["val_macro_f1"])
            for parameter in PARAMETER_FIELDS:
                row[parameter] = best[parameter]
            row["parameter_sources"] = f"configuration:{best['experiment_id']}"

        config = make_config(base_config, row)
        source = row["reuse_from"]
        if row["stage"] == "combined":
            for previous in results.values():
                if config == make_config(base_config, previous):
                    source = previous["experiment_id"]
                    break

        print(f"\n[{number}/{len(plan)}] {experiment_id}: {row['description']}", flush=True)
        if source and config == make_config(base_config, results[source]):
            result = results[source].copy()
            result.update(experiment_id=experiment_id, description=row["description"], reuse_from=source)
            print(f"Reusing {source}; no additional training", flush=True)
        else:
            result = train(config, experiment_id, row["description"], result_dir, model_dir)
            result["reuse_from"] = ""

        result.update(run_id=run_id, stage=row["stage"], parameter_sources=row["parameter_sources"])
        save_result(results_file, result)
        results[experiment_id] = result
        print(f"Saved {experiment_id} to the results CSV", flush=True)

    if best is None:
        best = max(results.values(), key=lambda r: r["val_macro_f1"])
    shutil.copyfile(root / best["model_path"], model_dir / "best_model.pt")
    best_config = make_config(base_config, best)
    best_config["selected_experiment"] = best["experiment_id"]
    best_config["selection_val_macro_f1"] = float(best["val_macro_f1"])
    with open(result_dir / "best_config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(best_config, file, sort_keys=False)

    repeats = [r for r in results.values() if r["stage"] == "repeat"]
    if repeats:
        seed_results = [best] + repeats
        summary = {
            "selected_experiment": best["experiment_id"],
            "seeds": ";".join(str(r["seed"]) for r in seed_results),
            "n_seeds": len(seed_results),
        }
        for metric in ("val_accuracy", "val_macro_f1"):
            values = [r[metric] for r in seed_results]
            summary[f"{metric}_mean"] = float(np.mean(values))
            summary[f"{metric}_std"] = float(np.std(values, ddof=1))
        with open(result_dir / "seed_summary.csv", "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(summary))
            writer.writeheader()
            writer.writerow(summary)
        print(f"Seed repeat Macro F1: {summary['val_macro_f1_mean']:.4f} "
              f"+/- {summary['val_macro_f1_std']:.4f}", flush=True)

    print(f"\nSelected experiment: {best['experiment_id']} (seed {best['seed']})", flush=True)
    print(f"Selected validation Macro F1: {best['val_macro_f1']:.4f}", flush=True)
    print(f"Selected model: {model_dir / 'best_model.pt'}", flush=True)
    print(f"Results CSV: {results_file}", flush=True)
    return results
