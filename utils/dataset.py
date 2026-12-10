import csv

import numpy as np


def load_split(dataset_dir, csv_path):
    image_paths = []
    labels = []

    # Image paths are relative to the dataset directory; labels are class names.
    with open(csv_path, encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            image_paths.append(dataset_dir / row["relative_path"])
            labels.append(row["category"])

    return image_paths, np.array(labels)
