import argparse
import csv
import hashlib
from pathlib import Path
from zipfile import ZipFile


def prepare_data(archive_path):
    root = Path(__file__).resolve().parents[1]
    dataset = root / "data" / "washington_rgbd_7"
    count = 0
    with ZipFile(archive_path) as archive:
        for split in ("train", "val"):
            manifest = root / "data" / "splits" / f"{split}.csv"
            with manifest.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    target = dataset / row["relative_path"]
                    if not target.resolve().is_relative_to(dataset.resolve()):
                        raise ValueError(f"Image path is outside the dataset: {target}")
                    # Verify each crop against the manifest before saving it.
                    try:
                        data = archive.read(row["archive_member"])
                    except KeyError as error:
                        raise ValueError(f"Official archive is missing {row['archive_member']}") from error
                    if hashlib.sha256(data).hexdigest() != row["sha256"]:
                        raise ValueError(f"Image checksum mismatch: {row['archive_member']}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(data)
                    count += 1
    print(f"Prepared {count} RGB crops in {dataset.relative_to(root)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract the required RGB crops from the official dataset ZIP.")
    parser.add_argument("archive", type=Path, help="Path to rgbd-dataset_eval.zip")
    args = parser.parse_args()
    prepare_data(args.archive)
