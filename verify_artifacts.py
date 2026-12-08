
import csv
import json
import hashlib
import zipfile
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
BACKUP = ROOT / "Milestone02_Complete_Backup"

CLASSES = [
    "cardboard", "glass", "metal",
    "paper", "plastic", "trash"
]

REQUIRED_FILES = [
    "scratch_cnn.pt",
    "resnet_head.pt",
    "resnet_layer4.pt",
    "resnet_layer3_4.pt",
    "selected_model.json",
    "split_manifest.csv",
    "validation_comparison.csv",
    "validation_classification_report.csv"
]


def section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    section("1. PROJECT WORKSPACE")

    print("Project:", ROOT)

    if not BACKUP.is_dir():
        raise FileNotFoundError("Backup folder not found.")

    output_dirs = list(BACKUP.rglob("milestone02_outputs"))

    if len(output_dirs) != 1:
        raise RuntimeError(
            f"Expected one output folder, found {len(output_dirs)}"
        )

    output_dir = output_dirs[0]
    print("Output directory:", output_dir)

    section("2. REQUIRED ARTIFACTS")

    missing = []

    for name in REQUIRED_FILES:
        path = output_dir / name

        if path.is_file() and path.stat().st_size > 0:
            size = path.stat().st_size / (1024 ** 2)
            print(f"[FOUND] {name}: {size:.2f} MB")
        else:
            print(f"[MISSING OR EMPTY] {name}")
            missing.append(name)

    section("3. MODEL CHECKPOINT INTEGRITY")

    for path in sorted(output_dir.glob("*.pt")):
        print(f"\nCheckpoint: {path.name}")
        print("SHA256:", sha256_file(path))

        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as archive:
                damaged = archive.testzip()

            print(
                "Archive integrity:",
                "PASS" if damaged is None else f"FAIL: {damaged}"
            )
        else:
            print("Non-ZIP checkpoint format; loading required.")

    section("4. MODEL CONFIGURATION")

    config_path = output_dir / "selected_model.json"

    if config_path.is_file():
        with config_path.open(encoding="utf-8") as file:
            config = json.load(file)

        print(json.dumps(config, indent=4))
    else:
        print("Configuration unavailable.")

    section("5. DATASET SPLIT MANIFEST")

    manifest = output_dir / "split_manifest.csv"

    if manifest.is_file():
        with manifest.open(
            encoding="utf-8-sig", newline=""
        ) as file:
            reader = csv.DictReader(file)
            rows = list(reader)

        print("Columns:", reader.fieldnames)
        print("Total records:", len(rows))

        if rows and "split" in rows[0]:
            counts = Counter(row["split"] for row in rows)

            for split, count in counts.items():
                print(f"{split}: {count}")

        print("\nFirst record:")
        print(rows[0] if rows else "Empty manifest")

    section("6. DATASET VERIFICATION")

    dataset_dirs = [
        path for path in BACKUP.rglob("dataset-resized")
        if path.is_dir()
        and all((path / label).is_dir() for label in CLASSES)
    ]

    if len(dataset_dirs) == 1:
        dataset_dir = dataset_dirs[0]
        print("Dataset directory:", dataset_dir)

        total = 0

        for label in CLASSES:
            images = [
                path for path in (dataset_dir / label).rglob("*")
                if path.is_file()
                and path.suffix.lower() in {
                    ".jpg", ".jpeg", ".png"
                }
                and not path.name.startswith("._")
            ]

            print(f"{label}: {len(images)} images")
            total += len(images)

        print("Total images:", total)
    else:
        print("Dataset directory missing or ambiguous.")

    for archive_path in BACKUP.rglob("dataset-resized.zip"):
        print("\nDataset archive:", archive_path.name)
        print("SHA256:", sha256_file(archive_path))

        with zipfile.ZipFile(archive_path) as archive:
            damaged = archive.testzip()

        print(
            "Archive integrity:",
            "PASS" if damaged is None else f"FAIL: {damaged}"
        )

    section("7. NOTEBOOK VERIFICATION")

    for path in ROOT.glob("*.ipynb"):
        with path.open(encoding="utf-8") as file:
            notebook = json.load(file)

        cells = notebook.get("cells", [])
        code_cells = [
            cell for cell in cells
            if cell.get("cell_type") == "code"
        ]

        errors = [
            output
            for cell in code_cells
            for output in cell.get("outputs", [])
            if output.get("output_type") == "error"
        ]

        print("Notebook:", path.name)
        print("Total cells:", len(cells))
        print("Code cells:", len(code_cells))
        print("Saved execution errors:", len(errors))

    section("8. VALIDATION RESULTS")

    comparison = output_dir / "validation_comparison.csv"

    if comparison.is_file():
        print(comparison.read_text(encoding="utf-8"))

    section("9. VERIFICATION SUMMARY")

    if missing:
        print("Missing or empty artifacts:", missing)
    else:
        print("All required artifact files are present.")

    print("Static inspection completed.")
    print("CPU model loading and inference checks are pending.")


if __name__ == "__main__":
    main()
