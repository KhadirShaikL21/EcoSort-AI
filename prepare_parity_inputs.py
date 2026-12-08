
import hashlib
import zipfile
from pathlib import Path

import pandas as pd
from PIL import Image


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

BACKUP = ROOT / "Milestone02_Complete_Backup"

OUTPUT = ROOT / "parity_inputs.zip"

CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

SELECTED_LABELS = [
    "cardboard",
    "glass",
    "plastic"
]

EXPECTED_VALIDATION_SIZE = 383

EXPECTED_HASH = (
    "96d86f65385fbf6bca5f255fe03587b26"
    "dd04fdd026c298780849fe5fefad8c7"
)


# ============================================================
# FILE AND DIRECTORY DISCOVERY
# ============================================================

def locate(name, directory=False):

    matches = sorted(
        path
        for path in BACKUP.rglob(name)
        if "__MACOSX" not in path.parts
        and not any(
            part.startswith("._")
            for part in path.parts
        )
        and (
            path.is_dir()
            if directory
            else path.is_file()
        )
    )

    if len(matches) != 1:

        formatted = "\n".join(
            str(path) for path in matches
        )

        raise RuntimeError(
            f"Expected one valid {name}, "
            f"found {len(matches)}.\n"
            f"{formatted}"
        )

    print(f"[FOUND] {name}")
    print(f"        {matches[0]}")

    return matches[0]


# ============================================================
# SHA256 CHECKSUM
# ============================================================

def sha256_file(path):

    digest = hashlib.sha256()

    with path.open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# LABEL CONVERSION
# ============================================================

def label_name(value):

    value = str(value).strip().lower()

    if value in CLASSES:
        return value

    try:
        number = float(value)

        if number.is_integer():

            index = int(number)

            if 0 <= index < len(CLASSES):
                return CLASSES[index]

    except (ValueError, OverflowError):
        pass

    raise ValueError(
        f"Unknown dataset label: {value}"
    )


# ============================================================
# ORIGINAL NOTEBOOK PIXEL HASH
# ============================================================

def calculate_pixel_hash(image_path):

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        width, height = image.size

        pixel_hash = hashlib.sha256(
            image.tobytes()
            + str(image.size).encode()
        ).hexdigest()

    return pixel_hash, width, height


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("=" * 70)
    print("ECOSORT AI - PARITY INPUT PREPARATION")
    print("=" * 70)

    # --------------------------------------------------------
    # 1. Verify backup directory
    # --------------------------------------------------------

    if not BACKUP.is_dir():

        raise FileNotFoundError(
            f"Backup directory not found:\n{BACKUP}"
        )

    print("\n[STEP 1] Locating original artifacts\n")

    checkpoint = locate(
        "resnet_layer3_4.pt"
    )

    manifest = locate(
        "split_manifest.csv"
    )

    dataset = locate(
        "dataset-resized",
        directory=True
    )

    # --------------------------------------------------------
    # 2. Verify checkpoint integrity
    # --------------------------------------------------------

    print("\n[STEP 2] Verifying checkpoint integrity\n")

    checkpoint_hash = sha256_file(checkpoint)

    if checkpoint_hash != EXPECTED_HASH:

        raise RuntimeError(
            "Original checkpoint hash mismatch.\n"
            f"Expected: {EXPECTED_HASH}\n"
            f"Actual:   {checkpoint_hash}"
        )

    print("[PASS] Checkpoint SHA256 verified")
    print("SHA256:", checkpoint_hash)

    # --------------------------------------------------------
    # 3. Load original split manifest
    # --------------------------------------------------------

    print("\n[STEP 3] Loading validation partition\n")

    df = pd.read_csv(manifest)

    required_columns = {
        "path",
        "label",
        "width",
        "height",
        "sha",
        "split"
    }

    missing_columns = (
        required_columns - set(df.columns)
    )

    if missing_columns:

        raise RuntimeError(
            f"Missing manifest columns: "
            f"{sorted(missing_columns)}"
        )

    validation = df[
        df["split"]
        .astype(str)
        .str.strip()
        .str.lower()
        == "val"
    ].copy()

    if len(validation) != EXPECTED_VALIDATION_SIZE:

        raise RuntimeError(
            "Unexpected validation partition size.\n"
            f"Expected: {EXPECTED_VALIDATION_SIZE}\n"
            f"Actual: {len(validation)}"
        )

    validation["class_name"] = (
        validation["label"].map(label_name)
    )

    print("[PASS] Original validation partition verified")
    print("Total manifest records:", len(df))
    print("Validation records:", len(validation))

    print("\nValidation class distribution:")

    print(
        validation["class_name"]
        .value_counts()
        .reindex(CLASSES, fill_value=0)
        .to_string()
    )

    # --------------------------------------------------------
    # 4. Select three validation images
    # --------------------------------------------------------

    print("\n[STEP 4] Selecting validation images\n")

    selected = []

    for label in SELECTED_LABELS:

        candidates = validation[
            validation["class_name"] == label
        ].sort_values("path")

        if candidates.empty:

            raise RuntimeError(
                f"No validation images found for {label}"
            )

        # Deterministic selection before inference
        row = candidates.iloc[0]

        filename = Path(
            str(row["path"]).replace("\\", "/")
        ).name

        image_path = (
            dataset / label / filename
        )

        if not image_path.is_file():

            raise FileNotFoundError(
                f"Validation image not found:\n"
                f"{image_path}"
            )

        # Verify original notebook pixel hash

        pixel_hash, width, height = (
            calculate_pixel_hash(image_path)
        )

        expected_pixel_hash = (
            str(row["sha"]).strip().lower()
        )

        if pixel_hash != expected_pixel_hash:

            raise RuntimeError(
                f"Pixel hash mismatch: {filename}\n"
                f"Expected: {expected_pixel_hash}\n"
                f"Actual:   {pixel_hash}"
            )

        # Verify original image dimensions

        if (
            width != int(row["width"])
            or height != int(row["height"])
        ):

            raise RuntimeError(
                f"Image dimensions mismatch: {filename}"
            )

        file_hash = sha256_file(image_path)

        selected.append({
            "label": label,
            "path": image_path,
            "filename": filename,
            "pixel_sha256": pixel_hash,
            "file_sha256": file_hash
        })

        print(f"[PASS] {label.upper()}")
        print(f"       Image: {filename}")
        print(f"       Dimensions: {width} x {height}")
        print(f"       Pixel SHA256: {pixel_hash}")
        print(f"       File SHA256:  {file_hash}")
        print()

    # --------------------------------------------------------
    # 5. Verify selected images
    # --------------------------------------------------------

    if len(selected) != 3:

        raise RuntimeError(
            "Exactly three validation images are required."
        )

    unique_hashes = {
        sample["pixel_sha256"]
        for sample in selected
    }

    if len(unique_hashes) != 3:

        raise RuntimeError(
            "Duplicate validation images detected."
        )

    print("[PASS] Three unique validation images verified")

    # --------------------------------------------------------
    # 6. Create Colab input archive
    # --------------------------------------------------------

    print("\n[STEP 5] Creating parity input archive\n")

    with zipfile.ZipFile(
        OUTPUT,
        mode="w",
        compression=zipfile.ZIP_DEFLATED
    ) as archive:

        archive.write(
            checkpoint,
            "resnet_layer3_4.pt"
        )

        archive.write(
            manifest,
            "split_manifest.csv"
        )

        for sample in selected:

            archive.write(
                sample["path"],
                (
                    f"images/{sample['label']}/"
                    f"{sample['filename']}"
                )
            )

    # --------------------------------------------------------
    # 7. Verify generated ZIP
    # --------------------------------------------------------

    print("[STEP 6] Verifying generated archive\n")

    with zipfile.ZipFile(
        OUTPUT,
        mode="r"
    ) as archive:

        corrupt_file = archive.testzip()

        if corrupt_file is not None:

            raise RuntimeError(
                f"Corrupted archive entry: {corrupt_file}"
            )

        entries = archive.namelist()

        expected_entries = {
            "resnet_layer3_4.pt",
            "split_manifest.csv",
            *(
                f"images/{sample['label']}/"
                f"{sample['filename']}"
                for sample in selected
            )
        }

        if (
            len(entries) != 5
            or set(entries) != expected_entries
        ):

            raise RuntimeError(
                f"Unexpected archive contents: {entries}"
            )

        print("[PASS] Archive integrity verified")

        print("\nArchive contents:")

        for entry in entries:
            print("  -", entry)

    # --------------------------------------------------------
    # 8. Final summary
    # --------------------------------------------------------

    size_mb = (
        OUTPUT.stat().st_size / (1024 ** 2)
    )

    print("\n" + "=" * 70)
    print("PARITY INPUT PREPARATION COMPLETED")
    print("=" * 70)

    print("Original checkpoint integrity : PASSED")
    print("Validation partition integrity: PASSED")
    print("Image pixel integrity         : PASSED")
    print("Image dimensions verification : PASSED")
    print("Archive integrity             : PASSED")
    print("Validation images selected    : 3")
    print("Unique images                 : 3")
    print("Held-out test images          : NOT USED")
    print("Retraining performed          : NO")
    print("macOS metadata folders        : EXCLUDED")

    print(f"\nArchive size: {size_mb:.2f} MB")
    print(f"Archive location:\n{OUTPUT}")

    print("\nNEXT STEP:")
    print("Upload parity_inputs.zip to Google Colab.")

    print("=" * 70)


if __name__ == "__main__":
    main()
