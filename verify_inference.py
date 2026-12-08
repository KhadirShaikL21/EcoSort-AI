
import csv
import json
import time
import hashlib
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
BACKUP = ROOT / "Milestone02_Complete_Backup"

SEED = 42
DEVICE = torch.device("cpu")

torch.manual_seed(SEED)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def section(title):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)


def calculate_image_hash(image_path):
    """
    Calculate the exact image hash using the same method
    as the original Milestone 02 notebook.

    The hash includes decoded RGB pixels and image dimensions.
    """

    with Image.open(image_path) as image:
        image = image.convert("RGB")

        return hashlib.sha256(
            image.tobytes() + str(image.size).encode()
        ).hexdigest()


# ============================================================
# MAIN VERIFICATION
# ============================================================

def main():

    # --------------------------------------------------------
    # 1. MODEL CONFIGURATION
    # --------------------------------------------------------

    section("1. MODEL CONFIGURATION")

    if not BACKUP.is_dir():
        raise FileNotFoundError(
            f"Backup directory not found: {BACKUP}"
        )

    config_files = list(
        BACKUP.rglob("selected_model.json")
    )

    if len(config_files) != 1:
        raise RuntimeError(
            f"Expected one model configuration file, "
            f"found {len(config_files)}."
        )

    config_path = config_files[0]
    output_dir = config_path.parent

    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)

    classes = config["classes"]
    threshold = float(config["threshold"])
    checkpoint_path = output_dir / config["checkpoint"]

    expected_classes = [
        "cardboard",
        "glass",
        "metal",
        "paper",
        "plastic",
        "trash"
    ]

    if classes != expected_classes:
        raise ValueError(
            "Model class ordering does not match "
            "the original configuration."
        )

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Invalid confidence threshold.")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    print("Device:", DEVICE)
    print("PyTorch version:", torch.__version__)
    print("Random seed:", SEED)
    print("Classes:", classes)
    print("Number of classes:", len(classes))
    print("Confidence threshold:", threshold)
    print("Checkpoint:", checkpoint_path.name)

    print(
        f"Checkpoint size: "
        f"{checkpoint_path.stat().st_size / (1024 ** 2):.2f} MB"
    )

    # --------------------------------------------------------
    # 2. MODEL RECONSTRUCTION
    # --------------------------------------------------------

    section("2. MODEL RECONSTRUCTION")

    # Reconstruct ResNet-18 without downloading weights.
    model = models.resnet18(weights=None)

    # Replace the original classification layer.
    model.fc = nn.Linear(
        model.fc.in_features,
        len(classes)
    )

    # Load the previously trained Milestone 02 checkpoint.
    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    # Strict loading verifies architecture compatibility.
    model.load_state_dict(
        checkpoint,
        strict=True
    )

    model.to(DEVICE)

    # Disable training-specific behaviour.
    model.eval()

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Model weights loaded successfully.")
    print("Architecture: ResNet-18")
    print("Output classes:", model.fc.out_features)
    print("Evaluation mode:", not model.training)
    print("Total parameters:", total_parameters)

    # --------------------------------------------------------
    # 3. IMAGE PREPROCESSING
    # --------------------------------------------------------

    section("3. IMAGE PREPROCESSING")

    # Identical to the deterministic evaluation transforms
    # used in the original Milestone 02 notebook.
    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=config["mean"],
            std=config["std"]
        )
    ])

    print("Input size: 224 x 224")
    print("Colour format: RGB")
    print("Mean:", config["mean"])
    print("Standard deviation:", config["std"])
    print("Random augmentation: Disabled")

    # --------------------------------------------------------
    # 4. SELECT VALIDATION IMAGE
    # --------------------------------------------------------

    section("4. SELECT VALIDATION IMAGE")

    manifest_path = output_dir / "split_manifest.csv"

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Split manifest not found: {manifest_path}"
        )

    with manifest_path.open(
        encoding="utf-8-sig",
        newline=""
    ) as file:
        records = list(csv.DictReader(file))

    # Only use validation images for this verification.
    # The reserved test partition remains unevaluated.
    validation_records = [
        row for row in records
        if row["split"] == "val"
    ]

    if not validation_records:
        raise RuntimeError(
            "No validation images found in the manifest."
        )

    print(
        "Available validation images:",
        len(validation_records)
    )

    # Deterministically select the first validation image.
    record = validation_records[0]

    backup_root = output_dir.parent
    image_path = backup_root / record["path"]

    if not image_path.is_file():
        raise FileNotFoundError(
            f"Validation image not found: {image_path}"
        )

    expected_class = classes[int(record["label"])]

    print("Image:", image_path.name)
    print("Image path:", image_path)
    print("Partition:", record["split"])
    print("Actual category:", expected_class)

    # --------------------------------------------------------
    # 5. IMAGE INTEGRITY VERIFICATION
    # --------------------------------------------------------

    section("5. IMAGE INTEGRITY VERIFICATION")

    # Corrected hashing method from Milestone 02.
    image_hash = calculate_image_hash(image_path)

    expected_hash = record["sha"]

    print("Expected SHA256:", expected_hash)
    print("Computed SHA256:", image_hash)

    if image_hash != expected_hash:
        raise AssertionError(
            "Image checksum does not match the manifest. "
            "Check the dataset and image decoding environment."
        )

    with Image.open(image_path) as image:

        original_width, original_height = image.size

        if (
            original_width != int(record["width"])
            or original_height != int(record["height"])
        ):
            raise AssertionError(
                "Image dimensions do not match the manifest."
            )

    print("Image checksum: PASS")
    print(
        f"Original dimensions: "
        f"{original_width} x {original_height}"
    )
    print("Image dimensions: PASS")

    # --------------------------------------------------------
    # 6. PREPARE INPUT TENSOR
    # --------------------------------------------------------

    section("6. PREPARE INPUT TENSOR")

    with Image.open(image_path) as image:

        image = image.convert("RGB")

        input_tensor = preprocess(
            image
        ).unsqueeze(0).to(DEVICE)

    expected_shape = (1, 3, 224, 224)

    if tuple(input_tensor.shape) != expected_shape:
        raise AssertionError(
            f"Unexpected tensor shape: "
            f"{tuple(input_tensor.shape)}"
        )

    if not torch.isfinite(input_tensor).all().item():
        raise AssertionError(
            "Input tensor contains invalid values."
        )

    print("Input tensor shape:", tuple(input_tensor.shape))
    print("Tensor data type:", input_tensor.dtype)
    print("Tensor device:", input_tensor.device)
    print("Input tensor verification: PASS")

    # --------------------------------------------------------
    # 7. CPU INFERENCE
    # --------------------------------------------------------

    section("7. CPU INFERENCE")

    with torch.inference_mode():

        start_time = time.perf_counter()

        logits = model(input_tensor)

        probabilities = torch.softmax(
            logits,
            dim=1
        )[0]

        elapsed_ms = (
            time.perf_counter() - start_time
        ) * 1000

    if tuple(logits.shape) != (1, len(classes)):
        raise AssertionError(
            "Unexpected model output dimensions."
        )

    if not torch.isfinite(probabilities).all().item():
        raise AssertionError(
            "Model produced invalid probabilities."
        )

    probability_sum = probabilities.sum().item()

    if abs(probability_sum - 1.0) >= 1e-6:
        raise AssertionError(
            "Class probabilities do not sum to one."
        )

    predicted_index = probabilities.argmax().item()

    predicted_class = classes[predicted_index]

    confidence = probabilities[predicted_index].item()

    correct_prediction = (
        predicted_class == expected_class
    )

    confidence_accepted = (
        confidence >= threshold
    )

    print("CPU inference: PASS")
    print("Model output shape:", tuple(logits.shape))
    print("Valid class probabilities:", len(probabilities))

    # --------------------------------------------------------
    # 8. PREDICTION RESULTS
    # --------------------------------------------------------

    section("8. PREDICTION RESULTS")

    print("Image:", image_path.name)
    print("Actual category:", expected_class)
    print("Predicted category:", predicted_class)
    print(f"Confidence: {confidence * 100:.4f}%")
    print("Correct prediction:", correct_prediction)

    print(
        "Confidence status:",
        "Accepted"
        if confidence_accepted
        else "Low confidence - manual review recommended"
    )

    print("\nClass probabilities:")
    print("-" * 45)

    for label, probability in zip(
        classes,
        probabilities.tolist()
    ):
        print(
            f"{label:12s}: "
            f"{probability:.8f} "
            f"({probability * 100:.4f}%)"
        )

    print("-" * 45)

    print(
        f"Probability sum: "
        f"{probability_sum:.8f}"
    )

    print(
        f"First CPU inference latency: "
        f"{elapsed_ms:.2f} ms"
    )

    # --------------------------------------------------------
    # 9. SAVE VERIFICATION EVIDENCE
    # --------------------------------------------------------

    section("9. SAVE VERIFICATION EVIDENCE")

    evidence_dir = ROOT / "milestone03_evidence"

    evidence_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    evidence = {
        "architecture": "ResNet-18",
        "checkpoint": checkpoint_path.name,
        "device": str(DEVICE),
        "pytorch_version": torch.__version__,
        "seed": SEED,
        "total_parameters": total_parameters,
        "classes": classes,
        "input_size": [224, 224],
        "normalization_mean": config["mean"],
        "normalization_std": config["std"],
        "image": image_path.name,
        "partition": record["split"],
        "image_sha256": image_hash,
        "image_checksum_passed": True,
        "actual_category": expected_class,
        "predicted_category": predicted_class,
        "correct_prediction": correct_prediction,
        "confidence": confidence,
        "confidence_percentage": confidence * 100,
        "confidence_threshold": threshold,
        "confidence_accepted": confidence_accepted,
        "probabilities": {
            label: probability
            for label, probability in zip(
                classes,
                probabilities.tolist()
            )
        },
        "probability_sum": probability_sum,
        "first_cpu_inference_ms": elapsed_ms,
        "test_partition_evaluated": False
    }

    evidence_path = (
        evidence_dir / "standalone_inference.json"
    )

    with evidence_path.open(
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            evidence,
            file,
            indent=4
        )

    print("Verification evidence saved:")
    print(evidence_path)

    # --------------------------------------------------------
    # 10. FINAL VERIFICATION SUMMARY
    # --------------------------------------------------------

    section("10. VERIFICATION SUMMARY")

    checks = [
        "Model configuration",
        "Model architecture compatibility",
        "Strict checkpoint loading",
        "Evaluation mode",
        "Original preprocessing configuration",
        "Validation image checksum",
        "Original image dimensions",
        "Input tensor dimensions",
        "CPU inference",
        "Six valid class probabilities",
        "Probability normalization",
        "No pretrained weight download",
        "Test partition not evaluated",
        "Verification evidence saved"
    ]

    for check in checks:
        print(f"[PASS] {check}")

    print("\n" + "=" * 65)
    print("STANDALONE INFERENCE VERIFICATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
