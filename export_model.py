
import json
import shutil
import hashlib
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models


ROOT = Path(__file__).resolve().parent
BACKUP = ROOT / "Milestone02_Complete_Backup"
ARTIFACTS = ROOT / "artifacts"


def calculate_sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()


def main():

    torch.manual_seed(42)

    config_files = list(
        BACKUP.rglob("selected_model.json")
    )

    if len(config_files) != 1:
        raise RuntimeError(
            "Expected exactly one selected_model.json file."
        )

    source_config = config_files[0]

    with source_config.open(encoding="utf-8") as file:
        original_config = json.load(file)

    source_checkpoint = (
        source_config.parent /
        original_config["checkpoint"]
    )

    if not source_checkpoint.is_file():
        raise FileNotFoundError(source_checkpoint)

    classes = original_config["classes"]

    model = models.resnet18(weights=None)

    model.fc = nn.Linear(
        model.fc.in_features,
        len(classes)
    )

    state_dict = torch.load(
        source_checkpoint,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        state_dict,
        strict=True
    )

    model.eval()

    ARTIFACTS.mkdir(
        parents=True,
        exist_ok=True
    )

    target_checkpoint = ARTIFACTS / "model.pt"

    shutil.copy2(
        source_checkpoint,
        target_checkpoint
    )

    source_hash = calculate_sha256(source_checkpoint)
    target_hash = calculate_sha256(target_checkpoint)

    if source_hash != target_hash:
        raise RuntimeError(
            "Exported model checksum mismatch."
        )

    deployment_config = {
        "schema_version": 1,
        "model_name": "EcoSort AI",
        "architecture": "resnet18",
        "checkpoint": "model.pt",
        "source_checkpoint": source_checkpoint.name,
        "checkpoint_sha256": target_hash,
        "classes": classes,
        "num_classes": len(classes),
        "input_size": [224, 224],
        "color_mode": "RGB",
        "interpolation": "bilinear",
        "antialias": True,
        "mean": original_config["mean"],
        "std": original_config["std"],
        "threshold": original_config["threshold"],
        "seed": 42,
        "device": "cpu",
        "pytorch_version": str(torch.__version__)
    }

    config_path = ARTIFACTS / "config.json"

    with config_path.open(
        "w", encoding="utf-8"
    ) as file:
        json.dump(
            deployment_config,
            file,
            indent=4
        )

    print("=" * 60)
    print("MODEL EXPORT COMPLETED")
    print("=" * 60)
    print("Architecture: ResNet-18")
    print("Classes:", classes)
    print("Source:", source_checkpoint.name)
    print("Exported model:", target_checkpoint)
    print("Configuration:", config_path)
    print("SHA256:", target_hash)
    print("Checkpoint integrity: PASS")
    print("Strict model loading: PASS")
    print("Retraining required: No")
    print("=" * 60)


if __name__ == "__main__":
    main()
