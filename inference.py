
import io
import json
import time
import hashlib
import warnings
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models, transforms
from torchvision.transforms import InterpolationMode
from PIL import Image, UnidentifiedImageError


ROOT = Path(__file__).resolve().parent

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000

SUPPORTED_FORMATS = {
    "JPEG", "PNG", "WEBP"
}


class InvalidImageError(ValueError):
    """Raised when an uploaded image is invalid."""


class WasteClassifier:

    def __init__(self, artifact_dir=None):

        self.artifact_dir = (
            Path(artifact_dir)
            if artifact_dir is not None
            else ROOT / "artifacts"
        )

        config_path = (
            self.artifact_dir / "config.json"
        )

        with config_path.open(
            encoding="utf-8"
        ) as file:
            self.config = json.load(file)

        self.classes = self.config["classes"]
        self.threshold = float(
            self.config["threshold"]
        )

        self.device = torch.device("cpu")

        if self.config["architecture"] != "resnet18":
            raise ValueError(
                "Unsupported model architecture."
            )

        if len(self.classes) != 6:
            raise ValueError(
                "Expected six waste categories."
            )

        if not 0 <= self.threshold <= 1:
            raise ValueError(
                "Invalid confidence threshold."
            )

        torch.manual_seed(
            self.config["seed"]
        )

        checkpoint_path = (
            self.artifact_dir /
            self.config["checkpoint"]
        )

        self._verify_checkpoint(checkpoint_path)

        self.model = self._load_model(
            checkpoint_path
        )

        self.preprocess = transforms.Compose([
            transforms.Resize(
                tuple(self.config["input_size"]),
                interpolation=InterpolationMode.BILINEAR,
                antialias=self.config["antialias"]
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=self.config["mean"],
                std=self.config["std"]
            )
        ])

    def _verify_checkpoint(self, path):

        digest = hashlib.sha256()

        with path.open("rb") as file:
            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b""
            ):
                digest.update(chunk)

        expected = self.config[
            "checkpoint_sha256"
        ]

        if digest.hexdigest() != expected:
            raise RuntimeError(
                "Model checkpoint integrity check failed."
            )

    def _load_model(self, checkpoint_path):

        model = models.resnet18(weights=None)

        model.fc = nn.Linear(
            model.fc.in_features,
            len(self.classes)
        )

        state_dict = torch.load(
            checkpoint_path,
            map_location=self.device,
            weights_only=True
        )

        model.load_state_dict(
            state_dict,
            strict=True
        )

        model.to(self.device)
        model.eval()

        return model

    @staticmethod
    def decode_image(image_bytes):

        if not image_bytes:
            raise InvalidImageError(
                "Please upload a non-empty image."
            )

        if len(image_bytes) > MAX_FILE_BYTES:
            raise InvalidImageError(
                "Image must be smaller than 10 MB."
            )

        try:
            with warnings.catch_warnings():

                warnings.simplefilter(
                    "error",
                    Image.DecompressionBombWarning
                )

                with Image.open(
                    io.BytesIO(image_bytes)
                ) as image:

                    if image.format not in SUPPORTED_FORMATS:
                        raise InvalidImageError(
                            "Only JPEG, PNG and WebP "
                            "images are supported."
                        )

                    width, height = image.size

                    if width * height > MAX_IMAGE_PIXELS:
                        raise InvalidImageError(
                            "Image resolution is too large."
                        )

                    image.verify()

                with Image.open(
                    io.BytesIO(image_bytes)
                ) as image:

                    return image.convert("RGB")

        except InvalidImageError:
            raise

        except (
            UnidentifiedImageError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
            OSError,
            ValueError,
            SyntaxError
        ) as error:

            raise InvalidImageError(
                "The uploaded file is not a valid "
                "or supported image."
            ) from error

    def predict_bytes(self, image_bytes):

        total_start = time.perf_counter()

        image = self.decode_image(image_bytes)

        tensor = self.preprocess(
            image
        ).unsqueeze(0).to(self.device)

        with torch.inference_mode():

            inference_start = time.perf_counter()

            logits = self.model(tensor)

            probabilities = torch.softmax(
                logits,
                dim=1
            )[0]

            inference_ms = (
                time.perf_counter() -
                inference_start
            ) * 1000

        if tuple(logits.shape) != (
            1, len(self.classes)
        ):
            raise RuntimeError(
                "Unexpected model output shape."
            )

        if not torch.isfinite(
            probabilities
        ).all().item():
            raise RuntimeError(
                "Model produced invalid probabilities."
            )

        predicted_index = int(
            probabilities.argmax().item()
        )

        predicted_class = self.classes[
            predicted_index
        ]

        confidence = float(
            probabilities[predicted_index].item()
        )

        low_confidence = (
            confidence < self.threshold
        )

        distribution = {
            label: float(probability)
            for label, probability in zip(
                self.classes,
                probabilities.tolist()
            )
        }

        total_ms = (
            time.perf_counter() -
            total_start
        ) * 1000

        return {
            "prediction": predicted_class,
            "confidence": confidence,
            "threshold": self.threshold,
            "low_confidence": low_confidence,
            "probabilities": distribution,
            "inference_ms": round(inference_ms, 3),
            "processing_ms": round(total_ms, 3),
            "device": str(self.device),
            "model": "ResNet-18",
            "message": (
                "Low confidence. Manual review is recommended."
                if low_confidence
                else "Prediction exceeds the confidence threshold."
            )
        }

    def predict_file(self, image_path):

        image_path = Path(image_path)

        with image_path.open("rb") as file:
            image_bytes = file.read(
                MAX_FILE_BYTES + 1
            )

        return self.predict_bytes(image_bytes)
