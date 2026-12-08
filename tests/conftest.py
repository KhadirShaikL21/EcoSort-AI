
import io
import os
from pathlib import Path

import pytest
from PIL import Image

from inference import WasteClassifier
from app import create_app


ROOT = Path(__file__).resolve().parents[1]

CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]


@pytest.fixture(scope="session")
def classifier():
    return WasteClassifier(ROOT / "artifacts")


@pytest.fixture(scope="session")
def validation_image():

    filename = "cardboard113.jpg"

    # Explicit external validation image location.
    configured_path = os.environ.get(
        "ECOSORT_VALIDATION_IMAGE"
    )

    if configured_path:
        path = Path(configured_path).expanduser()

        if not path.is_file():
            pytest.fail(
                f"Configured validation image not found: {path}"
            )

        return path

    # Local evidence and original training backup.
    search_roots = [
        ROOT / "milestone03_evidence" / "parity_testing",
        ROOT / "Milestone02_Complete_Backup"
    ]

    for directory in search_roots:

        if not directory.exists():
            continue

        candidates = sorted(
            path for path in directory.rglob(filename)
            if "__MACOSX" not in path.parts
            and not path.name.startswith("._")
            and path.is_file()
        )

        if candidates:
            return candidates[0]

    pytest.skip(
        "Original validation image unavailable. "
        "Set ECOSORT_VALIDATION_IMAGE to the original "
        "TrashNet cardboard113.jpg to run this test."
    )


@pytest.fixture
def client(classifier):

    app = create_app(classifier)

    app.config["TESTING"] = True

    return app.test_client()


def image_bytes(fmt="PNG", mode="RGB"):

    buffer = io.BytesIO()

    Image.new(
        mode,
        (32, 24)
    ).save(
        buffer,
        format=fmt
    )

    return buffer.getvalue()
