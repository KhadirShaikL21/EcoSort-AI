
import csv
import hashlib
import io
import json
import math

from pathlib import Path
from app import create_app


ROOT = Path(__file__).resolve().parent

EVIDENCE = (
    ROOT / "milestone03_evidence" / "parity_testing"
)

REFERENCE = EVIDENCE / "parity_reference"

CLASSES = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
]

TOLERANCE = 0.0001

EXPECTED_HASH = (
    "96d86f65385fbf6bca5f255fe03587b26"
    "dd04fdd026c298780849fe5fefad8c7"
)


def sha256_file(path):

    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def save_csv(path, rows):

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)


def main():

    print("=" * 70)
    print("ECOSORT AI - NOTEBOOK/APPLICATION PARITY")
    print("=" * 70)

    # 1. Load notebook reference

    reference = json.loads(
        (REFERENCE / "parity_reference.json")
        .read_text(encoding="utf-8")
    )

    config = json.loads(
        (ROOT / "artifacts" / "config.json")
        .read_text(encoding="utf-8")
    )

    assert reference["classes"] == CLASSES
    assert config["classes"] == CLASSES

    assert (
        reference["threshold"]
        == config["threshold"]
        == 0.70
    )

    assert reference["model"] == "resnet_layer3_4"

    samples = reference["samples"]

    assert len(samples) == 3
    assert reference["number_of_images"] == 3

    assert len({
        sample["sha256"]
        for sample in samples
    }) == 3

    # 2. Verify checkpoint integrity

    model_path = (
        ROOT / "artifacts" / config["checkpoint"]
    )

    checkpoint_hash = sha256_file(model_path)

    assert (
        checkpoint_hash
        == reference["checkpoint_sha256"]
        == config["checkpoint_sha256"]
        == EXPECTED_HASH
    ), "Checkpoint integrity mismatch"

    print("[PASS] Checkpoint integrity")
    print("[PASS] Class configuration")
    print("[PASS] Confidence threshold")
    print("[PASS] Three unique reference images")

    # 3. Initialise actual Flask application

    app = create_app()
    app.config["TESTING"] = True

    client = app.test_client()

    probability_rows = []
    image_results = []

    # 4. Compare notebook and application

    for sample in samples:

        assert sample["split"] == "val"

        image_path = (
            REFERENCE
            / "images"
            / sample["filename"]
        )

        assert image_path.is_file(), (
            f"Image not found: {image_path}"
        )

        assert (
            sha256_file(image_path)
            == sample["sha256"]
        ), "Image integrity mismatch"

        response = client.post(
            "/api/predict",
            data={
                "image": (
                    io.BytesIO(
                        image_path.read_bytes()
                    ),
                    image_path.name
                )
            },
            content_type="multipart/form-data"
        )

        assert response.status_code == 200, (
            response.get_data(as_text=True)
        )

        result = response.get_json()

        assert result["success"] is True

        notebook_probs = sample["probabilities"]
        app_probs = result["probabilities"]

        assert set(notebook_probs) == set(CLASSES)
        assert set(app_probs) == set(CLASSES)

        for distribution in (
            notebook_probs,
            app_probs
        ):

            assert all(
                math.isfinite(value)
                and 0 <= value <= 1
                for value in distribution.values()
            )

            assert abs(
                sum(distribution.values()) - 1.0
            ) <= 0.00001

        differences = []
        rounded_matches = []

        print("\n" + "-" * 70)
        print("Image:", sample["filename"])
        print("Actual label:", sample["actual_label"])
        print("Notebook prediction:", sample["prediction"])
        print("Application prediction:", result["prediction"])

        print("\nProbability comparison:")

        print(
            f"{'Class':<12}"
            f"{'Notebook':>14}"
            f"{'Application':>14}"
            f"{'Difference':>16}"
        )

        for label in CLASSES:

            notebook_value = float(
                notebook_probs[label]
            )

            app_value = float(
                app_probs[label]
            )

            difference = abs(
                notebook_value - app_value
            )

            rounded_match = (
                f"{notebook_value:.3f}"
                == f"{app_value:.3f}"
            )

            differences.append(difference)
            rounded_matches.append(rounded_match)

            probability_rows.append({
                "image": sample["filename"],
                "class": label,
                "notebook_probability": notebook_value,
                "application_probability": app_value,
                "notebook_3dp": f"{notebook_value:.3f}",
                "application_3dp": f"{app_value:.3f}",
                "absolute_difference": difference,
                "rounded_3dp_match": rounded_match,
                "passed": difference <= TOLERANCE
            })

            print(
                f"{label:<12}"
                f"{notebook_value:>14.8f}"
                f"{app_value:>14.8f}"
                f"{difference:>16.10f}"
            )

        max_difference = max(differences)

        prediction_match = (
            sample["prediction"]
            == result["prediction"]
        )

        decision_match = (
            sample["low_confidence"]
            == result["low_confidence"]
        )

        threshold_match = (
            result["threshold"]
            == reference["threshold"]
        )

        confidence_difference = abs(
            sample["confidence"]
            - result["confidence"]
        )

        passed = (
            prediction_match
            and decision_match
            and threshold_match
            and confidence_difference <= TOLERANCE
            and max_difference <= TOLERANCE
        )

        image_results.append({
            "filename": sample["filename"],
            "actual_label": sample["actual_label"],
            "sha256": sample["sha256"],
            "notebook_prediction": sample["prediction"],
            "application_prediction": result["prediction"],
            "notebook_confidence": sample["confidence"],
            "application_confidence": result["confidence"],
            "confidence_difference": confidence_difference,
            "prediction_match": prediction_match,
            "decision_match": decision_match,
            "threshold_match": threshold_match,
            "max_probability_difference": max_difference,
            "rounded_3dp_match": all(rounded_matches),
            "passed": passed
        })

        print(
            "\nNotebook confidence:",
            f"{sample['confidence']:.8f}"
        )

        print(
            "Application confidence:",
            f"{result['confidence']:.8f}"
        )

        print(
            "Maximum probability difference:",
            f"{max_difference:.10f}"
        )

        print(
            "Image parity result:",
            "PASS" if passed else "FAIL"
        )

    # 5. Calculate final results

    passed_images = sum(
        row["passed"]
        for row in image_results
    )

    passed_probabilities = sum(
        row["passed"]
        for row in probability_rows
    )

    rounded_matches = sum(
        row["rounded_3dp_match"]
        for row in probability_rows
    )

    overall_passed = (
        passed_images == 3
        and passed_probabilities == 18
    )

    summary = {
        "model": reference["model"],
        "checkpoint_sha256": checkpoint_hash,
        "tolerance": TOLERANCE,
        "images_tested": len(image_results),
        "images_passed": passed_images,
        "probabilities_compared": len(probability_rows),
        "probabilities_passed": passed_probabilities,
        "rounded_3dp_matches": rounded_matches,
        "maximum_absolute_difference": max(
            row["absolute_difference"]
            for row in probability_rows
        ),
        "overall_passed": overall_passed,
        "results": image_results
    }

    # 6. Save academic evidence

    EVIDENCE.mkdir(
        parents=True,
        exist_ok=True
    )

    save_csv(
        EVIDENCE / "parity_results.csv",
        probability_rows
    )

    save_csv(
        EVIDENCE / "parity_image_summary.csv",
        image_results
    )

    (EVIDENCE / "parity_summary.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    # 7. Display final report

    print("\n" + "=" * 70)
    print("FINAL PARITY RESULTS")
    print("=" * 70)

    print(f"Images passed: {passed_images}/3")

    print(
        f"Probabilities passed: "
        f"{passed_probabilities}/18"
    )

    print(
        f"Three-decimal matches: "
        f"{rounded_matches}/18"
    )

    print("Probability tolerance:", TOLERANCE)

    print(
        "Maximum absolute difference:",
        f"{summary['maximum_absolute_difference']:.10f}"
    )

    print(
        "Overall result:",
        "PASS" if overall_passed else "FAIL"
    )

    print("Held-out test images: NOT USED")
    print("Retraining performed: NO")

    print("\nEvidence saved to:")
    print(EVIDENCE)

    print("=" * 70)

    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
