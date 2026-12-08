
import csv
import io
import json
import math
import os
import platform
import statistics
import time

from datetime import datetime, timezone
from pathlib import Path

import torch
import torchvision

from app import create_app


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

REFERENCE_DIR = (
    ROOT
    / "milestone03_evidence"
    / "parity_testing"
    / "parity_reference"
)

EVIDENCE_DIR = (
    ROOT
    / "milestone03_evidence"
    / "cpu_benchmark"
)

WARMUP_RUNS = 10
BENCHMARK_RUNS = 100


# ============================================================
# STATISTICAL FUNCTIONS
# ============================================================

def percentile(values, percentage):

    ordered = sorted(values)

    position = (
        (len(ordered) - 1)
        * percentage / 100
    )

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    weight = position - lower

    return (
        ordered[lower] * (1 - weight)
        + ordered[upper] * weight
    )


def calculate_statistics(values):

    return {
        "count": len(values),
        "mean_ms": statistics.mean(values),
        "median_ms": statistics.median(values),
        "minimum_ms": min(values),
        "maximum_ms": max(values),
        "standard_deviation_ms": (
            statistics.stdev(values)
            if len(values) > 1
            else 0.0
        ),
        "p95_ms": percentile(values, 95),
        "p99_ms": percentile(values, 99),
        "requests_per_second": (
            1000 / statistics.mean(values)
        )
    }


# ============================================================
# LOAD VERIFIED BENCHMARK IMAGES
# ============================================================

def load_images():

    reference_path = (
        REFERENCE_DIR / "parity_reference.json"
    )

    if not reference_path.is_file():

        raise FileNotFoundError(
            f"Missing reference: {reference_path}"
        )

    reference = json.loads(
        reference_path.read_text(
            encoding="utf-8"
        )
    )

    images = []

    for sample in reference["samples"]:

        assert sample["split"] == "val"

        path = (
            REFERENCE_DIR
            / "images"
            / sample["filename"]
        )

        if not path.is_file():

            raise FileNotFoundError(path)

        import hashlib

        image_bytes = path.read_bytes()

        actual_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()

        assert (
            actual_hash == sample["sha256"]
        ), f"Image integrity mismatch: {path.name}"

        images.append({
            "filename": path.name,
            "actual_label": sample["actual_label"],
            "expected_prediction": sample["prediction"],
            "bytes": image_bytes
        })

    assert len(images) == 3

    return images


# ============================================================
# SINGLE API REQUEST
# ============================================================

def predict(client, sample):

    start = time.perf_counter()

    response = client.post(
        "/api/predict",
        data={
            "image": (
                io.BytesIO(sample["bytes"]),
                sample["filename"]
            )
        },
        content_type="multipart/form-data"
    )

    elapsed_ms = (
        time.perf_counter() - start
    ) * 1000

    if response.status_code != 200:

        raise RuntimeError(
            f"HTTP {response.status_code}: "
            f"{response.get_data(as_text=True)}"
        )

    result = response.get_json()

    if not result["success"]:

        raise RuntimeError(
            f"Prediction failed: {result}"
        )

    assert (
        result["prediction"]
        == sample["expected_prediction"]
    ), "Prediction changed during benchmark"

    return elapsed_ms, result


# ============================================================
# MAIN BENCHMARK
# ============================================================

def main():

    EVIDENCE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 70)
    print("ECOSORT AI - CPU PERFORMANCE BENCHMARK")
    print("=" * 70)

    # 1. Record environment

    environment = {
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "torchvision_version": str(
            torchvision.__version__
        ),
        "torch_threads": torch.get_num_threads(),
        "torch_interop_threads": (
            torch.get_num_interop_threads()
        ),
        "device": "cpu"
    }

    print("\nSYSTEM INFORMATION")

    for key, value in environment.items():
        print(f"{key}: {value}")

    # 2. Load benchmark images

    images = load_images()

    print("\nBENCHMARK IMAGES")

    for image in images:
        print(" -", image["filename"])

    # 3. Measure application initialisation

    print("\nInitialising Flask application...")

    start = time.perf_counter()

    app = create_app()
    app.config["TESTING"] = True

    client = app.test_client()

    initialisation_ms = (
        time.perf_counter() - start
    ) * 1000

    print(
        f"Application factory initialisation: "
        f"{initialisation_ms:.2f} ms"
    )

    # 4. Measure first request

    first_request_ms, first_result = predict(
        client,
        images[0]
    )

    print(
        f"First request latency: "
        f"{first_request_ms:.2f} ms"
    )

    # 5. Warm-up requests

    print(f"\nWARM-UP: {WARMUP_RUNS} requests")

    warmup_times = []

    for index in range(WARMUP_RUNS):

        sample = images[index % len(images)]

        elapsed_ms, _ = predict(
            client,
            sample
        )

        warmup_times.append(elapsed_ms)

        print(
            f"Warm-up {index + 1:02d}: "
            f"{elapsed_ms:.2f} ms"
        )

    # 6. Measured requests

    print(
        f"\nBENCHMARK: "
        f"{BENCHMARK_RUNS} requests"
    )

    rows = []
    raw_responses = []

    for index in range(BENCHMARK_RUNS):

        sample = images[index % len(images)]

        elapsed_ms, result = predict(
            client,
            sample
        )

        rows.append({
            "run": index + 1,
            "filename": sample["filename"],
            "actual_label": sample["actual_label"],
            "prediction": result["prediction"],
            "confidence": result["confidence"],
            "api_latency_ms": elapsed_ms
        })

        raw_responses.append({
            "run": index + 1,
            "response": result
        })

        if (index + 1) % 10 == 0:

            print(
                f"Completed {index + 1:03d}"
                f"/{BENCHMARK_RUNS} requests"
            )

    # 7. Calculate overall statistics

    latencies = [
        row["api_latency_ms"]
        for row in rows
    ]

    overall = calculate_statistics(
        latencies
    )

    per_image = {}

    for sample in images:

        filename = sample["filename"]

        values = [
            row["api_latency_ms"]
            for row in rows
            if row["filename"] == filename
        ]

        per_image[filename] = (
            calculate_statistics(values)
        )

    # 8. Save CSV evidence

    csv_path = (
        EVIDENCE_DIR
        / "benchmark_results.csv"
    )

    with csv_path.open(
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

    # 9. Save JSON summary

    summary = {
        "model": "resnet_layer3_4",
        "environment": environment,
        "method": (
            "Sequential Flask test-client requests"
        ),
        "timing_method": "time.perf_counter",
        "input_split": "validation",
        "number_of_images": len(images),
        "warmup_runs": WARMUP_RUNS,
        "measured_runs": BENCHMARK_RUNS,
        "successful_measured_requests": len(rows),
        "application_initialisation_ms": (
            initialisation_ms
        ),
        "first_request_ms": first_request_ms,
        "warmup_statistics": (
            calculate_statistics(warmup_times)
        ),
        "api_latency_statistics": overall,
        "per_image_statistics": per_image,
        "held_out_test_used": False,
        "retraining_performed": False
    }

    summary_path = (
        EVIDENCE_DIR
        / "benchmark_summary.json"
    )

    summary_path.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8"
    )

    # Preserve original API timing fields

    (
        EVIDENCE_DIR / "benchmark_api_responses.json"
    ).write_text(
        json.dumps(raw_responses, indent=4),
        encoding="utf-8"
    )

    # 10. Generate performance chart

    try:

        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(
            figsize=(11, 5)
        )

        ax.plot(
            range(1, BENCHMARK_RUNS + 1),
            latencies,
            linewidth=1.2,
            label="API request latency"
        )

        ax.axhline(
            overall["mean_ms"],
            linestyle="--",
            label="Mean latency"
        )

        ax.axhline(
            overall["p95_ms"],
            linestyle=":",
            label="95th percentile"
        )

        ax.set_title(
            "EcoSort AI - CPU Request Latency"
        )

        ax.set_xlabel("Measured request")
        ax.set_ylabel("Latency (ms)")

        ax.grid(alpha=0.25)
        ax.legend()

        fig.tight_layout()

        fig.savefig(
            EVIDENCE_DIR
            / "cpu_latency_chart.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

    except ImportError:

        print(
            "Matplotlib unavailable; "
            "chart generation skipped."
        )

    # 11. Display final results

    print("\n" + "=" * 70)
    print("FINAL CPU BENCHMARK RESULTS")
    print("=" * 70)

    print(f"Device: CPU")

    print(
        f"Successful measured requests: "
        f"{len(rows)}/{BENCHMARK_RUNS}"
    )

    print(f"Warm-up requests: {WARMUP_RUNS}")

    print(
        f"First request latency: "
        f"{first_request_ms:.2f} ms"
    )

    print(
        f"Mean API latency: "
        f"{overall['mean_ms']:.2f} ms"
    )

    print(
        f"Median API latency: "
        f"{overall['median_ms']:.2f} ms"
    )

    print(
        f"Minimum API latency: "
        f"{overall['minimum_ms']:.2f} ms"
    )

    print(
        f"Maximum API latency: "
        f"{overall['maximum_ms']:.2f} ms"
    )

    print(
        f"Standard deviation: "
        f"{overall['standard_deviation_ms']:.2f} ms"
    )

    print(
        f"P95 latency: "
        f"{overall['p95_ms']:.2f} ms"
    )

    print(
        f"P99 latency: "
        f"{overall['p99_ms']:.2f} ms"
    )

    print(
        f"Sequential requests per second: "
        f"{overall['requests_per_second']:.2f}"
    )

    print("\nHeld-out test partition: NOT USED")
    print("Retraining performed: NO")

    print("\nEvidence saved to:")
    print(EVIDENCE_DIR)

    print("=" * 70)
    print("CPU BENCHMARK COMPLETED")
    print("=" * 70)


if __name__ == "__main__":
    main()
