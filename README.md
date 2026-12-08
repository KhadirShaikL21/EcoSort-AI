
# EcoSort AI

## AI-Powered Smart Waste Segregation System Using Deep Learning

**University:** University of Roehampton  
**Programme:** MSc Data Science  
**Module:** Applications of Deep Learning  
**Student:** JARAPALA VIJAYRAMNAIK

---

## 1. Project Overview

EcoSort AI is a deep learning-based waste classification
application designed to classify waste images into six
categories:

- Cardboard
- Glass
- Metal
- Paper
- Plastic
- Trash

The system integrates a fine-tuned ResNet-18 model with
a Flask web application, providing local CPU-based
inference, confidence scores, class probabilities and
prediction timing information.

The project demonstrates the practical integration of
deep learning into an interactive waste classification
application.

## 2. Key Features

- Six-category waste classification.
- Transfer learning using ResNet-18.
- Interactive image upload and preview.
- Prediction confidence and probability distribution.
- Low-confidence warning mechanism.
- Local CPU inference without GPU requirements.
- Offline application execution.
- Invalid image and file-size validation.
- SHA-256 model checkpoint integrity verification.
- Automated software testing.
- Notebook-to-application prediction verification.
- CPU performance benchmarking.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.10.11 |
| Deep learning | PyTorch 2.7.1 |
| Computer vision | torchvision 0.22.1 |
| Model architecture | ResNet-18 |
| Backend | Flask 3.1.2 |
| Frontend | HTML, CSS, JavaScript |
| Image processing | Pillow |
| Data analysis | NumPy, pandas |
| Evaluation | scikit-learn |
| Visualisation | Matplotlib |
| Automated testing | pytest 8.4.2 |
| Version control | Git |

## 4. System Architecture

```mermaid
flowchart TD
    A[User Browser] --> B[Image Upload]
    B --> C[Flask Prediction API]
    C --> D[Image Validation]
    D --> E[Image Preprocessing]
    E --> F[ResNet-18 Model]
    G[Local Model Checkpoint] --> F
    F --> H[Softmax Probabilities]
    H --> I[Confidence Assessment]
    I --> J[JSON Response]
    J --> K[Classification Results]
```

The application loads the trained model during startup.
Uploaded images are validated, converted to RGB,
resized, normalised and passed through the model.

The resulting class probabilities are returned to the
browser through the Flask prediction API.

## 5. Dataset

The project uses the TrashNet dataset.

Original dataset size: 2,527 images.

After duplicate processing, 2,504 images were retained.

| Dataset partition | Images |
|---|---:|
| Training | 1,732 |
| Validation | 383 |
| Held-out testing | 389 |
| Total | 2,504 |

The held-out test partition was not used during
Milestone 03 application verification.

Dataset source:

https://github.com/garythung/trashnet

## 6. Model Configuration

| Parameter | Configuration |
|---|---|
| Architecture | ResNet-18 |
| Fine-tuning | Layer 3, Layer 4 and classifier |
| Input dimensions | 224 x 224 |
| Colour format | RGB |
| Output classes | 6 |
| Confidence threshold | 0.70 |
| Random seed | 42 |
| Inference device | CPU |
| Model parameters | 11,179,590 |

ImageNet normalisation is applied consistently during
deployment.

Mean: [0.485, 0.456, 0.406]

Standard deviation: [0.229, 0.224, 0.225]

The deployment checkpoint is verified using SHA-256
before model loading.

## 7. Model Selection Results

Models were compared using validation performance,
with macro F1-score as the selection criterion.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Majority baseline | 23.24% | 6.29% |
| Scratch CNN | 49.61% | 48.56% |
| ResNet-18 head only | 78.33% | 76.56% |
| ResNet-18 Layer 4 | 88.77% | 87.50% |
| ResNet-18 Layers 3 and 4 | 88.77% | 87.79% |

### Selected Model

ResNet-18 with Layer 3, Layer 4 and the classification
head fine-tuned.

- Validation accuracy: 88.77%
- Validation macro F1-score: 87.79%
- Validation balanced accuracy: 88.00%

These results represent validation performance,
not final held-out test performance.

## 8. Project Structure

```text
EcoSort-AI/
|-- artifacts/
|   |-- model.pt
|   |-- config.json
|-- static/
|   |-- css/
|   |-- js/
|-- templates/
|   |-- index.html
|-- tests/
|   |-- conftest.py
|   |-- test_app.py
|   |-- test_inference.py
|   |-- test_parity.py
|-- app.py
|-- inference.py
|-- benchmark.py
|-- export_model.py
|-- prepare_parity_inputs.py
|-- verify_artifacts.py
|-- verify_inference.py
|-- verify_parity.py
|-- Vijay_Milestone02.ipynb
|-- requirements.txt
|-- requirements-lock.txt
|-- .gitignore
|-- README.md
```

The original training dataset, private testing
evidence, virtual environments and training backups
are excluded from the repository.

## 9. Installation

### Prerequisites

- Python 3.10 (64-bit)
- Git
- Internet connection for dependency installation
- Authorised deployment model and configuration files

Open Command Prompt in the downloaded repository.

Create a virtual environment:

```cmd
py -3.10 -m venv .venv
```

Install the required dependencies:

```cmd
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verify dependency compatibility:

```cmd
.venv\Scripts\python.exe -m pip check
```

The requirements-lock.txt file records the package
versions from the original development environment.

## 10. Running the Application

Ensure that artifacts/model.pt and artifacts/config.json
are available.

Start the Flask application:

```cmd
.venv\Scripts\python.exe app.py
```

Open the following address in a web browser:

http://127.0.0.1:5000

### Application Usage

1. Select a supported waste image.
2. Preview the uploaded image.
3. Click Analyze waste.
4. View the predicted waste category.
5. Inspect the prediction confidence.
6. Review all six class probabilities.
7. Review inference and processing times.

Press Ctrl+C in the terminal to stop the application.

## 11. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Application interface |
| GET | /api/health | Model readiness |
| POST | /api/predict | Waste classification |

The prediction endpoint accepts a multipart image
upload using the field name "image".

The response includes the predicted category,
confidence, class probabilities, confidence threshold,
inference time and processing time.

Supported image formats include JPEG, PNG and WebP.

## 12. Automated Software Testing

The original local automated test suite successfully
passed all 25 tests.

Testing covers:

- Application availability.
- Model configuration.
- Valid image uploads.
- Invalid and corrupted images.
- Unsupported image formats.
- File and request size limits.
- Image preprocessing.
- Prediction repeatability.
- Confidence threshold behaviour.
- Local API prediction consistency.

Execute the test suite:

```cmd
.venv\Scripts\python.exe -m pytest -v -rs
```

Five tests require the original TrashNet validation
image cardboard113.jpg.

If the original validation image is unavailable,
these tests are reported as skipped.

To execute the complete suite, provide the original
validation image through:

```cmd
set "ECOSORT_VALIDATION_IMAGE=C:\path\to\cardboard113.jpg"
.venv\Scripts\python.exe -m pytest -v -rs
```

The original image must be obtained from an authorised
source.

## 13. Notebook-Application Parity

Independent notebook predictions were compared
against application predictions using three original
validation images.

| Metric | Result |
|---|---:|
| Reference images | 3 |
| Probability comparisons | 18 |
| Successful comparisons | 18/18 |
| Three-decimal matches | 18/18 |
| Probability tolerance | 0.0001 |
| Maximum absolute difference | 0.0000002384 |
| Overall result | PASS |

The experiment verifies consistency between the
notebook and deployed application.

Prediction consistency does not necessarily imply
classification correctness.

The original parity reference files are required
to reproduce this experiment.

## 14. External Unseen Image Evaluation

An exploratory evaluation was conducted using six
AI-generated images outside the original TrashNet
dataset.

The purpose was to assess application behaviour on
previously unseen visual inputs.

| Expected class | Predicted class | Confidence |
|---|---|---:|
| Cardboard | Cardboard | 99.94% |
| Glass | Glass | 97.28% |
| Metal | Metal | 99.80% |
| Paper | Paper | 94.40% |
| Plastic | Plastic | 99.80% |
| Trash | Metal | 76.51% |

### Evaluation Summary

- Images evaluated: 6
- Correct predictions: 5
- Incorrect predictions: 1
- Observed sample accuracy: 83.33%
- Average confidence: 94.62%

The misclassification illustrates the challenges
associated with mixed-material waste and demonstrates
that high confidence does not guarantee correctness.

This small exploratory experiment does not establish
real-world generalisation performance.

## 15. CPU Performance Benchmark

The application was evaluated using 100 sequential
measured requests following 10 warm-up requests.

The benchmark used three validation images and
local Flask test-client requests.

| Metric | Result |
|---|---:|
| Successful requests | 100/100 |
| Failed requests | 0 |
| First request latency | 126.79 ms |
| Mean API latency | 36.82 ms |
| Median API latency | 35.57 ms |
| Minimum latency | 33.08 ms |
| Maximum latency | 45.96 ms |
| Standard deviation | 3.21 ms |
| P95 latency | 44.14 ms |
| P99 latency | 44.92 ms |
| Sequential throughput | 27.16 requests/sec |

The results demonstrate the feasibility of local
CPU-based waste classification under the tested
conditions.

These measurements do not represent concurrent-user
capacity or production network performance.

The original benchmark inputs are required to
reproduce the recorded benchmark.

## 16. Offline Execution

The application was tested with the network
disconnected.

Successful local predictions demonstrated that the
deployed model can operate without external inference
services or runtime model downloads.

The application does not require Google Colab during
local inference.

## 17. Limitations

- Classification is restricted to six waste categories.
- Mixed-material waste may be misclassified.
- Lighting and background variations may affect results.
- Dataset class imbalance may influence predictions.
- High model confidence does not guarantee correctness.
- Further real-world evaluation is required.
- The Flask development server is intended for local
  academic demonstration rather than production use.

## 18. Future Enhancements

- Expand the training dataset.
- Evaluate additional real-world waste photographs.
- Improve mixed-material classification.
- Investigate confidence calibration.
- Evaluate lightweight model architectures.
- Explore mobile and edge-device deployment.
- Integrate physical waste sorting mechanisms.

## 19. Reproducibility

Reproducibility is supported through:

- Pinned package versions.
- Recorded model configuration.
- Fixed random seed.
- SHA-256 checkpoint verification.
- Consistent image preprocessing.
- Automated software tests.
- Independent notebook-application parity.
- Documented installation commands.

Training and verification utilities may require
separately supplied original training artifacts
and reference images.

## 20. References and Acknowledgements

- TrashNet Dataset:
  https://github.com/garythung/trashnet

- He et al., Deep Residual Learning for Image
  Recognition, CVPR 2016.

- PyTorch:
  https://pytorch.org/

- Flask:
  https://flask.palletsprojects.com/

Third-party datasets, pretrained weights and software
remain subject to their respective distribution terms.

## 21. Academic Purpose

EcoSort AI was developed as an academic deep learning
project for the MSc Data Science programme at the
University of Roehampton.

The system demonstrates image classification and
application deployment. It is not a certified
industrial waste sorting system.
