
"use strict";

const imageInput = document.getElementById("imageInput");
const uploadForm = document.getElementById("uploadForm");
const dropZone = document.getElementById("dropZone");
const imagePreview = document.getElementById("imagePreview");
const placeholder = document.getElementById("uploadPlaceholder");
const fileInfo = document.getElementById("fileInfo");
const fileName = document.getElementById("fileName");
const removeButton = document.getElementById("removeButton");
const predictButton = document.getElementById("predictButton");
const errorMessage = document.getElementById("errorMessage");

const emptyResult = document.getElementById("emptyResult");
const loadingResult = document.getElementById("loadingResult");
const predictionResult = document.getElementById("predictionResult");

const MAX_FILE_SIZE = 10 * 1024 * 1024;

const ALLOWED_TYPES = [
    "image/jpeg",
    "image/png",
    "image/webp"
];

const CLASS_ORDER = [
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash"
];

let selectedFile = null;
let previewUrl = null;
let busy = false;


function showError(message) {
    errorMessage.textContent = message;
    errorMessage.hidden = false;
}


function clearError() {
    errorMessage.textContent = "";
    errorMessage.hidden = true;
}


function setResultState(state) {
    emptyResult.hidden = state !== "empty";
    loadingResult.hidden = state !== "loading";
    predictionResult.hidden = state !== "result";
}


function releasePreview() {
    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        previewUrl = null;
    }
}


function setBusy(value) {
    busy = value;

    predictButton.disabled = value || !selectedFile;
    removeButton.disabled = value;
    imageInput.disabled = value;

    predictButton.textContent = value
        ? "Analyzing..."
        : "Analyze waste";

    dropZone.setAttribute(
        "aria-disabled",
        String(value)
    );
}


function resetFile() {

    if (busy) return;

    releasePreview();

    selectedFile = null;
    imageInput.value = "";

    imagePreview.removeAttribute("src");
    imagePreview.hidden = true;

    placeholder.hidden = false;
    fileInfo.hidden = true;

    predictButton.disabled = true;

    clearError();
    setResultState("empty");
}


function selectFile(file) {

    if (busy || !file) return;

    resetFile();

    if (!ALLOWED_TYPES.includes(file.type)) {
        showError(
            "Please select a JPEG, PNG or WebP image."
        );
        return;
    }

    if (file.size === 0) {
        showError("The selected file is empty.");
        return;
    }

    if (file.size > MAX_FILE_SIZE) {
        showError("Image must be smaller than 10 MB.");
        return;
    }

    selectedFile = file;

    previewUrl = URL.createObjectURL(file);

    imagePreview.src = previewUrl;
    imagePreview.hidden = false;

    placeholder.hidden = true;
    fileInfo.hidden = false;

    fileName.textContent = file.name;

    predictButton.disabled = false;
}


dropZone.addEventListener("click", () => {
    if (!busy) imageInput.click();
});


dropZone.addEventListener("keydown", event => {

    if (
        event.key === "Enter" ||
        event.key === " "
    ) {
        event.preventDefault();

        if (!busy) imageInput.click();
    }
});


imageInput.addEventListener("change", event => {
    selectFile(event.target.files[0]);
});


removeButton.addEventListener("click", resetFile);


dropZone.addEventListener("dragover", event => {
    event.preventDefault();

    if (!busy) {
        dropZone.classList.add("drag-active");
    }
});


dropZone.addEventListener("dragleave", event => {
    event.preventDefault();
    dropZone.classList.remove("drag-active");
});


dropZone.addEventListener("drop", event => {

    event.preventDefault();

    dropZone.classList.remove("drag-active");

    if (!busy) {
        selectFile(event.dataTransfer.files[0]);
    }
});


imagePreview.addEventListener("error", () => {

    if (selectedFile && !busy) {
        resetFile();
        showError(
            "The selected image could not be displayed."
        );
    }
});


function renderProbabilities(probabilities, prediction) {

    const probabilityList = document.getElementById(
        "probabilityList"
    );

    probabilityList.replaceChildren();

    CLASS_ORDER.forEach(label => {

        const value = Number(probabilities[label]);

        const percentage = Math.max(
            0,
            Math.min(100, value * 100)
        );

        const row = document.createElement("div");
        row.className = "probability-row";

        const labelRow = document.createElement("div");
        labelRow.className = "probability-label";

        const name = document.createElement("span");
        name.textContent = label;

        const score = document.createElement("span");
        score.textContent = percentage.toFixed(2) + "%";

        labelRow.append(name, score);

        const track = document.createElement("div");
        track.className = "probability-track";

        const fill = document.createElement("div");
        fill.className = "probability-fill";

        if (label === prediction) {
            fill.classList.add("highest");
        }

        fill.style.width = percentage + "%";

        track.appendChild(fill);
        row.append(labelRow, track);

        probabilityList.appendChild(row);
    });
}


function renderPrediction(data) {

    const confidence = data.confidence * 100;

    document.getElementById(
        "predictedClass"
    ).textContent = data.prediction;

    document.getElementById(
        "confidenceValue"
    ).textContent = confidence.toFixed(2) + "%";

    document.getElementById(
        "confidenceFill"
    ).style.width = confidence + "%";

    const status = document.getElementById(
        "confidenceStatus"
    );

    status.textContent = data.message;

    status.classList.toggle(
        "warning",
        data.low_confidence
    );

    document.getElementById(
        "inferenceTime"
    ).textContent = data.inference_ms.toFixed(2) + " ms";

    document.getElementById(
        "processingTime"
    ).textContent = data.processing_ms.toFixed(2) + " ms";

    renderProbabilities(
        data.probabilities,
        data.prediction
    );

    setResultState("result");
}


uploadForm.addEventListener("submit", async event => {

    event.preventDefault();

    if (busy || !selectedFile) return;

    clearError();
    setBusy(true);
    setResultState("loading");

    const formData = new FormData();

    formData.append(
        "image",
        selectedFile,
        selectedFile.name
    );

    try {

        const response = await fetch("/api/predict", {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok || !data.success) {
            throw new Error(
                data.error || "Prediction failed."
            );
        }

        renderPrediction(data);

    } catch (error) {

        showError(
            error.message ||
            "Unable to connect to the application."
        );

        setResultState("empty");

    } finally {

        setBusy(false);
    }
});


async function checkSystemStatus() {

    const status = document.getElementById(
        "systemStatus"
    );

    const statusText = document.getElementById(
        "statusText"
    );

    try {

        const response = await fetch("/api/health");

        if (!response.ok) {
            throw new Error("Model unavailable");
        }

        const data = await response.json();

        if (data.status !== "ready") {
            throw new Error("Model unavailable");
        }

        status.classList.add("ready");
        statusText.textContent = "CPU model ready";

    } catch (error) {

        status.classList.add("offline");
        statusText.textContent = "Model unavailable";
    }
}


window.addEventListener("beforeunload", releasePreview);

checkSystemStatus();
