import * as tf from "@tensorflow/tfjs";
import { createCropSelector, cropBounds } from "./crop.js";
import { decodeGrayscale, hasPngSignature } from "./png.js";
import { createWhiteboard } from "./whiteboard.js";
import "./style.css";

const input = document.querySelector("#image-file");
const preview = document.querySelector("#preview");
const cropStage = document.querySelector("#crop-stage");
const cropControls = document.querySelector("#crop-controls");
const predictCrop = document.querySelector("#predict-crop");
const resetCrop = document.querySelector("#reset-crop");
const placeholder = document.querySelector("#placeholder");
const status = document.querySelector("#status");
const retry = document.querySelector("#retry");
const result = document.querySelector("#result");
const character = document.querySelector("#character");
const characterType = document.querySelector("#character-type");
const scores = document.querySelector("#scores");
const resultSource = document.querySelector("#result-source");
const predictDrawing = document.querySelector("#predict-drawing");
const clearDrawing = document.querySelector("#clear-drawing");

const assetUrl = new URL("./model/", document.baseURI);
const percent = new Intl.NumberFormat("id-ID", {
  style: "percent",
  minimumFractionDigits: 1,
  maximumFractionDigits: 1,
});

let model;
let labels;
let previewUrl;
let loadedImage;
let selectedArea;
let displayedSource;
let modelReady = false;
let busy = false;
let hasDrawing = false;
const whiteboard = createWhiteboard(document.querySelector("#whiteboard"), (hasInk) => {
  hasDrawing = hasInk;
  updateControls(busy);
  if (displayedSource === "drawing" && !busy) {
    result.hidden = true;
    displayedSource = undefined;
    status.textContent = hasInk
      ? "Tulisan berubah. Klik Prediksi tulisan untuk memperbarui hasil."
      : "Papan tulis kosong.";
  }
});
const cropSelector = createCropSelector(cropStage, document.querySelector("#crop-box"), (area) => {
  selectedArea = area;
  updateControls(false);
  result.hidden = true;
  status.textContent = "Area dipilih. Klik Prediksi area untuk melihat hasil.";
});

async function loadModel() {
  retry.hidden = true;
  status.textContent = "Memuat model…";
  try {
    await tf.setBackend("cpu");
    const response = await fetch(new URL("class_names.json", assetUrl));
    if (!response.ok) throw new Error("Gagal memuat label model.");
    labels = await response.json();
    model = await tf.loadLayersModel(new URL("model.json", assetUrl).href);
    if (model.outputs[0].shape.at(-1) !== labels.length) {
      model.dispose();
      throw new Error("Jumlah label tidak cocok dengan keluaran model.");
    }
    modelReady = true;
    updateControls(false);
    status.textContent = "Unggah gambar atau tulis karakter untuk melihat prediksi.";
  } catch (error) {
    console.error(error);
    status.textContent = "Model gagal dimuat.";
    retry.hidden = false;
  }
}

function clearPreview() {
  loadedImage = undefined;
  selectedArea = undefined;
  cropSelector.clear();
  cropStage.hidden = true;
  cropControls.hidden = true;
  placeholder.hidden = false;
  preview.removeAttribute("src");
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = undefined;
}

function readBrowserImage(image) {
  const width = image.naturalWidth;
  const height = image.naturalHeight;
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d", { alpha: false });
  context.fillStyle = "#fff";
  context.fillRect(0, 0, width, height);
  context.drawImage(image, 0, 0);
  const { data } = context.getImageData(0, 0, width, height);
  const pixels = new Float32Array(width * height);
  for (let i = 0; i < pixels.length; i++) {
    const offset = i * 4;
    pixels[i] = (0.299 * data[offset] + 0.587 * data[offset + 1]
      + 0.114 * data[offset + 2]) / 255;
  }
  return { pixels, width, height };
}

function labelType(label) {
  if (/^[0-9]$/.test(label)) return "Angka";
  return label === label.toUpperCase() ? "Huruf kapital" : "Huruf kecil";
}

function showResult(probabilities, source, area) {
  const ranked = Array.from(probabilities, (score, index) => ({
    label: labels[index],
    score,
  })).sort((first, second) => second.score - first.score).slice(0, 3);
  const top = ranked[0];
  character.textContent = top.label;
  characterType.textContent = labelType(top.label);
  scores.replaceChildren(...ranked.map(({ label, score }) => {
    const item = document.createElement("li");
    const row = document.createElement("div");
    row.className = "score";
    const name = document.createElement("span");
    name.textContent = label + " · " + labelType(label);
    const value = document.createElement("span");
    value.className = "score-value";
    value.textContent = percent.format(score);
    row.append(name, value);
    item.append(row);
    return item;
  }));
  displayedSource = source;
  resultSource.textContent = source === "drawing" ? "Dari papan tulis" : "Dari file gambar";
  result.hidden = false;
  status.textContent = source === "drawing"
    ? "Prediksi tulisan selesai."
    : area ? "Prediksi area selesai." : "Prediksi selesai.";
}

function updateControls(isBusy) {
  busy = isBusy;
  input.disabled = busy || !modelReady;
  cropStage.setAttribute("aria-disabled", String(busy));
  predictCrop.disabled = busy || !selectedArea;
  resetCrop.disabled = busy || !selectedArea;
  predictDrawing.disabled = busy || !modelReady || !hasDrawing;
  clearDrawing.disabled = busy || !hasDrawing;
  whiteboard.setDisabled(busy);
}

async function predictImages(images, { area, source = "file" } = {}) {
  result.hidden = true;
  displayedSource = undefined;
  updateControls(true);
  status.textContent = "Memprediksi karakter…";

  try {
    await tf.nextFrame();
    const output = tf.tidy(() => {
      const resizedImages = images.map(({ pixels, width, height }) => {
        let grayscale = tf.tensor3d(pixels, [height, width, 1]);
        if (area) {
          const bounds = cropBounds(area, width, height);
          grayscale = grayscale.slice([bounds.y, bounds.x, 0], [bounds.height, bounds.width, 1]);
        }
        // The half-pixel centers match tf.image.resize in src/data.py.
        return tf.image.resizeBilinear(grayscale, [64, 64], false, true);
      });
      return model.predict(tf.stack(resizedImages)).mean(0);
    });
    try {
      showResult(await output.data(), source, area);
    } finally {
      output.dispose();
    }
  } catch (error) {
    console.error(error);
    status.textContent = "Prediksi gagal. Coba lagi atau pilih gambar lain.";
    if (source === "file") input.value = "";
  } finally {
    updateControls(false);
  }
}

predictDrawing.addEventListener("click", () => {
  const images = whiteboard.read();
  if (images.length) predictImages(images, { source: "drawing" });
});

clearDrawing.addEventListener("click", () => whiteboard.clear());

predictCrop.addEventListener("click", () => predictImages([loadedImage], { area: selectedArea }));
resetCrop.addEventListener("click", () => {
  selectedArea = undefined;
  cropSelector.clear();
  predictImages([loadedImage]);
});

input.addEventListener("change", async () => {
  const file = input.files[0];
  if (!file) return;

  updateControls(true);
  result.hidden = true;
  displayedSource = undefined;
  clearPreview();
  status.textContent = "Membaca gambar…";

  try {
    const isPng = hasPngSignature(await file.slice(0, 8).arrayBuffer());
    const type = isPng ? "image/png" : file.type;
    previewUrl = URL.createObjectURL(file.slice(0, file.size, type));
    preview.src = previewUrl;
    await preview.decode();
    loadedImage = isPng
      ? decodeGrayscale(await file.arrayBuffer())
      : readBrowserImage(preview);
  } catch (error) {
    console.error(error);
    clearPreview();
    status.textContent = "Gambar gagal dibaca. Pilih file gambar yang valid dan didukung browser.";
    input.value = "";
    updateControls(false);
    return;
  }

  cropStage.hidden = false;
  cropControls.hidden = false;
  placeholder.hidden = true;
  await predictImages([loadedImage]);
});

retry.addEventListener("click", loadModel);
loadModel();
