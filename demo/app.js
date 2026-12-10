import * as tf from "@tensorflow/tfjs";
import { createCropSelector, cropBounds } from "./crop.js";
import { decodeGrayscale, hasPngSignature } from "./png.js";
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
const cropSelector = createCropSelector(cropStage, document.querySelector("#crop-box"), (area) => {
  selectedArea = area;
  updateCropButtons(false);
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
    input.disabled = false;
    status.textContent = "Pilih gambar untuk melihat prediksi.";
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

function showResult(probabilities, area) {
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
  result.hidden = false;
  status.textContent = area ? "Prediksi area selesai." : "Prediksi selesai.";
}

function updateCropButtons(busy) {
  cropStage.setAttribute("aria-disabled", String(busy));
  predictCrop.disabled = busy || !selectedArea;
  resetCrop.disabled = busy || !selectedArea;
}

async function predictImage(area) {
  result.hidden = true;
  input.disabled = true;
  updateCropButtons(true);
  status.textContent = "Memprediksi karakter…";

  try {
    await tf.nextFrame();
    const { pixels, width, height } = loadedImage;
    const output = tf.tidy(() => {
      let grayscale = tf.tensor3d(pixels, [height, width, 1]);
      if (area) {
        const bounds = cropBounds(area, width, height);
        grayscale = grayscale.slice([bounds.y, bounds.x, 0], [bounds.height, bounds.width, 1]);
      }
      // The half-pixel centers match tf.image.resize in src/data.py.
      const resized = tf.image.resizeBilinear(grayscale, [64, 64], false, true);
      return model.predict(resized.expandDims(0));
    });
    try {
      showResult(await output.data(), area);
    } finally {
      output.dispose();
    }
  } catch (error) {
    console.error(error);
    status.textContent = "Prediksi gagal. Coba lagi atau pilih gambar lain.";
    input.value = "";
  } finally {
    input.disabled = false;
    updateCropButtons(false);
  }
}

predictCrop.addEventListener("click", () => predictImage(selectedArea));
resetCrop.addEventListener("click", () => {
  selectedArea = undefined;
  cropSelector.clear();
  predictImage();
});

input.addEventListener("change", async () => {
  const file = input.files[0];
  if (!file) return;

  input.disabled = true;
  result.hidden = true;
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
    input.disabled = false;
    return;
  }

  cropStage.hidden = false;
  cropControls.hidden = false;
  placeholder.hidden = true;
  await predictImage();
});

retry.addEventListener("click", loadModel);
loadModel();
