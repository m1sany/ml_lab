"use strict";

const el = id => document.getElementById(id);
const percent = new Intl.NumberFormat("ru-RU", { style: "percent", maximumFractionDigits: 2 });
const number = new Intl.NumberFormat("ru-RU");
function formatScore(score) {
  if (score > 0 && score < .0001) return "<0,01 %";
  if (score < 1 && score > .9999) return ">99,99 %";
  return percent.format(score);
}
const input = el("file");
const dropZone = el("drop-zone");
const invertToggle = el("invert");
const result = el("result");
const sourceLabel = el("input-source");
const alertBox = el("error");
const samplesContainer = el("samples");
const chooseFile = el("choose-file");
const decodePixels = pixels => Uint8Array.from(atob(pixels), char => char.charCodeAt(0));
let activeFile = null;
let activeInvert = false;
let requestId = 0;

function showError(message = "") {
  alertBox.textContent = message;
  alertBox.hidden = !message;
}

function renderPixels(canvas, pixels, thumbnail = false) {
  const context = canvas.getContext("2d");
  const imageData = context.createImageData(28, 28);
  pixels.forEach((value, index) => {
    const i = index * 4;
    if (thumbnail) {
      imageData.data[i] = 74;
      imageData.data[i + 1] = 36;
      imageData.data[i + 2] = 129;
      imageData.data[i + 3] = value;
    } else {
      imageData.data[i] = value;
      imageData.data[i + 1] = value;
      imageData.data[i + 2] = value;
      imageData.data[i + 3] = 255;
    }
  });
  context.putImageData(imageData, 0, 0);
}

function selectSampleButton(classId) {
  for (const button of samplesContainer.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.classId) === classId));
  }
}

function renderResult({ pixels, ranking: ranked }) {
  renderPixels(el("preview"), decodePixels(pixels));
  el("top-class").textContent = ranked[0].name;
  const items = ranked.map(({ score, name }) => {
    const item = document.createElement("li");
    const label = document.createElement("div");
    const title = document.createElement("span");
    const value = document.createElement("span");
    const track = document.createElement("span");
    const bar = document.createElement("span");
    label.className = "rank-label";
    value.className = "rank-score";
    track.className = "track";
    bar.className = "bar";
    title.textContent = name;
    value.textContent = formatScore(score);
    track.setAttribute("aria-hidden", "true");
    bar.style.width = (score * 100) + "%";
    label.append(title, value);
    track.append(bar);
    item.append(label, track);
    return item;
  });
  el("ranking").replaceChildren(...items);
  el("result-status").textContent = "Предсказание — " + ranked[0].name + ", " + formatScore(ranked[0].score);
}

async function readJson(url, options) {
  const response = await fetch(url, options);
  if (!response.headers.get("content-type")?.includes("application/json")) {
    throw new Error("Сервер не вернул результат. Попробуйте снова.");
  }
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || "Сервер не вернул результат.");
  return payload;
}

async function updatePrediction(url, options, onSuccess) {
  const id = ++requestId;
  result.setAttribute("aria-busy", "true");
  invertToggle.disabled = true;
  showError();
  try {
    const prediction = await readJson(url, options);
    if (id !== requestId) return;
    onSuccess(prediction);
    renderResult(prediction);
  } catch (error) {
    if (id !== requestId) return;
    showError(error instanceof TypeError ? "Нет связи с сервером. Проверьте, запущен ли FastAPI." : error.message);
    if (!el("ranking").childElementCount) el("top-class").textContent = "Результат недоступен";
  } finally {
    if (id === requestId) {
      result.setAttribute("aria-busy", "false");
      invertToggle.checked = activeInvert;
      invertToggle.disabled = activeFile === null;
    }
  }
}

function showSample(sample, name) {
  return updatePrediction("/api/samples/" + sample.id, {}, () => {
    activeFile = null;
    activeInvert = false;
    selectSampleButton(sample.classId);
    sourceLabel.textContent = "Тестовый пример №" + sample.id + " · " + name;
  });
}

function showFile(file, invert = "auto") {
  if (!file || chooseFile.disabled) return;
  if (file.size > 10 * 1024 * 1024) {
    showError("Файл превышает 10 МБ. Выберите изображение меньшего размера.");
    return;
  }
  const body = new FormData();
  body.append("image", file);
  body.append("invert", invert);
  return updatePrediction("/api/predict", { method: "POST", body }, prediction => {
    activeFile = file;
    activeInvert = prediction.invert;
    selectSampleButton(-1);
    sourceLabel.textContent = file.name;
  });
}

chooseFile.addEventListener("click", () => input.click());
input.addEventListener("change", () => {
  const file = input.files[0];
  input.value = "";
  void showFile(file);
});
invertToggle.addEventListener("change", () => {
  void showFile(activeFile, String(invertToggle.checked));
});
dropZone.addEventListener("dragover", event => {
  event.preventDefault();
  dropZone.classList.add("drag-over");
});
dropZone.addEventListener("dragleave", event => {
  if (!dropZone.contains(event.relatedTarget)) dropZone.classList.remove("drag-over");
});
dropZone.addEventListener("drop", event => {
  event.preventDefault();
  dropZone.classList.remove("drag-over");
  void showFile(event.dataTransfer.files[0]);
});

async function init() {
  try {
    const data = await readJson("/api/catalog");
    el("accuracy").textContent = percent.format(data.accuracy);
    el("test-size").textContent = number.format(data.testSize) + " изображений";
    for (const sample of data.samples) {
      const button = document.createElement("button");
      const thumbnail = document.createElement("canvas");
      const label = document.createElement("span");
      const name = data.classes[sample.classId];
      button.type = "button";
      button.className = "sample";
      button.dataset.classId = sample.classId;
      button.setAttribute("aria-pressed", "false");
      thumbnail.width = thumbnail.height = 28;
      thumbnail.setAttribute("aria-hidden", "true");
      label.textContent = name;
      renderPixels(thumbnail, decodePixels(sample.pixels), true);
      button.append(thumbnail, label);
      button.addEventListener("click", () => void showSample(sample, name));
      samplesContainer.append(button);
    }
    chooseFile.disabled = false;
    const firstSample = data.samples.find(sample => sample.classId === 7) ?? data.samples[0];
    await showSample(firstSample, data.classes[firstSample.classId]);
  } catch {
    result.setAttribute("aria-busy", "false");
    el("top-class").textContent = "Модель недоступна";
    el("result-status").textContent = "Не удалось загрузить модель.";
    showError("Проверьте, запущен ли FastAPI, и обновите страницу.");
  }
}
void init();
