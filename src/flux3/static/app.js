const healthEl = document.getElementById("health");
const form = document.getElementById("form");
const submit = document.getElementById("submit");
const statusEl = document.getElementById("status");
const errorEl = document.getElementById("error");
const resultEl = document.getElementById("result");
const resultImg = document.getElementById("result-img");
const revised = document.getElementById("revised");
const download = document.getElementById("download");
const editFiles = document.getElementById("edit-files");
const sizePreset = document.getElementById("size-preset");
const sizeCustom = document.getElementById("size-custom");
const sizeOmit = document.getElementById("size-omit");
const tabGenerate = document.getElementById("tab-generate");
const tabEdit = document.getElementById("tab-edit");

let mode = "generate";
let resultUrl = null;

function setTab(next) {
  mode = next;
  tabGenerate.classList.toggle("active", mode === "generate");
  tabEdit.classList.toggle("active", mode === "edit");
  editFiles.classList.toggle("hidden", mode !== "edit");
  sizeOmit.disabled = mode !== "edit";
  if (mode === "generate" && sizePreset.value === "") {
    sizePreset.value = "1024x1024";
  }
}

tabGenerate.addEventListener("click", () => setTab("generate"));
tabEdit.addEventListener("click", () => setTab("edit"));
sizePreset.addEventListener("change", () => {
  sizeCustom.classList.toggle("hidden", sizePreset.value !== "custom");
});

function parseLora(raw) {
  return raw.split(",").map((s) => s.trim()).filter(Boolean);
}

function sizeValue() {
  if (sizePreset.value === "custom") return sizeCustom.value.trim();
  return sizePreset.value;
}

async function pollHealth() {
  try {
    const res = await fetch("/health");
    if (res.status === 200) {
      healthEl.textContent = "ok";
      healthEl.className = "pill ok";
    } else {
      healthEl.textContent = "loading";
      healthEl.className = "pill loading";
    }
  } catch {
    healthEl.textContent = "down";
    healthEl.className = "pill down";
  }
}

pollHealth();
setInterval(pollHealth, 5000);

function showError(text) {
  errorEl.hidden = false;
  errorEl.textContent = text;
}

function hideError() {
  errorEl.hidden = true;
  errorEl.textContent = "";
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = document.getElementById("prompt").value.trim();
  if (!prompt) {
    showError("prompt is required");
    return;
  }
  const files = document.getElementById("images").files;
  if (mode === "edit") {
    if (!files.length) {
      showError("at least one image is required");
      return;
    }
    if (files.length > 10) {
      showError("at most 10 images");
      return;
    }
  }
  hideError();
  submit.disabled = true;
  statusEl.hidden = false;
  statusEl.textContent = "waiting for image…";
  const steps = Number(document.getElementById("steps").value);
  const seedRaw = document.getElementById("seed").value;
  const lora = parseLora(document.getElementById("lora").value);
  const size = sizeValue();
  try {
    let res;
    if (mode === "generate") {
      const body = { model: "flux-3-klein", prompt };
      if (size) body.size = size;
      if (steps) body.steps = steps;
      if (seedRaw !== "") body.seed = Number(seedRaw);
      if (lora.length) body.lora = lora;
      res = await fetch("/v1/images/generations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    } else {
      const data = new FormData();
      data.append("prompt", prompt);
      for (const file of files) data.append("image", file);
      if (size) data.append("size", size);
      if (steps) data.append("steps", String(steps));
      if (seedRaw !== "") data.append("seed", seedRaw);
      for (const item of lora) data.append("lora", item);
      res = await fetch("/v1/images/edits", { method: "POST", body: data });
    }
    if (res.status === 503) {
      showError("model is still loading");
      return;
    }
    const json = await res.json().catch(() => null);
    if (!res.ok) {
      const msg = json && json.error && json.error.message ? json.error.message : res.statusText;
      showError(msg);
      return;
    }
    const b64 = json.data[0].b64_json;
    const blob = await (await fetch("data:image/png;base64," + b64)).blob();
    if (resultUrl) URL.revokeObjectURL(resultUrl);
    resultUrl = URL.createObjectURL(blob);
    resultImg.src = resultUrl;
    download.href = resultUrl;
    revised.textContent = json.data[0].revised_prompt || "";
    resultEl.hidden = false;
  } catch (err) {
    showError(String(err));
  } finally {
    submit.disabled = false;
    statusEl.hidden = true;
  }
});
