const healthEl = document.getElementById("health");
const stackEl = document.getElementById("stack");
const loadedStackEl = document.getElementById("loaded-stack");
const dropHint = document.getElementById("drop-hint");
const negativeWrap = document.getElementById("negative-wrap");
const negativeEl = document.getElementById("negative");
const strengthWrap = document.getElementById("strength-wrap");
const strengthEl = document.getElementById("strength");
const framesWrap = document.getElementById("frames-wrap");
const framesEl = document.getElementById("frames");
const videoLoraWrap = document.getElementById("video-lora-wrap");
const videoLoraEl = document.getElementById("video-lora");
const videoLoraStrengthWrap = document.getElementById("video-lora-strength-wrap");
const videoLoraStrengthEl = document.getElementById("video-lora-strength");
const form = document.getElementById("form");
const submit = document.getElementById("submit");
const statusEl = document.getElementById("status");
const errorEl = document.getElementById("error");
const resultEl = document.getElementById("result");
const resultImg = document.getElementById("result-img");
const resultVideo = document.getElementById("result-video");
const videoDialog = document.getElementById("video-dialog");
const revised = document.getElementById("revised");
const downloadJpeg = document.getElementById("download-jpeg");
const downloadPng = document.getElementById("download-png");
const downloadMp4 = document.getElementById("download-mp4");
const refinerEl = document.getElementById("refiner");
const refinerStepsEl = document.getElementById("refiner-steps");
const extendRefinerSteps = document.getElementById("extend-refiner-steps");
const extendVideo = document.getElementById("extend-video");
const reextendVideo = document.getElementById("reextend-video");
let extensionParent = "";
let extensionPhotos = [];
let excludedExtensionReferences = new Set();
function holdToRemoveReference(button, remove) {
  let timer;
  const cancel = () => { clearTimeout(timer); timer = null; button.classList.remove('holding'); };
  const start = () => {
    if (timer) return;
    button.classList.add('holding');
    timer = setTimeout(() => { cancel(); if (button.isConnected) remove(); }, 1000);
  };
  button.addEventListener('pointerdown', event => { if (event.button === 0) start(); });
  ['pointerup', 'pointerleave', 'pointercancel', 'blur'].forEach(name => button.addEventListener(name, cancel));
  button.addEventListener('keydown', event => {
    if (['Enter', ' '].includes(event.key)) { event.preventDefault(); if (!event.repeat) start(); }
  });
  button.addEventListener('keyup', cancel);
  button.addEventListener('click', event => event.preventDefault());
}
let extensionPreviewVersion = 0;
async function previewExtensionReferences() {
  const version = ++extensionPreviewVersion;
  const target = document.getElementById('extend-all-photos');
  target.textContent = 'Loading numbered references…';
  if (!extensionParent) return;
  const form = new FormData();
  form.append('prompt', 'Reference preview');
  form.append('excluded_references', JSON.stringify([...excludedExtensionReferences]));
  extensionPhotos.forEach(file => form.append('ref_image', file, file.name));
  try {
    const response = await fetch(`/v1/jobs/${extensionParent}/extend/references`, {method: 'POST', body: form});
    const result = await response.json();
    if (!response.ok) throw new Error(result.error?.message || response.statusText);
    if (version !== extensionPreviewVersion) return;
    target.replaceChildren();
    for (const item of result.data) {
      const figure = document.createElement('figure');
      const image = document.createElement('img');
      image.src = item.thumbnail; image.alt = `Image ${item.number}`;
      const caption = document.createElement('figcaption');
      caption.textContent = `Image ${item.number} · ${item.origin.kind}`;
      const remove = document.createElement('button');
      remove.type = 'button'; remove.textContent = '×'; remove.className = 'extension-reference-remove';
      remove.title = `Hold 1 second to exclude Image ${item.number}`;
      remove.setAttribute('aria-label', remove.title);
      holdToRemoveReference(remove, () => {
        excludedExtensionReferences.add(item.origin.sha256);
        previewExtensionReferences();
      });
      figure.append(image, caption, remove); target.append(figure);
    }
    if (!result.data.length) target.textContent = 'No still-image references. Continuity uses the video tail.';
  } catch (error) {
    if (version === extensionPreviewVersion) target.textContent = error.message;
  }
}
const extensionPhotoInput = document.getElementById('extend-photos');
const extensionPhotoDrop = document.getElementById('extend-photo-drop');
const extensionPhotoList = document.getElementById('extend-photo-list');
function renderExtensionPhotos() {
  previewExtensionReferences();
  extensionPhotoList.replaceChildren();
  extensionPhotos.forEach((file, index) => {
    const row = document.createElement('div');
    const remove = document.createElement('button');
    remove.type = 'button'; remove.textContent = '×';
    remove.setAttribute('aria-label', `Remove ${file.name}`);
    remove.title = 'Hold 1 second to remove';
    remove.className = 'extension-reference-remove';
    holdToRemoveReference(remove, () => { extensionPhotos.splice(index, 1); renderExtensionPhotos(); });
    row.append(document.createTextNode(`${index + 1}. ${file.name} `), remove);
    extensionPhotoList.append(row);
  });
}
function addExtensionPhotos(files) {
  const next = [...extensionPhotos, ...files];
  if (next.length > 9) return showError('Attach at most nine reference photos.');
  if (next.some(f => !['image/png', 'image/jpeg', 'image/webp'].includes(f.type))) return showError('Use PNG, JPEG or WebP reference photos.');
  if (next.some(f => f.size > 8000000) || next.reduce((sum, f) => sum + f.size, 0) > 24000000) return showError('References must be at most 8 MB each and 24 MB total.');
  extensionPhotos = next; renderExtensionPhotos();
}
extensionPhotoDrop.onclick = () => extensionPhotoInput.click();
extensionPhotoDrop.onkeydown = event => {
  if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); extensionPhotoInput.click(); }
};
extensionPhotoInput.onchange = () => { addExtensionPhotos([...extensionPhotoInput.files]); extensionPhotoInput.value = ''; };
extensionPhotoDrop.ondragover = event => { event.preventDefault(); event.stopPropagation(); };
extensionPhotoDrop.ondrop = event => { event.preventDefault(); event.stopPropagation(); addExtensionPhotos([...event.dataTransfer.files]); };
const extendDialog = document.getElementById("extend-dialog");
const extendForm = document.getElementById("extend-form");
const extendParentPrompt = document.getElementById("extend-parent-prompt");
const extendInstruction = document.getElementById("extend-instruction");
const extendFrames = document.getElementById("extend-frames");
const extendTiming = document.getElementById("extend-timing");
let extendPrompt = "";

function updateExtendTiming() {
  const frames = Number(extendFrames.value);
  const overlap = 22;
  if (!Number.isInteger(frames) || frames < 39) {
    extendTiming.textContent = "Choose an H3-aligned length of 39 frames or more.";
    return;
  }
  const aligned = 5 + 17 * Math.ceil((frames - 5) / 17);
  const total = aligned / 24;
  const added = (aligned - overlap) / 24;
  extendTiming.textContent = `${aligned} frames · ${total.toFixed(2)} s total · ${added.toFixed(2)} s net added (22-frame overlap)`;
}

extendFrames.addEventListener("input", updateExtendTiming);
extendVideo.addEventListener("click", (event) => {
  event.preventDefault();
  const parent = extendVideo.dataset.parent;
  if (!parent) return;
  extensionParent = parent;
  excludedExtensionReferences = new Set();
  extensionPhotos = []; renderExtensionPhotos();
  extendParentPrompt.value = extendPrompt;
  extendInstruction.value = "";
  extendFrames.value = extendFrames.defaultValue;
  const tenEros = modelRows.find(row => row.id === "10eros-max-turbo-beta7");
  extendRefinerSteps.value = isComfyVideo() ? refinerStepsEl.value : (tenEros?.form.refiner_steps ?? 1);
  updateExtendTiming();
  if (typeof extendDialog.showModal === "function") extendDialog.showModal();
  extendInstruction.focus();
});
reextendVideo.addEventListener("click", async (event) => {
  event.preventDefault();
  const parent = reextendVideo.dataset.parent;
  if (!parent) return;
  try {
    const res = await fetch(`/v1/jobs/${parent}`);
    const job = await res.json();
    if (!res.ok) throw new Error(job.error?.message || res.statusText);
    extendVideo.click();
    extensionParent = parent;
    previewExtensionReferences();
    extendParentPrompt.value = job.prompt || job.result?.data?.[0]?.revised_prompt || "";
    extendInstruction.value = reextendVideo.dataset.instruction || "";
  } catch (error) { showError(error.message); }
});
extendForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (event.submitter && event.submitter.value !== "extend") {
    extendDialog.close();
    return;
  }
  const parent = extensionParent;
  const prompt = extendInstruction.value.trim();
  if (!parent || !prompt) {
    extendInstruction.setCustomValidity("Describe what happens next.");
    extendInstruction.reportValidity();
    return;
  }
  extendInstruction.setCustomValidity("");
  extendForm.querySelector('[value="extend"]').disabled = true;
  try {
    const requested = Number(extendFrames.value);
    if (!Number.isInteger(requested) || requested < 39 || requested > 362) {
      throw new Error("Length must be a whole number between 39 and 362 frames.");
    }
    // Match generation's upward H3 alignment (39, 56, 73, ...).
    const videoFrames = 5 + 17 * Math.ceil((requested - 5) / 17);
    const body = {prompt, video_frames: videoFrames, include_parent_prompt: false};
    if (isComfyVideo() && refinerEl.value) body.refiner = refinerEl.value;
    body.refiner_steps = Number(extendRefinerSteps.value);
    const form = new FormData();
    form.append('excluded_references', JSON.stringify([...excludedExtensionReferences]));
    Object.entries(body).forEach(([key, value]) => form.append(key, String(value)));
    extensionPhotos.forEach(file => form.append('ref_image', file, file.name));
    const res = await fetch(`/v1/jobs/${parent}/extend`, {method: "POST", body: form});
    const job = await res.json();
    if (!res.ok) throw new Error(job.error?.message || res.statusText);
    extendDialog.close();
    previewPinned = false;
    currentJobId = job.id;
    await pollJobs();
    showPreview(await waitJob(job.id, line => {
      statusEl.hidden = false;
      statusEl.textContent = line;
    }));
  } catch (err) { showError(err.message); }
  finally { extendForm.querySelector('[value="extend"]').disabled = false; }
});
const editFiles = document.getElementById("edit-files");
const sizePresets = document.getElementById("size-presets");
const sizeCustom = document.getElementById("size-custom");
let sizeChoice = "";
const seedPresets = document.getElementById("seed-presets");
const seedEl = document.getElementById("seed");
let seedChoice = "";
const tabGenerate = document.getElementById("tab-generate");
const tabEdit = document.getElementById("tab-edit");
const tabRef2v = document.getElementById("tab-ref2v");
const tabSwap = document.getElementById("tab-swap");
const tabLongtake = document.getElementById("tab-longtake");
const drop = document.getElementById("drop");
const fileInput = document.getElementById("images");
const thumbs = document.getElementById("thumbs");
const captionList = document.getElementById("caption-list");
const captionCache = new WeakMap();
const captionBusy = new WeakSet();
const galleryExpanded = new Set();
const hiddenRecentKey = 'flux3-hidden-recent';
let hiddenRecent;
try { hiddenRecent = new Set(JSON.parse(localStorage.getItem(hiddenRecentKey) || '[]')); }
catch { hiddenRecent = new Set(); }
let recentHold = null;
function recentRemoveButton(jobId) {
  const button = document.createElement('button');
  button.type = 'button';
  button.className = 'recent-remove';
  button.textContent = '×';
  button.title = 'Hold for 2 seconds to remove from Recent';
  button.setAttribute('aria-label', 'Hold for 2 seconds to remove this job from Recent');
  const cancel = () => {
    if (recentHold?.button !== button) return;
    clearTimeout(recentHold.timer); recentHold = null;
    button.classList.remove('holding');
  };
  const start = () => {
    if (recentHold) return;
    button.classList.add('holding');
    recentHold = {button, timer: setTimeout(() => {
      hiddenRecent.add(jobId);
      try { localStorage.setItem(hiddenRecentKey, JSON.stringify([...hiddenRecent])); } catch {}
      galleryExpanded.delete(jobId);
      recentHold = null;
      renderLists(window._jobsCache || []);
    }, 2000)};
  };
  button.addEventListener('click', event => event.stopPropagation());
  button.addEventListener('pointerdown', event => {
    event.stopPropagation();
    if (event.button === 0) start();
  });
  ['pointerup', 'pointerleave', 'pointercancel', 'blur'].forEach(name => button.addEventListener(name, cancel));
  button.addEventListener('keydown', event => {
    if (event.key === ' ' || event.key === 'Enter') {
      event.preventDefault(); event.stopPropagation(); if (!event.repeat) start();
    }
  });
  button.addEventListener('keyup', event => {
    if (event.key === ' ' || event.key === 'Enter') { event.preventDefault(); cancel(); }
  });
  return button;
}
window.addEventListener('blur', () => {
  if (recentHold) { clearTimeout(recentHold.timer); recentHold.button.classList.remove('holding'); recentHold = null; }
});
const captionExpanded = new WeakSet();
const refView = document.getElementById("ref-view");
const refImg = document.getElementById("ref-img");
const refCaption = document.getElementById("ref-caption");
let refUrl = null;
let refFile = null;

function clearRef() {
  if (refUrl) {
    URL.revokeObjectURL(refUrl);
    refUrl = null;
  }
  refFile = null;
  refView.hidden = true;
  refImg.removeAttribute("src");
  refCaption.textContent = "";
}

function formatYamlCaption(text) {
  const keys = "subject|cinematography|lighting|setting|style|text_in_image|unchanged";
  const heading = new RegExp("^(" + keys + "):\\s*\\|?\\s*(.*)$", "i");
  const lines = String(text).replace(/\r\n/g, "\n").trim().split("\n");
  const out = [];
  for (let i = 0; i < lines.length; ) {
    const match = lines[i].trim().match(heading);
    if (match) {
      const rest = (match[2] || "").trim();
      if (out.length && out[out.length - 1] !== "") out.push("");
      out.push(match[1].toLowerCase() + ":");
      if (rest) out.push(rest);
      i += 1;
      while (i < lines.length && lines[i].trim() === "") i += 1;
      continue;
    }
    out.push(lines[i]);
    i += 1;
  }
  return out.join("\n").trim() + "\n";
}

function captionText(file, format) {
  const cached = captionCache.get(file);
  if (!cached) return undefined;
  const text = cached[format];
  if (text === undefined) return undefined;
  return format === "yaml" ? formatYamlCaption(text) : text;
}

function captionEntries(file) {
  const cached = captionCache.get(file);
  if (!cached) return [];
  const keys = Object.keys(cached);
  keys.sort();
  return keys.flatMap((key) => {
    const text = captionText(file, key);
    return text === undefined ? [] : [{ format: key, text }];
  });
}

function setCaptionerFormat(value) {
  if (captionerFormatList.indexOf(value) >= 0) captionerFormat = value;
  else captionerFormat = captionerFormatList[0] || "yaml";
  for (const button of captionerFormats.querySelectorAll("[data-caption-format]")) {
    const active = button.dataset.captionFormat === captionerFormat;
    button.classList.toggle("active", active);
    button.setAttribute("aria-pressed", String(active));
  }
}

function renderCaptionerFormats(names) {
  captionerFormatList = (names || []).filter((name) => name && name !== "default");
  if (!captionerFormatList.length) captionerFormatList = ["yaml"];
  const buttons = captionerFormatList.map((name) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "tab";
    button.dataset.captionFormat = name;
    button.textContent = name;
    return button;
  });
  captionerFormats.replaceChildren(...buttons);
  setCaptionerFormat(captionerFormat);
}

function showRef(file) {
  const text = captionText(file, "default") || captionText(file, captionerFormat);
  if (text === undefined) return;
  if (refUrl) URL.revokeObjectURL(refUrl);
  refFile = file;
  refUrl = URL.createObjectURL(file);
  refImg.src = refUrl;
  refCaption.textContent = text;
  refView.hidden = false;
}
const queueEl = document.getElementById("queue");
const galleryEl = document.getElementById("gallery");
const rail = document.getElementById("rail");
const studioCols = document.getElementById("studio-cols");
const COL_IDS = ["caption","refs","edit","live","recent","queue","logs"];
const DEFAULT_COLS = ["refs","edit","live","recent","queue"];
const COLS_KEY = "flux3.studio.columns.v2";

function loadCols() {
  try {
    const raw = JSON.parse(localStorage.getItem(COLS_KEY) || "null");
    if (!Array.isArray(raw) || raw.length === 0) return DEFAULT_COLS.slice();
    const seen = {};
    const out = [];
    raw.forEach((id) => {
      if (COL_IDS.indexOf(id) >= 0 && !seen[id]) {
        seen[id] = true;
        out.push(id);
      }
    });
    return out.length ? out : DEFAULT_COLS.slice();
  } catch (err) {
    return DEFAULT_COLS.slice();
  }
}

let visibleCols = loadCols();
const logsColumn = document.getElementById("col-logs");
const accessLog = document.getElementById("access-log");
const logsStatus = document.getElementById("logs-status");
let logsInFlight = false;
let logsLoaded = false;

async function pollLogs() {
  if (logsColumn.hidden || document.hidden || logsInFlight) return;
  logsInFlight = true;
  try {
    const res = await fetch("/v1/logs", { cache: "no-store", signal: AbortSignal.timeout(9000) });
    if (!res.ok) throw new Error("log request failed");
    const body = await res.json();
    if (!Array.isArray(body.lines)) throw new Error("invalid log response");
    const text = body.lines.join("\n") || "Waiting for requests…";
    if (accessLog.textContent !== text) {
      const follow = !logsLoaded || accessLog.scrollHeight - accessLog.scrollTop - accessLog.clientHeight <= 24;
      const top = accessLog.scrollTop;
      const left = accessLog.scrollLeft;
      accessLog.textContent = text;
      accessLog.scrollTop = follow ? accessLog.scrollHeight : top;
      accessLog.scrollLeft = left;
    }
    logsLoaded = true;
    logsStatus.textContent = `Updated ${new Date().toLocaleTimeString()} · every 10 s`;
  } catch {
    logsStatus.textContent = "Unable to refresh · retrying every 10 s";
  } finally {
    logsInFlight = false;
  }
}

function applyCols() {
  const logsWereHidden = logsColumn.hidden;
  try {
    localStorage.setItem(COLS_KEY, JSON.stringify(visibleCols));
  } catch (err) {}
  COL_IDS.forEach((id) => {
    const el = document.getElementById("col-" + id);
    el.hidden = visibleCols.indexOf(id) < 0;
  });
  visibleCols.forEach((id) => {
    studioCols.appendChild(document.getElementById("col-" + id));
  });
  if (window.matchMedia("(max-width: 720px)").matches) {
    studioCols.style.gridTemplateColumns = "";
  } else {
    studioCols.style.gridTemplateColumns = visibleCols.map(() => "1fr").join(" ");
  }
  Array.from(rail.querySelectorAll("[data-col]")).forEach((btn) => {
    const on = visibleCols.indexOf(btn.getAttribute("data-col")) >= 0;
    btn.classList.toggle("on", on);
    btn.setAttribute("aria-pressed", on ? "true" : "false");
  });
  if (logsWereHidden && !logsColumn.hidden) pollLogs();
}

rail.addEventListener("click", (event) => {
  const btn = event.target.closest("[data-col]");
  if (!btn) return;
  const id = btn.getAttribute("data-col");
  const idx = visibleCols.indexOf(id);
  if (idx >= 0) {
    visibleCols.splice(idx, 1);
  } else {
    visibleCols.push(id);
  }
  applyCols();
});

applyCols();
setInterval(pollLogs, 10000);
window.matchMedia("(max-width: 720px)").addEventListener("change", applyCols);

const JOB_WAIT_MS = 1800000;
let mode = "edit";
let resultUrl = null;
let currentJobId = null;
let previewMp4 = "";
let previewPinned = false;
let refFiles = [];
let stackForm = {
  min_steps: 4,
  max_steps: 16,
  default_steps: 16,
  default_size: "1024x1024",
  preset_size: ["1024x1024"],
  max_edit_images: 10,
  negative_prompt: null,
  strength: null,
  family: "klein",
  min_frames: null,
  max_frames: null,
  default_frames: null,
  caption_format: "default",
};
const settingsRail = document.getElementById("settings-rail");
const settingsBtn = document.getElementById("settings-btn");
const settingsPopover = document.getElementById("settings-popover");
const askDialog = document.getElementById("quick-ask-dialog");
const captionerPanel = document.getElementById("captioner-panel");
const upsamplerError = document.getElementById("upsampler-error");
const captionerThumbs = document.getElementById("captioner-thumbs");
const captionerModifier = document.getElementById("captioner-modifier");
const captionerFormats = document.getElementById("captioner-formats");
const captionerQueue = [];
let captionerRunning = false;
let captionerFormat = "yaml";
let captionerFormatList = ["yaml"];
const themePresets = document.getElementById("theme-presets");
const THEME_KEY = "flux3.studio.theme.v1";
const THEME_NAMES = ["night", "unit-01", "rx-78"];
let appliedStackId = "";
const FORMS_KEY = "flux3.studio.forms.v1";
let forms = loadForms();
let drops = {};
let library = [];
let maskByStack = {};
let maskPaint = null;
let maskDraft = null;
let maskInvertDraft = false;
let maskTool = "brush";
let maskColor = "#ffffff";
let maskInvert = false;

function loadForms() {
  try {
    const raw = JSON.parse(localStorage.getItem(FORMS_KEY) || "null");
    if (!raw || raw.v !== 1 || !raw.stacks || typeof raw.stacks !== "object") return {};
    return raw.stacks;
  } catch {
    return {};
  }
}

function saveForms() {
  try {
    localStorage.setItem(FORMS_KEY, JSON.stringify({ v: 1, stacks: forms }));
  } catch {
    /* quota */
  }
}

function snapshotStack(id) {
  if (!id) return;
  const bag = {
    prompt: document.getElementById("prompt").value,
    steps: document.getElementById("steps").value,
    sizeChoice: sizeChoice,
    sizeCustom: sizeCustom.value,
    seedChoice: seedChoice,
    seed: seedEl.value,
    lora: document.getElementById("lora").value,
    mode: mode,
    frames: framesEl.value,
    videoLora: videoLoraEl.value,
    videoLoraStrength: videoLoraStrengthEl.value,
    refiner: refinerEl.value,
    refinerSteps: refinerStepsEl.value,
  };
  if (!negativeWrap.hidden) bag.negative_prompt = negativeEl.value;
  if (stackForm.strength !== null) bag.strength = strengthEl.value;
  forms[id] = bag;
  drops[id] = refFiles.slice();
  maskByStack[id] = maskPaint ? { data: maskPaint, invert: maskInvert } : null;
  saveForms();
}

function overlayForm(bag, form) {
  if (!bag) return;
  document.getElementById("prompt").value = bag.prompt || "";
  const stepsEl = document.getElementById("steps");
  let steps = Number(bag.steps);
  if (!Number.isFinite(steps)) steps = form.default_steps;
  steps = Math.min(form.max_steps, Math.max(form.min_steps, steps));
  stepsEl.value = String(steps);
  const choice = Object.prototype.hasOwnProperty.call(bag, "sizeChoice") ? bag.sizeChoice : "";
  if (choice === "custom") {
    setSizeChoice("custom");
    sizeCustom.value = bag.sizeCustom || "";
  } else {
    const preset = sizePresets.querySelector('[data-size="' + choice + '"]');
    setSizeChoice(preset ? choice : "");
  }
  seedEl.value = bag.seed || "";
  if (Object.prototype.hasOwnProperty.call(bag, "seedChoice")) {
    const nextSeed = bag.seedChoice;
    setSeedChoice(nextSeed === "random" || nextSeed === "fixed" || nextSeed === "custom" ? (nextSeed === "custom" ? "fixed" : nextSeed) : "");
  } else {
    setSeedChoice(seedEl.value ? "fixed" : "");
  }
  document.getElementById("lora").value = bag.lora || "";
  const savedVideoLora = form.video_loras?.find(lora => lora.id === bag.videoLora);
  if (savedVideoLora) {
    videoLoraEl.value = savedVideoLora.id;
    videoLoraStrengthEl.value = bag.videoLoraStrength ?? savedVideoLora.strength;
    syncVideoLoraStrength();
  }
  if (form.family === "h3v-comfy") {
    refinerEl.value = ["mmh3", "synctile"].includes(bag.refiner) ? bag.refiner : "";
    const refinement = Number(bag.refinerSteps);
    if (Number.isInteger(refinement) && refinement >= 1 && refinement <= 12) {
      refinerStepsEl.value = String(refinement);
    }
  }
  setTab(bag.mode === "reference" && isComfyVideo()
    ? "reference"
    : (isVideoStack() || bag.mode === "generate" ? "generate" : "edit"));
  if (form.negative_prompt !== null && Object.prototype.hasOwnProperty.call(bag, "negative_prompt")) {
    negativeEl.value = bag.negative_prompt;
  }
  if (form.strength !== null && Object.prototype.hasOwnProperty.call(bag, "strength")) {
    strengthEl.value = bag.strength;
  }
  if (form.default_frames != null && Object.prototype.hasOwnProperty.call(bag, "frames")) {
    let frames = Number(bag.frames);
    if (!Number.isFinite(frames)) frames = form.default_frames;
    framesEl.value = String(Math.min(form.max_frames, Math.max(form.min_frames, frames)));
  }
}

function restoreDrops(id, form) {
  refFiles = (drops[id] || []).slice();
  const cap = form.family === "h3v-comfy" && mode === "reference" ? 9 : form.max_edit_images;
  while (refFiles.length > cap) refFiles.pop();
  const saved = maskByStack[id];
  maskPaint = saved && saved.data ? saved.data : null;
  maskInvert = saved ? !!saved.invert : false;
  if (refFile && !library.includes(refFile) && !refFiles.includes(refFile)) clearRef();
  renderThumbs();
}

function pinLibrary(file) {
  if (library.indexOf(file) < 0) library.push(file);
}

function bindStack(row) {
  refFiles = [];
  maskPaint = null;
  maskInvert = false;
  document.getElementById("prompt").value = "";
  document.getElementById("lora").value = "";
  seedEl.value = "";
  setSeedChoice("");
  applyForm(row.form);
  setTab(isVideoStack() ? "generate" : "edit");
  overlayForm(forms[row.id], row.form);
  restoreDrops(row.id, row.form);
  appliedStackId = row.id;
  stackEl.value = row.id;
  setRunEnabled();
}

let modelRows = [];
let jobInFlight = false;
let runLockTimer = null;
let applySeq = 0;
let serverReachable = false;
let loadedStackId = "";
let healthTimer = null;

function sizeButtons() {
  return Array.from(sizePresets.querySelectorAll(".size-btn"));
}

function renderSizePresets(sizes) {
  const row = document.getElementById("size-preset-row");
  row.innerHTML = "";
  (sizes || []).forEach((size) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "size-btn";
    btn.setAttribute("data-size", size);
    btn.setAttribute("aria-pressed", "false");
    btn.textContent = size;
    row.appendChild(btn);
  });
}

function setSizeChoice(value) {
  sizeChoice = value;
  sizeButtons().forEach((btn) => {
    const on = btn.getAttribute("data-size") === value;
    btn.classList.toggle("on", on);
    btn.setAttribute("aria-pressed", on ? "true" : "false");
  });
}

function seedButtons() {
  return Array.from(seedPresets.querySelectorAll(".size-btn"));
}

function setSeedChoice(value) {
  seedChoice = value;
  seedButtons().forEach((btn) => {
    const on = btn.getAttribute("data-seed") === value;
    btn.classList.toggle("on", on);
    btn.setAttribute("aria-pressed", on ? "true" : "false");
  });
}

function settingsPopoverOpen() {
  return settingsPopover && !settingsPopover.hidden;
}

function openSettingsPopover() {
  settingsPopover.hidden = false;
  settingsBtn.setAttribute("aria-expanded", "true");
  settingsBtn.classList.add("on");
}

function closeSettingsPopover() {
  settingsPopover.hidden = true;
  settingsBtn.setAttribute("aria-expanded", "false");
  settingsBtn.classList.remove("on");
}

function themeButtons() {
  return Array.from(themePresets.querySelectorAll("[data-theme]"));
}

function loadTheme() {
  try {
    const raw = localStorage.getItem(THEME_KEY);
    return THEME_NAMES.includes(raw) ? raw : "night";
  } catch {
    return "night";
  }
}

function setTheme(value) {
  const theme = THEME_NAMES.includes(value) ? value : "night";
  document.documentElement.setAttribute("data-theme", theme);
  themeButtons().forEach((btn) => {
    const on = btn.getAttribute("data-theme") === theme;
    btn.classList.toggle("on", on);
    btn.setAttribute("aria-pressed", on ? "true" : "false");
  });
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
    /* quota */
  }
}

function isVideoStack(family = stackForm.family) {
  return family === "h3v-sdcpp" || family === "h3v-comfy";
}

function isComfyVideo() {
  return stackForm.family === "h3v-comfy";
}

function isReferenceMode() {
  return isComfyVideo() && mode === "reference";
}

function setTab(next) {
  if (isVideoStack() && next === "edit") next = "generate";
  if (!isComfyVideo() && next === "reference") next = "generate";
  mode = next;
  tabGenerate.classList.toggle("active", mode === "generate");
  tabEdit.classList.toggle("active", mode === "edit");
  tabRef2v.classList.toggle("active", mode === "reference");
  tabSwap.classList.toggle("active", mode === "swap");
  tabLongtake.classList.toggle("active", mode === "longtake");
  tabEdit.hidden = isVideoStack();
  tabRef2v.hidden = !isVideoStack();
  tabRef2v.disabled = !isComfyVideo();
  tabSwap.hidden = !isVideoStack();
  tabLongtake.hidden = !isVideoStack();
  editFiles.classList.toggle("hidden", mode !== "edit" && mode !== "reference" && !(isComfyVideo() && mode === "generate"));
  const omitBtn = sizePresets.querySelector('[data-size=""]');
  omitBtn.disabled = mode !== "edit";
  if ((mode === "generate" || mode === "reference") && sizeChoice === "") {
    setSizeChoice(stackForm.default_size);
  }
  strengthWrap.hidden = stackForm.strength === null || mode !== "edit";
  framesWrap.hidden = !isVideoStack();
  if (isComfyVideo()) {
    if (mode === "reference") dropHint.textContent = "Drop 1–9 stills as <Picture i>";
    else dropHint.textContent = "Drop first, then last frame (optional)";
    renderThumbs();
  }
}

setTab("edit");
tabGenerate.addEventListener("click", () => setTab("generate"));
tabEdit.addEventListener("click", () => setTab("edit"));
tabRef2v.addEventListener("click", () => setTab("reference"));
sizePresets.addEventListener("click", (event) => {
  const btn = event.target.closest(".size-btn");
  if (!btn || btn.disabled) return;
  setSizeChoice(btn.getAttribute("data-size"));
});
seedPresets.addEventListener("click", (event) => {
  const btn = event.target.closest(".size-btn");
  if (!btn) return;
  setSeedChoice(btn.getAttribute("data-seed"));
});
settingsBtn.addEventListener("click", (event) => {
  event.stopPropagation();
  if (settingsPopoverOpen()) closeSettingsPopover();
  else openSettingsPopover();
});
document.getElementById("quick-ask-btn").addEventListener("click", closeSettingsPopover);
document.addEventListener("click", (event) => {
  if (!settingsPopoverOpen()) return;
  if (settingsRail.contains(event.target)) return;
  closeSettingsPopover();
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && settingsPopoverOpen()) closeSettingsPopover();
});
themePresets.addEventListener("click", (event) => {
  const btn = event.target.closest("[data-theme]");
  if (!btn) return;
  setTheme(btn.getAttribute("data-theme"));
});
setTheme(loadTheme());
seedEl.addEventListener("input", () => setSeedChoice("fixed"));

function parseLora(raw) {
  return raw.split(",").map((s) => s.trim()).filter(Boolean);
}

function sizeValue() {
  if (sizeChoice === "custom") return sizeCustom.value.trim();
  return sizeChoice;
}

function seedValue() {
  if (seedChoice === "") return "";
  if (seedChoice === "random") {
    const n = crypto.getRandomValues(new Uint32Array(1))[0];
    seedEl.value = String(n);
    return String(n);
  }
  return seedEl.value.trim();
}

function setRunEnabled() {
  submit.disabled = !serverReachable || !appliedStackId || jobInFlight;
}

function lockRun(ms) {
  jobInFlight = true;
  setRunEnabled();
  if (runLockTimer) clearTimeout(runLockTimer);
  runLockTimer = setTimeout(() => {
    jobInFlight = false;
    runLockTimer = null;
    setRunEnabled();
  }, ms);
}

function setHealthPoll(ms) {
  if (healthTimer) clearInterval(healthTimer);
  healthTimer = setInterval(pollHealth, ms);
}

async function pollHealth() {
  try {
    const res = await fetch("/health");
    const json = await res.json().catch(() => null);
    serverReachable = res.status === 200 || res.status === 503;
    loadedStackId = res.ok ? (json?.model || "") : "";
    if (res.status === 200) {
      healthEl.textContent = "ok";
      healthEl.className = "health ok";
      loadedStackEl.textContent = loadedStackId ? `Loaded: ${loadedStackId}` : "";
    } else {
      healthEl.textContent = serverReachable ? "loading" : "down";
      healthEl.className = serverReachable ? "health loading" : "health down";
      loadedStackEl.textContent = serverReachable ? "Loading stack…" : "Server unavailable";
    }
    loadedStackEl.title = loadedStackEl.textContent;
    if (serverReachable && !appliedStackId) await applyLoadedStack();
  } catch {
    healthEl.textContent = "down";
    healthEl.className = "health down";
    loadedStackEl.textContent = "Server unavailable";
    loadedStackId = "";
    serverReachable = false;
  }
  setRunEnabled();
}

pollHealth();
setHealthPoll(5000);
applyLoadedStack();
fetchCaptionFormats();

function showError(text) {
  errorEl.hidden = false;
  errorEl.textContent = text;
}

function hideError() {
  errorEl.hidden = true;
  errorEl.textContent = "";
}

function clearMask() {
  maskPaint = null;
  maskDraft = null;
  maskInvert = false;
  if (appliedStackId) delete maskByStack[appliedStackId];
}

function maskHasPaint() {
  if (!maskPaint) return false;
  const d = maskPaint.data;
  for (let i = 3; i < d.length; i += 4) if (d[i] > 0) return true;
  return false;
}

function renderThumbs() {
  thumbs.innerHTML = "";
  refFiles.forEach((file, index) => {
    const li = document.createElement("li");
    const img = document.createElement("img");
    img.alt = isReferenceMode()
      ? "Picture " + (index + 1)
      : isComfyVideo()
        ? (index === 0 ? "first frame" : "last frame")
        : "ref " + (index + 1);
    img.src = URL.createObjectURL(file);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = "×";
    btn.addEventListener("click", (event) => {
      event.stopPropagation();
      if (refFile === file && library.indexOf(file) < 0) clearRef();
      refFiles.splice(index, 1);
      if (index === 0 || !refFiles.length) clearMask();
      renderThumbs();
      renderCaptionList();
    });
    const show = document.createElement("button");
    show.type = "button";
    show.className = "show";
    show.textContent = "show";
    show.disabled = captionBusy.has(file);
    show.addEventListener("click", (event) => {
      event.preventDefault();
      event.stopPropagation();
      showCaption(file, show);
    });
    li.appendChild(img);
    li.appendChild(btn);
    if (isComfyVideo()) {
      const label = document.createElement("span");
      label.className = "thumb-label";
      label.textContent = isReferenceMode()
        ? "<Picture " + (index + 1) + ">"
        : (index === 0 ? "first" : "last");
      li.appendChild(label);
    } else {
      li.appendChild(show);
    }
    if (index === 0 && !isComfyVideo()) {
      const maskBtn = document.createElement("button");
      maskBtn.type = "button";
      maskBtn.className = "mask";
      maskBtn.textContent = "mask";
      if (maskHasPaint()) maskBtn.classList.add("has-paint");
      maskBtn.addEventListener("click", (event) => {
        event.stopPropagation();
        openMaskDialog(file);
      });
      li.appendChild(maskBtn);
    }
    thumbs.appendChild(li);
  });
}

function layoutMaskFit() {
  const stage = document.getElementById("mask-stage");
  const fit = document.getElementById("mask-fit");
  const base = document.getElementById("mask-base");
  const nw = base.naturalWidth;
  const nh = base.naturalHeight;
  if (!nw || !nh) return;
  const sw = stage.clientWidth;
  const sh = stage.clientHeight;
  const scale = Math.min(sw / nw, sh / nh, 1);
  const dw = Math.max(1, Math.floor(nw * scale));
  const dh = Math.max(1, Math.floor(nh * scale));
  fit.style.width = dw + "px";
  fit.style.height = dh + "px";
}

function openMaskDialog(file) {
  if (stackForm.strength !== null) strengthEl.value = "1";
  const dialog = document.getElementById("mask-dialog");
  const base = document.getElementById("mask-base");
  const canvas = document.getElementById("mask-canvas");
  const url = URL.createObjectURL(file);
  base.onload = () => {
    URL.revokeObjectURL(url);
    const w = base.naturalWidth;
    const h = base.naturalHeight;
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    if (maskPaint && maskPaint.width === w && maskPaint.height === h) {
      ctx.putImageData(maskPaint, 0, 0);
    } else {
      maskPaint = null;
    }
    maskDraft = ctx.getImageData(0, 0, w, h);
    maskInvertDraft = maskInvert;
    if (window.resetMaskHistory) window.resetMaskHistory();
    dialog.showModal();
    canvas.setAttribute("tabindex", "0");
    canvas.focus();
    layoutMaskFit();
  };
  base.src = url;
  document.getElementById("mask-invert").setAttribute("aria-pressed", maskInvert ? "true" : "false");
}

function maskPngBlob() {
  return new Promise((resolve) => {
    if (!maskHasPaint()) {
      resolve(null);
      return;
    }
    const src = maskPaint;
    const out = document.createElement("canvas");
    out.width = src.width;
    out.height = src.height;
    const ctx = out.getContext("2d");
    const img = ctx.createImageData(src.width, src.height);
    const s = src.data;
    const d = img.data;
    for (let i = 0; i < s.length; i += 4) {
      const on = s[i + 3];
      d[i] = d[i + 1] = d[i + 2] = 0;
      d[i + 3] = 255 - on;
    }
    ctx.putImageData(img, 0, 0);
    out.toBlob((blob) => resolve(blob), "image/png");
  });
}

(function bindMaskTools() {
  const canvas = document.getElementById("mask-canvas");
  const sizeEl = document.getElementById("mask-size");
  const opacityEl = document.getElementById("mask-opacity");
  const edgeHardnessEl = document.getElementById("mask-edge-hardness");
  const BRUSH_KEY = "flux3.studio.mask-brush.v1";

  function clamp(n, min, max, fallback) {
    return Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : fallback;
  }

  function loadBrush() {
    try {
      const raw = JSON.parse(localStorage.getItem(BRUSH_KEY) || "null");
      if (!raw || typeof raw !== "object") return;
      sizeEl.value = String(clamp(Number(raw.size), 1, 256, 16));
      opacityEl.value = String(clamp(Number(raw.opacity ?? raw.hardness ?? 100), 0, 100, 100));
      edgeHardnessEl.value = String(clamp(Number(raw.edgeHardness ?? (100 - Number(raw.feather ?? 0))), 0, 100, 100));
    } catch {
      /* ignore */
    }
  }

  function updateBrushLabels() {
    document.getElementById("mask-size-value").textContent = `${sizeEl.value} px`;
    document.getElementById("mask-opacity-value").textContent = `${opacityEl.value}%`;
    document.getElementById("mask-edge-hardness-value").textContent = `${edgeHardnessEl.value}%`;
  }

  function saveBrush() {
    updateBrushLabels();
    try {
      localStorage.setItem(BRUSH_KEY, JSON.stringify({
        size: Number(sizeEl.value),
        opacity: Number(opacityEl.value),
        edgeHardness: Number(edgeHardnessEl.value),
      }));
    } catch {
      /* quota */
    }
  }

  loadBrush();
  updateBrushLabels();
  const invertEl = document.getElementById("mask-invert");
  const clearEl = document.getElementById("mask-clear");
  const formEl = document.getElementById("mask-form");
  let drawing = false;
  let lastX = 0;
  let lastY = 0;
  let strokeBase = null;
  let strokeLayer = null;
  let undoStack = [];
  let redoStack = [];
  const MASK_HISTORY = 40;

  function snapshotCanvas() {
    const ctx = canvas.getContext("2d");
    return ctx.getImageData(0, 0, canvas.width, canvas.height);
  }

  function pushUndo() {
    undoStack.push(snapshotCanvas());
    if (undoStack.length > MASK_HISTORY) undoStack.shift();
    redoStack = [];
  }

  function applyHistory(entry) {
    if (!entry) return;
    canvas.getContext("2d").putImageData(entry, 0, 0);
  }

  function undoMask() {
    if (!undoStack.length) return;
    redoStack.push(snapshotCanvas());
    applyHistory(undoStack.pop());
  }

  function redoMask() {
    if (!redoStack.length) return;
    undoStack.push(snapshotCanvas());
    applyHistory(redoStack.pop());
  }

  function resetMaskHistory() {
    undoStack = [];
    redoStack = [];
  }
  window.resetMaskHistory = resetMaskHistory;

  function setTool(tool) {
    maskTool = tool;
    document.getElementById("mask-brush").setAttribute("aria-pressed", tool === "brush" ? "true" : "false");
    document.getElementById("mask-erase").setAttribute("aria-pressed", tool === "erase" ? "true" : "false");
  }

  function setColor(color) {
    maskColor = color;
    document.querySelectorAll("[data-mask-color]").forEach((btn) => {
      btn.setAttribute("aria-pressed", btn.getAttribute("data-mask-color") === color ? "true" : "false");
    });
  }

  function canvasPoint(event) {
    const rect = canvas.getBoundingClientRect();
    const x = ((event.clientX - rect.left) / rect.width) * canvas.width;
    const y = ((event.clientY - rect.top) / rect.height) * canvas.height;
    return { x, y };
  }

  function colorWithAlpha(hex, alpha) {
    const n = (hex || "#ffffff").replace("#", "");
    const r = parseInt(n.slice(0, 2), 16) || 0;
    const g = parseInt(n.slice(2, 4), 16) || 0;
    const b = parseInt(n.slice(4, 6), 16) || 0;
    return "rgba(" + r + "," + g + "," + b + "," + alpha + ")";
  }

  function opacityAlpha() {
    const parsed = Number(opacityEl.value);
    const cur = Number.isFinite(parsed) ? parsed : 100;
    return Math.max(0, Math.min(100, cur)) / 100;
  }

  function paintStroke(fromX, fromY, toX, toY) {
    if (!strokeLayer) return;
    const ctx = strokeLayer.getContext("2d");
    const radius = (Number(sizeEl.value) || 16) / 2;
    const feather = 1 - clamp(Number(edgeHardnessEl.value), 0, 100, 100) / 100;
    const left = Math.max(0, Math.floor(Math.min(fromX, toX) - radius));
    const top = Math.max(0, Math.floor(Math.min(fromY, toY) - radius));
    const right = Math.min(canvas.width, Math.ceil(Math.max(fromX, toX) + radius));
    const bottom = Math.min(canvas.height, Math.ceil(Math.max(fromY, toY) + radius));
    if (right <= left || bottom <= top) return;
    const pixels = ctx.getImageData(left, top, right - left, bottom - top);
    const dx = toX - fromX, dy = toY - fromY;
    const lengthSquared = dx * dx + dy * dy;
    const color = maskTool === "erase" ? "000000" : maskColor.replace("#", "");
    const rgb = [0, 2, 4].map(i => parseInt(color.slice(i, i + 2), 16));
    for (let y = top; y < bottom; y++) {
      for (let x = left; x < right; x++) {
        const t = lengthSquared ? Math.max(0, Math.min(1,
          ((x + 0.5 - fromX) * dx + (y + 0.5 - fromY) * dy) / lengthSquared)) : 0;
        const distance = Math.hypot(x + 0.5 - fromX - t * dx, y + 0.5 - fromY - t * dy);
        const fade = Math.max(1, radius * feather);
        const coverage = Math.max(0, Math.min(1, (radius - distance) / fade));
        const i = ((y - top) * pixels.width + x - left) * 4;
        // Maximum coverage avoids dark seams and pointer-speed-dependent buildup within a stroke.
        if (coverage * 255 > pixels.data[i + 3]) {
          pixels.data[i] = rgb[0]; pixels.data[i + 1] = rgb[1]; pixels.data[i + 2] = rgb[2];
          pixels.data[i + 3] = Math.round(coverage * 255);
        }
      }
    }
    ctx.putImageData(pixels, left, top);
  }

  function blitStroke() {
    const ctx = canvas.getContext("2d");
    if (strokeBase) ctx.putImageData(strokeBase, 0, 0);
    if (!strokeLayer) return;
    ctx.save();
    ctx.globalAlpha = opacityAlpha();
    ctx.globalCompositeOperation = maskTool === "erase" ? "destination-out" : "source-over";
    ctx.drawImage(strokeLayer, 0, 0);
    ctx.restore();
  }

  canvas.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    canvas.setPointerCapture(event.pointerId);
    drawing = true;
    pushUndo();
    const ctx = canvas.getContext("2d");
    strokeBase = ctx.getImageData(0, 0, canvas.width, canvas.height);
    strokeLayer = document.createElement("canvas");
    strokeLayer.width = canvas.width;
    strokeLayer.height = canvas.height;
    const pt = canvasPoint(event);
    lastX = pt.x;
    lastY = pt.y;
    paintStroke(lastX, lastY, lastX, lastY);
    blitStroke();
  });
  canvas.addEventListener("pointermove", (event) => {
    if (!drawing) return;
    const pt = canvasPoint(event);
    paintStroke(lastX, lastY, pt.x, pt.y);
    lastX = pt.x;
    lastY = pt.y;
    blitStroke();
  });
  function stopDraw(event) {
    if (!drawing) return;
    drawing = false;
    strokeBase = null;
    strokeLayer = null;
    if (event && canvas.hasPointerCapture(event.pointerId)) {
      canvas.releasePointerCapture(event.pointerId);
    }
  }
  canvas.addEventListener("pointerup", stopDraw);
  canvas.addEventListener("pointerleave", stopDraw);
  canvas.addEventListener("pointercancel", stopDraw);
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    const cur = Number(sizeEl.value) || 16;
    const next = Math.min(256, Math.max(1, cur + (event.deltaY < 0 ? 1 : -1)));
    sizeEl.value = String(next);
    saveBrush();
  }, { passive: false });
  let opacityDigit = "";
  let opacityDigitAt = 0;
  document.getElementById("mask-dialog").addEventListener("close", () => {
    opacityDigit = "";
  });
  document.addEventListener("keydown", (event) => {
    const dialog = document.getElementById("mask-dialog");
    if (!dialog || !dialog.open) return;
    const mod = event.ctrlKey || event.metaKey;
    if (!mod && !event.altKey && !event.shiftKey && /^[0-9]$/.test(event.key)) {
      event.preventDefault();
      event.stopPropagation();
      if (event.repeat) return;
      const now = performance.now();
      if (opacityDigit && now - opacityDigitAt < 500) {
        opacityEl.value = String(Number(opacityDigit + event.key));
        opacityDigit = "";
      } else {
        opacityEl.value = String(event.key === "0" ? 100 : Number(event.key) * 10);
        opacityDigit = event.key;
        opacityDigitAt = now;
      }
      saveBrush();
      return;
    }
    opacityDigit = "";
    const isZ = event.key === "z" || event.key === "Z" || event.code === "KeyZ";
    if (mod && isZ) {
      event.preventDefault();
      event.stopPropagation();
      if (event.shiftKey) redoMask();
      else undoMask();
      return;
    }
    if (event.key === "b" || event.key === "B") {
      event.preventDefault();
      setTool("brush");
      return;
    }
    if (event.key === "e" || event.key === "E") {
      event.preventDefault();
      setTool("erase");
      return;
    }
    if (event.key === "[" || event.key === "]") {
      event.preventDefault();
      const cur = Number(sizeEl.value) || 16;
      const next = Math.min(256, Math.max(1, cur + (event.key === "]" ? 2 : -2)));
      sizeEl.value = String(next);
      saveBrush();
      return;
    }
    if (event.key === "{" || event.key === "}") {
      event.preventDefault();
      const parsed = Number(edgeHardnessEl.value);
      const cur = Number.isFinite(parsed) ? parsed : 100;
      const next = Math.min(100, Math.max(0, cur + (event.key === "}" ? 25 : -25)));
      edgeHardnessEl.value = String(next);
      saveBrush();
    }
  }, true);

  sizeEl.addEventListener("input", saveBrush);
  opacityEl.addEventListener("input", saveBrush);
  edgeHardnessEl.addEventListener("input", saveBrush);
  document.querySelectorAll("[data-mask-tool]").forEach((btn) => {
    btn.addEventListener("click", () => setTool(btn.getAttribute("data-mask-tool")));
  });
  document.querySelectorAll("[data-mask-color]").forEach((btn) => {
    btn.addEventListener("click", () => setColor(btn.getAttribute("data-mask-color")));
  });
  invertEl.addEventListener("click", () => {
    maskInvert = !maskInvert;
    invertEl.setAttribute("aria-pressed", maskInvert ? "true" : "false");
  });
  clearEl.addEventListener("click", () => {
    pushUndo();
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  });
  formEl.addEventListener("submit", (event) => {
    const submitter = event.submitter;
    const value = submitter ? submitter.value : "cancel";
    const ctx = canvas.getContext("2d");
    if (value === "done") {
      maskPaint = ctx.getImageData(0, 0, canvas.width, canvas.height);
      if (appliedStackId) maskByStack[appliedStackId] = { data: maskPaint, invert: maskInvert };
    } else {
      if (maskDraft) ctx.putImageData(maskDraft, 0, 0);
      maskInvert = maskInvertDraft;
      document.getElementById("mask-invert").setAttribute("aria-pressed", maskInvert ? "true" : "false");
    }
    renderThumbs();
  });
  setTool(maskTool);
  setColor(maskColor);
  window.addEventListener("resize", () => {
    const dialog = document.getElementById("mask-dialog");
    if (dialog && dialog.open) layoutMaskFit();
  });
})();

function revealCaptionCol() {
  if (visibleCols.indexOf("caption") >= 0) return;
  visibleCols.push("caption");
  applyCols();
}

function appendPromptSelection(area) {
  const start = area.selectionStart;
  const end = area.selectionEnd;
  if (start === end) return;
  const span = area.value.slice(start, end);
  const promptEl = document.getElementById("prompt");
  promptEl.value = promptEl.value ? promptEl.value + "\n" + span : span;
}

function selectableArea(text) {
  const area = document.createElement("textarea");
  area.readOnly = true;
  area.value = text;
  area.addEventListener("mouseup", () => appendPromptSelection(area));
  return area;
}

function fitTextarea(area) {
  area.style.height = "auto";
  const cs = getComputedStyle(area);
  const extra =
    (parseFloat(cs.borderTopWidth) || 0) +
    (parseFloat(cs.borderBottomWidth) || 0) +
    4;
  area.style.height = area.scrollHeight + extra + "px";
}

function expandButton(expanded, onToggle) {
  const btn = document.createElement("button");
  btn.type = "button";
  btn.className = "expand";
  btn.setAttribute("aria-expanded", expanded ? "true" : "false");
  btn.setAttribute("aria-label", expanded ? "shrink" : "expand");
  btn.textContent = expanded ? "▴" : "▾";
  btn.addEventListener("click", (event) => {
    event.stopPropagation();
    onToggle();
  });
  return btn;
}

function renderCaptioner() {
  captionerThumbs.innerHTML = "";
  for (const job of captionerQueue) {
    const li = document.createElement("li");
    const img = document.createElement("img");
    img.alt = job.file.name;
    img.src = job.preview;
    const status = document.createElement("span");
    status.className = "thumb-label";
    status.textContent = job.status;
    li.append(img, status);
    if (job.status !== "Running") {
      const remove = document.createElement("button");
      remove.type = "button";
      remove.textContent = "×";
      remove.setAttribute("aria-label", `Remove ${job.file.name}`);
      remove.onclick = () => {
        removeCaptionerJob(job);
        renderCaptioner();
      };
      li.appendChild(remove);
    }
    captionerThumbs.appendChild(li);
  }
}

function removeCaptionerJob(job) {
  captionerQueue.splice(captionerQueue.indexOf(job), 1);
  URL.revokeObjectURL(job.preview);
}

function addCaptionerFiles(list) {
  const incoming = Array.from(list || []).filter(isImageFile);
  if (!incoming.length) return;
  const modifier = captionerModifier.value.trim();
  const format = captionerFormat;
  upsamplerError.hidden = true;
  for (const file of incoming) {
    captionerQueue.push({file, modifier, format, preview: URL.createObjectURL(file), status: "Queued"});
  }
  renderCaptioner();
  drainCaptionerQueue();
}

async function drainCaptionerQueue() {
  if (captionerRunning) return;
  captionerRunning = true;
  try {
    let job;
    while ((job = captionerQueue.find((entry) => entry.status === "Queued"))) {
      const nextJob = job;
      try {
        await window.studioAsk.runTask(async () => {
          if (!captionerQueue.includes(nextJob)) return;
          nextJob.status = "Running";
          renderCaptioner();
          await captionerCaption(nextJob);
          removeCaptionerJob(nextJob);
        });
      } catch (error) {
        job.status = "Failed";
        upsamplerError.textContent = `${job.file.name}: ${error.message || String(error)}`;
        upsamplerError.hidden = false;
      }
      renderCaptioner();
    }
  } finally {
    captionerRunning = false;
  }
}

function upsamplerFinalAnswer(content) {
  if (typeof content !== 'string') return '';
  // Some templates omit the opening tag but still emit a closing tag.
  const closing = /<\/think\s*>/gi;
  let match, end = 0;
  while ((match = closing.exec(content))) end = closing.lastIndex;
  if (end) content = content.slice(end);
  // An unfinished reasoning block is not a final answer.
  const opening = content.search(/<think(?:\s[^>]*)?>/i);
  if (opening >= 0) content = content.slice(0, opening);
  return content.trim();
}

async function captionerCaption({file, modifier, format}) {
  if (!modifier && captionText(file, format) !== undefined) {
    pinLibrary(file);
    renderCaptionList();
    revealCaptionCol();
    return;
  }
  if (captionBusy.has(file)) throw new Error("This image is already being captioned.");
  captionBusy.add(file);
  try {
    const model = await window.studioAsk.ensureModel();
    const templateResponse = await fetch('/v1/captions/formats/' + encodeURIComponent(format));
    const template = await templateResponse.json();
    if (!templateResponse.ok) throw new Error(template.error?.message || 'Could not load prompt format.');
    const image = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(new Error('Could not read image.'));
      reader.readAsDataURL(file);
    });
    const res = await fetch('/v1/chat/completions', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        model, stream: false, max_tokens: 4096,
        temperature: 0.5, reasoning_effort: 'none',
        messages: [
          {role: 'system', content: template.instructions},
          {role: 'user', content: [
            {type: 'text', text: modifier || 'Describe this image using the requested format.'},
            {type: 'image_url', image_url: {url: image}},
          ]},
        ],
      }),
    });
    const json = await res.json().catch(() => null);
    if (!res.ok) throw new Error(json?.error?.message || res.statusText || 'Prompt refinement failed.');
    const text = upsamplerFinalAnswer(json?.choices?.[0]?.message?.content);
    if (!text) throw new Error('Inkling 2 Mini returned no final prompt. Please retry.');
    const prev = captionCache.get(file) || {};
    prev[format] = text;
    captionCache.set(file, prev);
    pinLibrary(file);
    renderCaptionList();
    revealCaptionCol();
  } finally {
    captionBusy.delete(file);
    renderThumbs();
  }
}

function renderCaptionList() {
  captionList.innerHTML = "";
  library.forEach((file) => {
    const entries = captionEntries(file);
    if (!entries.length) return;
    const expanded = captionExpanded.has(file);
    const li = document.createElement("li");
    if (expanded) li.classList.add("expanded");
    const img = document.createElement("img");
    img.alt = "caption ref";
    img.src = URL.createObjectURL(file);
    img.addEventListener("click", () => showRef(file));
    const texts = document.createElement("div");
    texts.className = "texts";
    const areas = entries.map((entry) => {
      const area = selectableArea(entry.text);
      area.setAttribute("data-caption-format", entry.format);
      texts.appendChild(area);
      return area;
    });
    li.appendChild(img);
    li.appendChild(texts);
    li.appendChild(expandButton(expanded, () => {
      if (captionExpanded.has(file)) captionExpanded.delete(file);
      else captionExpanded.add(file);
      renderCaptionList();
    }));
    captionList.appendChild(li);
    if (expanded) areas.forEach(fitTextarea);
  });
}

async function showCaption(file, button) {
  hideError();
  const cached = captionText(file, "default");
  if (cached !== undefined) {
    pinLibrary(file);
    renderCaptionList();
    revealCaptionCol();
    showRef(file);
    return;
  }
  if (captionBusy.has(file)) return;
  captionBusy.add(file);
  button.disabled = true;
  try {
    const data = new FormData();
    data.append("image", file);
    data.append("format", "default");
    const res = await fetch("/v1/images/captions", { method: "POST", body: data });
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
    const text = json && json.text ? json.text : "";
    const prev = captionCache.get(file) || {};
    prev.default = text;
    captionCache.set(file, prev);
    pinLibrary(file);
    renderCaptionList();
    revealCaptionCol();
    showRef(file);
  } catch (err) {
    showError(String(err && err.message ? err.message : err));
  } finally {
    captionBusy.delete(file);
    renderThumbs();
  }
}

function isImageFile(file) {
  const type = file.type || "";
  if (type.startsWith("image/")) return true;
  if (type && type !== "application/octet-stream") return false;
  return /\.png$|\.jpe?g$|\.webp$|\.gif$|\.bmp$|\.tiff?$|\.heic$|\.heif$|\.avif$/i.test(file.name || "");
}

function roundDim(n) {
  const rounded = Math.round(n / 16) * 16;
  return Math.max(64, rounded);
}

function autosizeFromFile(file) {
  const url = URL.createObjectURL(file);
  const img = new Image();
  img.onload = () => {
    URL.revokeObjectURL(url);
    sizeCustom.value = roundDim(img.naturalWidth) + "x" + roundDim(img.naturalHeight);
    setSizeChoice("custom");
  };
  img.onerror = () => URL.revokeObjectURL(url);
  img.src = url;
}

function shouldAutosize() {
  return sizeChoice === "" || sizeChoice === "custom";
}

function addFiles(list) {
  const incoming = Array.from(list || []).filter(isImageFile);
  if (!incoming.length) return;
  const cap = isComfyVideo() ? (isReferenceMode() ? 9 : 2) : stackForm.max_edit_images;
  if (cap === 1) {
    const old = refFiles[0];
    if (old && old !== incoming[0]) {
      if (refFile === old && library.indexOf(old) < 0) clearRef();
      clearMask();
    }
    refFiles = [incoming[0]];
    if (stackForm.strength !== null) strengthEl.value = String(stackForm.strength);
    if (shouldAutosize()) autosizeFromFile(refFiles[0]);
  } else {
    const wasEmpty = refFiles.length === 0;
    for (const file of incoming) {
      if (refFiles.length >= cap) break;
      refFiles.push(file);
    }
    if (wasEmpty && refFiles.length && shouldAutosize() && !isVideoStack()) autosizeFromFile(refFiles[0]);
  }
  renderThumbs();
}

function syncVideoLoraStrength() {
  videoLoraStrengthWrap.hidden = videoLoraWrap.hidden || videoLoraEl.value === "base";
  videoLoraStrengthEl.disabled = videoLoraStrengthWrap.hidden;
  videoLoraStrengthEl.required = !videoLoraStrengthWrap.hidden;
}

function selectedVideoLora() {
  return stackForm.video_loras?.find(lora => lora.id === videoLoraEl.value);
}

videoLoraEl.addEventListener("change", () => {
  videoLoraStrengthEl.value = selectedVideoLora()?.strength ?? "";
  syncVideoLoraStrength();
});

function applyForm(form) {
  stackForm = form;
  document.getElementById("image-lora-wrap").hidden = isVideoStack();
  document.getElementById("refiner-wrap").hidden = form.family !== "h3v-comfy";
  document.getElementById("refiner-steps-wrap").hidden = form.family !== "h3v-comfy";
  refinerStepsEl.disabled = form.family !== "h3v-comfy";
  refinerStepsEl.value = form.refiner_steps ?? 6;
  refinerEl.value = "";
  const videoLoras = form.video_loras ?? [];
  videoLoraWrap.hidden = videoLoras.length === 0;
  videoLoraEl.replaceChildren(new Option("Base only", "base"));
  for (const lora of videoLoras) {
    videoLoraEl.add(new Option(lora.label, lora.id));
  }
  videoLoraStrengthEl.value = "";
  syncVideoLoraStrength();
  const stepsEl = document.getElementById("steps");
  stepsEl.min = String(form.min_steps);
  stepsEl.max = String(form.max_steps);
  stepsEl.value = String(form.default_steps);
  renderSizePresets(form.preset_size);
  setSizeChoice("");
  const cap = form.max_edit_images;
  if (form.family === "h3v-comfy") {
    dropHint.textContent = "Drop first, then last frame (optional)";
  } else {
    dropHint.textContent = cap === 1 ? "Drop 1 image or click" : "Drop 1–" + cap + " images or click";
  }
  renderThumbs();
  renderCaptionList();
  if (form.negative_prompt === null) {
    negativeWrap.hidden = true;
    negativeEl.value = "";
  } else {
    negativeWrap.hidden = false;
    negativeEl.value = form.negative_prompt;
  }
  if (form.strength === null) {
    strengthWrap.hidden = true;
  } else {
    strengthEl.value = String(form.strength);
    strengthWrap.hidden = mode !== "edit";
  }
  if (form.default_frames == null) {
    framesWrap.hidden = true;
  } else {
    framesEl.min = String(form.min_frames);
    framesEl.max = String(form.max_frames);
    framesEl.value = String(form.default_frames);
    framesWrap.hidden = false;
  }
  if (isVideoStack()) setTab("generate");
  settingsRail.hidden = false;
}

async function fetchCaptionFormats() {
  try {
    const res = await fetch("/v1/captions/formats");
    const json = await res.json().catch(() => null);
    if (!res.ok || !json || !Array.isArray(json.data)) return;
    renderCaptionerFormats(json.data);
  } catch {
    renderCaptionerFormats(["yaml"]);
  }
}

async function fetchModels() {
  try {
    const res = await fetch("/v1/models");
    const json = await res.json().catch(() => null);
    if (!res.ok || !json || !Array.isArray(json.data)) return null;
    return json.data;
  } catch {
    return null;
  }
}

function fillStacks(rows) {
  modelRows = rows.filter(row => !row.family.startsWith("text-") && row.form)
    .sort((a, b) => Number(isVideoStack(b.family)) - Number(isVideoStack(a.family))
      || a.family.localeCompare(b.family)
      || a.id.localeCompare(b.id));
  stackEl.innerHTML = "";
  modelRows.forEach((row) => {
    const opt = document.createElement("option");
    opt.value = row.id;
    opt.textContent = `${row.id}, ${row.family}`;
    stackEl.appendChild(opt);
  });
  const selected = modelRows.find(row => row.id === appliedStackId)
    || modelRows.find(row => row.id === "flux-3-klein")
    || modelRows.find(row => row.loaded) || modelRows[0];
  if (selected) stackEl.value = selected.id;
  return selected;
}

async function applyLoadedStack() {
  const seq = ++applySeq;
  const rows = await fetchModels();
  if (seq !== applySeq) return;
  if (!rows || !rows.length) return;
  const row = fillStacks(rows);
  if (!row || !row.form) return;
  if (row.id === appliedStackId) return;
  if (appliedStackId) snapshotStack(appliedStackId);
  bindStack(row);
}

stackEl.addEventListener("change", () => {
  const row = modelRows.find(row => row.id === stackEl.value);
  if (!row || row.id === appliedStackId) return;
  ++applySeq;
  snapshotStack(appliedStackId);
  bindStack(row);
  hideError();
});

drop.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  addFiles(fileInput.files);
  fileInput.value = "";
});
captionerFormats.addEventListener("click", (event) => {
  const button = event.target.closest("[data-caption-format]");
  if (button) setCaptionerFormat(button.dataset.captionFormat);
});
captionerPanel.addEventListener("dragover", (event) => {
  if (!event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = "copy";
  captionerPanel.classList.add("drag");
});
captionerPanel.addEventListener("dragleave", (event) => {
  if (!captionerPanel.contains(event.relatedTarget)) captionerPanel.classList.remove("drag");
});
captionerPanel.addEventListener("drop", (event) => {
  captionerPanel.classList.remove("drag");
  if (!event.dataTransfer.files.length) return;
  event.preventDefault();
  event.stopPropagation();
  addCaptionerFiles(event.dataTransfer.files);
});
document.addEventListener("dragover", (event) => {
  event.preventDefault();
  if (extendDialog.open || askDialog.open) return;
  if (mode === "edit" || mode === "reference" || (isComfyVideo() && mode === "generate")) drop.classList.add("drag");
});
document.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("drag");
  if (askDialog.open) return;
  if (extendDialog.open) {
    addExtensionPhotos([...event.dataTransfer.files]);
    return;
  }
  if (mode !== "edit" && mode !== "reference" && !(isComfyVideo() && mode === "generate")) return;
  addFiles(event.dataTransfer.files);
});

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function jobLine(job) {
  if (job.status === "queued") {
    const n = job.queue_position == null ? 0 : job.queue_position;
    return "queued (" + n + " ahead)";
  }
  if (job.status === "running") return "running";
  return job.status || "waiting";
}

function shortId(id) {
  return (id || "").slice(0, 10);
}

async function waitJob(id, onStatus) {
  const deadline = Date.now() + JOB_WAIT_MS;
  for (;;) {
    const res = await fetch("/v1/jobs/" + id);
    const job = await res.json().catch(() => null);
    if (res.status === 404) {
      throw new Error((job && job.error && job.error.message) || "job not found");
    }
    if (!job) throw new Error(res.statusText);
    onStatus(jobLine(job));
    if (job.status === "succeeded") {
      if (job.kind === "video") {
        if (!job.result) throw new Error("job succeeded without output");
        return job;
      }
      if (!job.result || !job.result.data || !job.result.data[0]) {
        throw new Error("job succeeded without output");
      }
      return job;
    }
    if (job.status === "failed") {
      throw new Error((job.error && job.error.message) || "job failed");
    }
    if (job.status === "cancelled") {
      throw new Error("job was cancelled");
    }
    if (Date.now() >= deadline) {
      throw new Error("timed out waiting for job");
    }
    await sleep(1000);
  }
}

function showPreview(job) {
  if (!job || job.status !== "succeeded" || !job.result) return;
  currentJobId = job.id;
  extendPrompt = job.prompt || job.result?.data?.[0]?.revised_prompt || "";
  extendVideo.hidden = !(job.stack === '10eros-max-turbo-beta7' && job.kind === 'video' && job.result.source_id && job.result.checkpoint_id);
  reextendVideo.hidden = extendVideo.hidden || !job.parent_job_id;
  reextendVideo.dataset.parent = job.parent_job_id || "";
  reextendVideo.dataset.instruction = job.continuation_prompt || "";
  const chain = document.getElementById('download-chain');
  chain.hidden = !(job.kind === 'video' && job.result.source_id);
  chain.href = `/v1/jobs/${job.id}/chain`;
  extendVideo.dataset.parent = job.id;
  if (job.kind === "video") {
    showVideo(job.id, job.result, job.filename_stem);
    revised.textContent = job.continuation_prompt || job.prompt || job.result?.data?.[0]?.revised_prompt || '';
  }
  else showImage(job.id, job.result, job.filename_stem);
}

function showImage(jobId, json, filenameStem) {
  document.getElementById('video-frame-strip').hidden = true;
  if (resultUrl) {
    URL.revokeObjectURL(resultUrl);
    resultUrl = null;
  }
  previewMp4 = "";
  const jpegHref = "/v1/jobs/" + jobId + "/jpeg";
  const stem = filenameStem || "";
  resultImg.classList.remove("playable");
  resultImg.hidden = false;
  resultImg.src = jpegHref;
  downloadJpeg.href = jpegHref;
  downloadPng.href = "/v1/jobs/" + jobId + "/png";
  downloadPng.hidden = false;
  downloadMp4.hidden = true;
  if (stem) {
    downloadJpeg.download = stem + ".jpg";
    downloadPng.download = stem + ".png";
  }
  revised.textContent = (json && json.data && json.data[0] && json.data[0].revised_prompt) || "";
  resultEl.hidden = false;
}

async function showVideoAncestry(jobId) {
  const strip = document.getElementById('video-frame-strip');
  strip.dataset.job = jobId;
  strip.textContent = 'Loading clip history…';
  strip.hidden = false;
  try {
    const response = await fetch(`/v1/jobs/${jobId}/ancestors`);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error?.message || response.statusText);
    if (strip.dataset.job !== jobId || strip.hidden) return;
    strip.replaceChildren();
    data.data.forEach((clip, depth) => {
      const row = document.createElement('section');
      const heading = document.createElement('div');
      heading.className = 'video-chain-label';
      const relation = depth === 0 ? 'Selected clip' : !clip.parent_job_id ? 'Root' : depth === 1 ? 'Parent' : `Ancestor ${depth}`;
      heading.textContent = clip.id;
      heading.title = `${relation} · ${clip.id}`;
      const frames = document.createElement('div'); frames.className = 'video-chain-frames';
      ['Start', '33%', '67%', 'End'].forEach((label, index) => {
        const frame = document.createElement('figure');
        const image = document.createElement('img');
        image.src = `/v1/jobs/${clip.id}/frame/${index}`;
        image.alt = `${relation}: ${label} frame`; image.loading = 'lazy';
        image.title = `${relation} · ${label}`;
        if (depth === 0) {
          image.classList.add('playable');
          image.tabIndex = 0;
          image.setAttribute('role', 'button');
          image.setAttribute('aria-label', `Play selected clip from preview: ${label}`);
          image.onclick = openVideoPlayer;
          image.onkeydown = event => {
            if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); openVideoPlayer(); }
          };
        }
        const unavailable = document.createElement('span');
        unavailable.className = 'video-frame-unavailable';
        unavailable.textContent = `${label} · unavailable`;
        unavailable.hidden = true;
        image.onerror = () => { image.hidden = true; unavailable.hidden = false; };
        frame.append(image, unavailable); frames.append(frame);
      });
      row.append(frames, heading); strip.append(row);
    });
    if (data.missing_parent) {
      const note = document.createElement('p'); note.textContent = 'Earlier ancestor record unavailable.'; strip.append(note);
    }
  } catch (error) {
    if (strip.dataset.job === jobId && !strip.hidden) strip.textContent = error.message;
  }
}

function showVideo(jobId, json, filenameStem) {
  showVideoAncestry(jobId);
  if (resultUrl) {
    URL.revokeObjectURL(resultUrl);
    resultUrl = null;
  }
  const jpegHref = "/v1/jobs/" + jobId + "/jpeg";
  const mp4Href = "/v1/jobs/" + jobId + "/video";
  const stem = filenameStem || "";
  previewMp4 = mp4Href;
  resultImg.classList.add("playable");
  resultImg.hidden = false;
  resultImg.src = jpegHref;
  resultVideo.autoplay = false;
  resultVideo.pause();
  resultVideo.removeAttribute("src");
  resultVideo.poster = jpegHref;
  downloadJpeg.href = jpegHref;
  downloadJpeg.download = stem ? stem + ".jpg" : "poster.jpg";
  downloadPng.hidden = true;
  downloadMp4.hidden = false;
  downloadMp4.href = mp4Href;
  downloadMp4.download = stem ? stem + ".mp4" : "flux3.mp4";
  revised.textContent = (json && json.data && json.data[0] && json.data[0].revised_prompt) || "";
  resultEl.hidden = false;
}

function openVideoPlayer() {
  if (!previewMp4) return;
  resultVideo.autoplay = false;
  resultVideo.preload = "metadata";
  resultVideo.poster = resultImg.src;
  resultVideo.src = previewMp4;
  resultVideo.pause();
  resultVideo.addEventListener("loadedmetadata", () => resultVideo.pause(), { once: true });
  if (typeof videoDialog.showModal === "function") videoDialog.showModal();
}

resultImg.addEventListener("click", () => {
  if (resultImg.classList.contains("playable")) openVideoPlayer();
});
videoDialog.addEventListener("close", () => {
  resultVideo.pause();
  resultVideo.removeAttribute("src");
});

async function cancelJob(id) {
  const res = await fetch("/v1/jobs/" + id, { method: "DELETE" });
  const json = await res.json().catch(() => null);
  if (!res.ok) {
    showError((json && json.error && json.error.message) || res.statusText);
  }
}

function selectRecent(id) {
  previewPinned = true;
  openJob(id);
}

async function openJob(id) {
  const res = await fetch("/v1/jobs/" + id);
  const job = await res.json().catch(() => null);
  if (!res.ok) {
    showError((job && job.error && job.error.message) || "job not found");
    return;
  }
  if (job.status !== "succeeded" || !job.result) {
    showError(job.status === "failed" && job.error ? job.error.message : job.status);
    return;
  }
  hideError();
  showPreview(job);
  renderLists(window._jobsCache || []);
}

function renderLists(jobs) {
  // Preserve the hold target while polling refreshes the job list.
  if (recentHold) return;
  window._jobsCache = jobs;
  const active = jobs.filter((j) => j.status === "running" || j.status === "queued");
  active.sort((a, b) => {
    if (a.status === "running" && b.status !== "running") return -1;
    if (b.status === "running" && a.status !== "running") return 1;
    return (a.queue_position || 0) - (b.queue_position || 0);
  });
  queueEl.innerHTML = "";
  for (const job of active) {
    const li = document.createElement("li");
    if (job.status === "running") li.classList.add("running");
    const line = shortId(job.id) + " " + job.kind + " · " + job.stack + " · " + jobLine(job);
    li.appendChild(document.createTextNode(line + " "));
    if (job.status === "queued") {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = "Cancel";
      btn.addEventListener("click", () => cancelJob(job.id));
      li.appendChild(btn);
    }
    queueEl.appendChild(li);
  }
  const done = jobs.filter((j) => j.status === "succeeded" || j.status === "failed" || j.status === "cancelled");
  galleryEl.innerHTML = "";
  for (const job of done) {
    if (hiddenRecent.has(job.id)) continue;
    const li = document.createElement("li");
    const expanded = galleryExpanded.has(job.id);
    if (job.id === currentJobId) li.classList.add("current");
    if (expanded) li.classList.add("expanded");
    if (job.status === "succeeded") {
      const img = document.createElement("img");
      img.alt = "recent";
      img.src = "/v1/jobs/" + job.id + "/jpeg";
      img.addEventListener("click", (event) => {
        event.stopPropagation();
        selectRecent(job.id);
      });
      li.appendChild(img);
      li.addEventListener("click", () => selectRecent(job.id));
    } else {
      const slot = document.createElement("div");
      slot.className = "slot";
      li.appendChild(slot);
    }
    const texts = document.createElement("div");
    texts.className = "texts";
    const promptText = job.prompt || "";
    const promptArea = selectableArea(
      job.status === "succeeded" ? promptText : promptText + " · " + job.status
    );
    texts.appendChild(promptArea);
    if (expanded && job.status === "succeeded" && job.revised_prompt) {
      texts.appendChild(selectableArea(job.revised_prompt));
    }
    li.appendChild(texts);
    const actions = document.createElement('div');
    actions.className = 'recent-actions';
    actions.appendChild(expandButton(expanded, () => {
      if (galleryExpanded.has(job.id)) galleryExpanded.delete(job.id);
      else galleryExpanded.add(job.id);
      renderLists(window._jobsCache || []);
    }));
    actions.appendChild(recentRemoveButton(job.id));
    li.appendChild(actions);
    galleryEl.appendChild(li);
    if (expanded) {
      texts.querySelectorAll("textarea").forEach(fitTextarea);
    }
  }
  const latest = done.find((j) => j.status === "succeeded");
  const inflight = jobs.some((j) => j.id === currentJobId && (j.status === "queued" || j.status === "running"));
  if (!previewPinned && latest && latest.id !== currentJobId && !inflight) openJob(latest.id);
}

async function pollJobs() {
  try {
    const res = await fetch("/v1/jobs");
    if (!res.ok) return;
    const body = await res.json();
    const jobs = body.data || [];
    const snap = JSON.stringify(jobs);
    if (window._jobsSnap === snap) return;
    window._jobsSnap = snap;
    renderLists(jobs);
  } catch {
    /* keep last list */
  }
}

pollJobs();
setInterval(pollJobs, 1000);

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (jobInFlight || !serverReachable || !appliedStackId) return;
  const model = appliedStackId;
  const prompt = document.getElementById("prompt").value.trim();
  if (!prompt) {
    showError("prompt is required");
    return;
  }
  if (mode === "edit") {
    if (!refFiles.length) {
      showError("at least one image is required");
      return;
    }
    if (refFiles.length > stackForm.max_edit_images) {
      showError("at most " + stackForm.max_edit_images + " images");
      return;
    }
  }
  if (isReferenceMode() && !refFiles.length) {
    showError("drop at least one still for Reference");
    return;
  }
  hideError();
  previewPinned = false;
  lockRun(2000);
  statusEl.hidden = false;
  statusEl.textContent = isVideoStack() ? "queued…" : "queued…";
  const steps = Number(document.getElementById("steps").value);
  const seedRaw = seedValue();
  const lora = parseLora(document.getElementById("lora").value);
  const size = sizeValue();
  try {
    let res;
    if (isVideoStack()) {
      const frames = Number(framesEl.value);
      const selectedLora = selectedVideoLora();
      const videoLora = selectedLora ? `${selectedLora.file}:${videoLoraStrengthEl.value}` : null;
      if (isReferenceMode()) {
        const data = new FormData();
        data.append("prompt", prompt);
        data.append("model", model);
        data.append("mode", "reference");
        if (size) data.append("size", size);
        if (steps) data.append("steps", String(steps));
        if (seedRaw !== "") data.append("seed", seedRaw);
        if (frames) data.append("video_frames", String(frames));
        if (videoLora) data.append("lora", videoLora);
        if (refinerEl.value) data.append("refiner", refinerEl.value);
        data.append("refiner_steps", refinerStepsEl.value);
        for (const file of refFiles) data.append("ref_image", file);
        res = await fetch("/v1/videos/generations", { method: "POST", body: data });
      } else if (isComfyVideo() && refFiles.length) {
        const data = new FormData();
        data.append("prompt", prompt);
        data.append("model", model);
        if (size) data.append("size", size);
        if (steps) data.append("steps", String(steps));
        if (seedRaw !== "") data.append("seed", seedRaw);
        if (frames) data.append("video_frames", String(frames));
        if (videoLora) data.append("lora", videoLora);
        if (refinerEl.value) data.append("refiner", refinerEl.value);
        data.append("refiner_steps", refinerStepsEl.value);
        data.append("first_frame", refFiles[0]);
        if (refFiles[1]) data.append("last_frame", refFiles[1]);
        res = await fetch("/v1/videos/generations", { method: "POST", body: data });
      } else {
        const body = { prompt, model };
        if (size) body.size = size;
        if (steps) body.steps = steps;
        if (seedRaw !== "") body.seed = Number(seedRaw);
        if (frames) body.video_frames = frames;
        if (videoLora) body.lora = videoLora;
        if (isComfyVideo()) body.refiner_steps = Number(refinerStepsEl.value);
        if (isComfyVideo() && refinerEl.value) body.refiner = refinerEl.value;
        res = await fetch("/v1/videos/generations", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });
      }
    } else if (mode === "generate") {
      const body = { prompt, model };
      if (size) body.size = size;
      if (steps) body.steps = steps;
      if (seedRaw !== "") body.seed = Number(seedRaw);
      if (lora.length) body.lora = lora;
      if (!negativeWrap.hidden) body.negative_prompt = negativeEl.value;
      res = await fetch("/v1/jobs/images/generations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
    } else {
      const data = new FormData();
      data.append("prompt", prompt);
      data.append("model", model);
      for (const file of refFiles) data.append("image", file);
      const invert = maskInvert;
      if (!strengthWrap.hidden) data.append("strength", strengthEl.value);
      if (size) data.append("size", size);
      if (steps) data.append("steps", String(steps));
      if (seedRaw !== "") data.append("seed", seedRaw);
      for (const item of lora) data.append("lora", item);
      if (!negativeWrap.hidden) data.append("negative_prompt", negativeEl.value);
      const blob = await maskPngBlob();
      if (blob) {
        data.append("mask", blob, "mask.png");
        data.append("inpainting_mask_invert", invert ? "true" : "false");
      }
      res = await fetch("/v1/jobs/images/edits", { method: "POST", body: data });
    }
    if (res.status === 503) {
      showError("model is still loading");
      return;
    }
    const json = await res.json().catch(() => null);
    if (res.status === 202) {
      currentJobId = json.id;
      statusEl.textContent = "queued";
      pollJobs();
      return;
    }
    if (!res.ok) {
      const msg = json && json.error && json.error.message ? json.error.message : res.statusText;
      showError(msg);
      return;
    }
    showImage(currentJobId, json, json.filename_stem);
  } catch (err) {
    showError(String(err && err.message ? err.message : err));
  } finally {
    if (statusEl.textContent === "queued" || statusEl.textContent === "queued…") {
      statusEl.hidden = true;
    }
  }
});
