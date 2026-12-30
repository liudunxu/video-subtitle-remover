"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const player = $("#player");
const overlay = $("#overlay");
const coordinates = [...document.querySelectorAll("#coordinates input")];
const presets = {fast: "极速", balanced: "均衡", fine: "精细"};
const files = [];
const waiting = [];
let selected, active, service, apiKey = "";
let view = "original", localUrl, switchId = 0;
let drawing = false, dragStart, noticeTimer;

function notify(text) {
  clearTimeout(noticeTimer);
  $("#note").textContent = text;
  $("#note").hidden = false;
  noticeTimer = setTimeout(() => { $("#note").hidden = true; }, 5500);
}

function explanation(status, code) {
  if (code === "JOB_CANCELLED") return "任务已取消。";
  if (code === "QUEUE_EXPIRED") return "排队已超时，请稍后再提交。";
  if (code === "JOB_STORE_MISMATCH") return "服务工作目录已变化，请连接原服务查询。";
  if (code === "INVALID_RESULT") return "任务返回的文件地址无效，请核对服务版本和任务记录。";
  if (code === "RECEIVE_INTERRUPTED") return "上传未完成，请检查网络后重新提交。";
  return ({
    400: "请检查视频是否正常、坐标是否在画面内。",
    401: "需要有效的 API 密钥，请重新连接。",
    404: "找不到任务或文件，可能已过期。请核对服务地址和任务状态。",
    413: "视频超过上传限制，请裁剪视频或调整服务和代理的上传限制。",
    422: "未检测到字幕或视频解码失败，请检查画面和选区。抽样片段可能恰好没有字幕。",
    429: "服务队列已满，请稍后再提交。",
    507: "服务磁盘空间不足，请联系管理员清理。",
  })[status] || (status || code ? "服务处理失败，请核查任务记录。" : "无法连接服务，请检查网络。");
}

function connection(data, label) {
  service = data;
  $("#connect").textContent = label;
  $("#connect").classList.toggle("ready", !!service);
  refresh();
}

async function request(path, {method = "GET", job, body} = {}) {
  const headers = {};
  if (apiKey) headers.Authorization = "Bearer " + apiKey;
  if (job) headers["X-Job-Store-Id"] = job.store;
  if (body) headers["X-Job-Id"] = job.id;
  const response = await fetch(path, {
    method, headers, body, mode: "same-origin", redirect: "error", cache: "no-store",
    signal: AbortSignal.timeout(body ? 30 * 60 * 1000 : 30000),
  });
  const data = await response.json().catch(() => null);
  if (response.status === 401) {
    $("#key-info").textContent = apiKey ? "密钥无效，请重新输入。" : "此服务需要 API 密钥。密钥只在当前页面使用。";
    apiKey = "";
    connection(null, "需要密钥");
    $("#access").showModal();
  }
  if (!response.ok || !data?.ok) {
    throw {status: response.status, code: data?.error_code};
  }
  if (job && path.startsWith("/api/") && (data.job_id !== job.id || data.job_store_id !== job.store)) {
    throw {code: "JOB_STORE_MISMATCH"};
  }
  return {data, retry: Number(response.headers.get("Retry-After")) || service?.defaults?.poll_interval_seconds || 2};
}

async function connect() {
  $("#connect").disabled = true;
  try {
    const {data} = await request("/api/capabilities");
    if (!data.features?.async_jobs || !data.job_store_id) {
      connection(null, "服务不兼容");
      notify("工作台需要支持异步任务的服务，请更新服务端。");
      return;
    }
    connection(data, "已连接");
    runQueue();
  } catch (error) {
    if (error.status !== 401) {
      connection(null, "重新连接");
      notify(explanation(error.status, error.code));
    }
  } finally {
    $("#connect").disabled = false;
  }
}

$("#connect").onclick = connect;
$("#access form").onsubmit = event => {
  event.preventDefault();
  apiKey = $("#key").value.trim();
  $("#access").close();
  connect();
};
$("#access").onclose = () => { $("#key").value = ""; };
$('#access button[type="button"]').onclick = () => $("#access").close();
$("#help-button").onclick = () => $("#guide").showModal();
$("#guide button").onclick = () => $("#guide").close();

function settings(item) {
  const payload = {preset: item.preset, sub_area: item.area};
  if (item.sampling) payload.ocr_sample_step = Number(item.sampling);
  if (item.size) {
    if (item.preset === "fine") payload.glyph_ocr_max_side = Number(item.size);
    else [payload.subtitle_area_deviation_pixel, payload.subtitle_area_deviation_pixel_y] = item.size.split(",").map(Number);
  }
  return payload;
}

function advancedControls(preset, size = "") {
  const fine = preset === "fine";
  $("#rect-option").hidden = fine;
  $("#glyph-option").hidden = !fine;
  $("#padding").value = fine ? "" : size;
  $("#glyph-side").value = fine ? size : "";
}

function currentResult(item, result) {
  return result && result.settings === JSON.stringify(settings(item));
}

function needsOutput(item) {
  return !item.busy && !item.unresolved && !currentResult(item, item.output);
}

function refresh() {
  const locked = !!(selected?.busy || selected?.unresolved);
  const original = selected && view === "original" && player.videoWidth && !player.error;
  const manual = drawing || !!selected?.area;
  $("#config").disabled = $("#region").disabled = $("#reset").disabled = locked;
  $("#advanced fieldset").disabled = locked;
  $("#manual").disabled = !original;
  $("#manual").setAttribute("aria-pressed", manual);
  $("#automatic").setAttribute("aria-pressed", !manual);
  $("#coordinates").hidden = !manual || !original;
  $("#area-info").textContent = drawing ? "在画面上拖出字幕范围，或输入像素坐标" :
    selected?.area ? "已框选 · " + selected.area.join(" / ") + "（上 / 下 / 左 / 右）" :
    selected && view !== "original" ? "切回原片可手动框选字幕" : "处理时自动查找字幕位置";
  $("#submit").disabled = !service || !selected || locked || drawing;
  $("#preview").disabled = $("#submit").disabled || !service?.features.preview;
  $("#count").textContent = files.length;
  $("#empty").hidden = !!files.length;
  $("#batch").hidden = files.length < 2;
  $("#batch").disabled = !service || drawing || !files.some(needsOutput);
  $("#tabs").hidden = !selected?.preview && !selected?.output;
  for (const button of $("#tabs").children) {
    const name = button.dataset.view;
    button.hidden = name !== "original" && !(name === "output" ? selected?.output : selected?.preview);
    button.setAttribute("aria-pressed", view === name);
  }
  $("#toggle").disabled = drawing;
  $("#seek").disabled = drawing;
  overlay.classList.toggle("drawing", drawing);
  overlay.toggleAttribute("hidden", !original || !manual);
  if (!dragStart) rectangle(selected?.area);
}

function update(item, status, message = "", percent) {
  const row = item.row;
  if (status) {
    item.status = status;
    item.message = message;
    item.percent = percent;
  }
  row.classList.toggle("active", item === selected);
  row.classList.toggle("good", !!item.output && !item.busy);
  row.classList.toggle("warning", !!item.message);
  $(".profile", row).textContent = presets[item.preset];
  $(".status", row).textContent = item.status;
  $(".remove", row).hidden = !!item.busy;
  $(".retry", row).hidden = !!item.busy || !item.unresolved;
  $(".cancel", row).hidden = !item.busy || (item === active && !item.cancellable);
  $(".download", row).hidden = !item.output;
  const progress = $("progress", row);
  progress.hidden = !item.busy;
  if (Number.isFinite(item.percent)) progress.value = item.percent;
  else progress.removeAttribute("value");
  const stale = ["preview", "output"].filter(k => item[k] && !currentResult(item, item[k]));
  const hint = stale.length ? stale.map(k => k === "preview" ? "预览" : "成片").join("和") + "来自之前的设置。" : "";
  $(".message", row).hidden = !item.message && !hint;
  $(".message", row).textContent = [item.message, hint].filter(Boolean).join(" ");
  refresh();
}

// Keep the original local. Media requests use a short-lived, job-scoped cookie.
function authorize(job) {
  return request("/ui/jobs/" + job.id + "/authorize", {method: "POST", job});
}

async function download(item) {
  const result = item.output;
  try {
    await authorize(result);
    const anchor = document.createElement("a");
    anchor.href = result.url + "?download=1";
    anchor.download = item.file.name.replace(/\.[^.]+$/, "") + "_cleaned." + result.url.split(".").pop();
    anchor.click();
  } catch (error) {
    notify(explanation(error.status, error.code));
  }
}

const isSample = name => name === "before" || name === "preview";

// Keep the controls below the image so they never cover subtitles.
function timestamp(seconds) {
  if (player.duration < 60) return seconds.toFixed(2) + " 秒";
  return Math.floor(seconds / 60) + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");
}

function playbackTime() {
  if (!Number.isFinite(player.duration)) return;
  $("#seek").value = player.currentTime;
  $("#seek").setAttribute("aria-valuetext", timestamp(player.currentTime));
  $("#time").textContent = timestamp(player.currentTime) + " / " + timestamp(player.duration);
}

function playbackIcons() {
  const set = (selector, icon, label) => {
    $(selector + " use").setAttribute("href", "#" + icon);
    $(selector).setAttribute("aria-label", label);
    $(selector).title = label;
  };
  set("#toggle", player.paused ? "play" : "pause", player.paused ? "播放" : "暂停");
  set("#audio", player.muted ? "mute" : "sound", player.muted ? "取消静音" : "静音");
}

$("#toggle").onclick = player.onclick = () => {
  if (!player.paused) player.pause();
  else if (!drawing) player.play().catch(() => notify("无法播放，请检查视频格式和连接。"));
};
$("#seek").oninput = event => {
  player.currentTime = event.target.valueAsNumber;
  playbackTime();
};
$("#audio").onclick = () => { player.muted = !player.muted; };
$("#full").hidden = !document.fullscreenEnabled;
$("#full").onclick = () => document.fullscreenElement ? document.exitFullscreen() : $("#screen").requestFullscreen();
player.ontimeupdate = playbackTime;
player.onplay = player.onpause = player.onvolumechange = playbackIcons;

async function display(name, reset = false) {
  const token = ++switchId;
  const result = isSample(name) ? selected?.preview : selected?.output;
  if (name !== "original") {
    try {
      await authorize(result);
    } catch (error) {
      if (token === switchId) notify(explanation(error.status, error.code));
      return;
    }
    if (token !== switchId) return;
  }
  const time = !reset && isSample(view) === isSample(name) ? player.currentTime : 0;
  drawing = false;
  dragStart = null;
  view = name;
  player.pause();
  player.removeAttribute("src");
  if (localUrl) URL.revokeObjectURL(localUrl);
  localUrl = null;
  $("#unavailable").hidden = true;
  $("#playback").hidden = true;
  $("#drop").hidden = !!selected;
  player.hidden = !selected;
  $("#size").textContent = "";
  $("#filename").textContent = selected?.file.name || "MP4 · MOV · WebM · MKV";
  if (selected) {
    player.src = name === "original" ? (localUrl = URL.createObjectURL(selected.file)) :
      name === "before" ? result.before : result.url;
    player.onloadedmetadata = () => {
      const w = player.videoWidth, h = player.videoHeight;
      overlay.setAttribute("viewBox", "0 0 " + w + " " + h);
      $("#size").textContent = w + " × " + h;
      if (time && time < player.duration) player.currentTime = time;
      $("#playback").hidden = false;
      $("#seek").max = player.duration;
      $("#audio").hidden = isSample(view);
      playbackTime();
      playbackIcons();
      refresh();
    };
  }
  player.load();
  refresh();
}

player.onerror = () => {
  if (!selected || !player.hasAttribute("src")) return;
  drawing = false;
  player.hidden = true;
  $("#playback").hidden = true;
  $("#unavailable").hidden = false;
  $("#unavailable").textContent = view === "original" ?
    "浏览器无法播放此格式。仍可使用自动定位提交视频，或将视频转为 H.264 MP4 后再框选。" :
    "无法播放，请重新选择此画面以刷新授权，或下载成片在本地查看。";
  refresh();
};
for (const button of $("#tabs").children) button.onclick = () => display(button.dataset.view);

function select(item) {
  const old = selected;
  selected = item;
  if (item) {
    $('[value="' + item.preset + '"]').checked = true;
    $("#sampling").value = item.sampling;
    advancedControls(item.preset, item.size);
    fillCoordinates(item.area);
  }
  $("#coordinates").open = false;
  display("original", true);
  if (old) update(old);
  if (item) update(item);
}

function addFiles(list) {
  const preset = $("[name=preset]:checked").value;
  let first;
  for (const file of list) {
    if (!file.size || !(file.type.startsWith("video/") || /\.(mp4|mov|mkv|avi|webm|flv|ts|m4v)$/i.test(file.name))) {
      notify("已跳过空文件或无法识别的视频格式。");
      continue;
    }
    const row = $("#entry").content.firstElementChild.cloneNode(true);
    const item = {row, file, preset, sampling: $("#sampling").value, size: $("#padding").value || $("#glyph-side").value};
    $(".title", row).textContent = file.name;
    $(".pick", row).onclick = () => select(item);
    $(".remove", row).onclick = () => {
      const index = files.indexOf(item);
      files.splice(index, 1);
      row.remove();
      if (selected === item) select(files[index] || files.at(-1));
      else refresh();
    };
    $(".cancel", row).onclick = () => cancel(item);
    $(".retry", row).onclick = () => enqueue(item, item.unresolved);
    $(".download", row).onclick = () => download(item);
    $("progress", row).setAttribute("aria-label", file.name + " 的处理进度");
    files.push(item);
    first ||= item;
    $("#queue ul").append(row);
    update(item, "待处理");
  }
  if (first) select(first);
}

$("#choose").onclick = $("#append").onclick = () => $("#files").click();
$("#files").onchange = event => {
  addFiles(event.target.files);
  event.target.value = "";
};
document.ondragover = document.ondrop = event => event.preventDefault();
$("#stage").ondragover = () => $("#stage").classList.add("drag");
$("#stage").ondragleave = () => $("#stage").classList.remove("drag");
$("#stage").ondrop = event => {
  $("#stage").classList.remove("drag");
  addFiles(event.dataTransfer.files);
};

// The SVG and the video use the same centered, aspect-preserving transform.
function point(event) {
  const p = new DOMPoint(event.clientX, event.clientY).matrixTransform(overlay.getScreenCTM().inverse());
  return [Math.max(0, Math.min(player.videoWidth, Math.round(p.x))),
          Math.max(0, Math.min(player.videoHeight, Math.round(p.y)))];
}

function bounds(event) {
  const [x, y] = point(event), [a, b] = dragStart;
  return [Math.min(y, b), Math.max(y, b), Math.min(x, a), Math.max(x, a)];
}

function rectangle(area) {
  const rect = $("#selection");
  rect.toggleAttribute("hidden", !area);
  if (!area) return;
  const [top, bottom, left, right] = area;
  rect.setAttribute("x", left);
  rect.setAttribute("y", top);
  rect.setAttribute("width", right - left);
  rect.setAttribute("height", bottom - top);
}

function fillCoordinates(area) {
  coordinates.forEach((input, i) => { input.value = area?.[i] ?? ""; });
}

function setArea(area) {
  if (!selected) return;
  if (area) {
    const [top, bottom, left, right] = area;
    if (!area.every(Number.isInteger) || top < 0 || top >= bottom || bottom > player.videoHeight ||
        left < 0 || left >= right || right > player.videoWidth) {
      rectangle(selected.area);
      notify("请在画面内框选有效范围，上小于下、左小于右，坐标为整数。");
      return;
    }
  }
  selected.area = area;
  fillCoordinates(area);
  drawing = false;
  update(selected);
}

$("#config").onchange = event => {
  const preset = event.target.value;
  advancedControls(preset);
  if (!selected) return;
  selected.preset = preset;
  selected.size = "";
  update(selected);
};
$("#advanced").onchange = () => {
  if (!selected) return;
  selected.sampling = $("#sampling").value;
  selected.size = $("#padding").value || $("#glyph-side").value;
  update(selected);
};
$("#reset").onclick = () => {
  $('[value="balanced"]').checked = true;
  $("#sampling").value = "";
  advancedControls("balanced");
  if (selected) Object.assign(selected, {preset: "balanced", sampling: "", size: ""});
  setArea();
};
$("#automatic").onclick = () => setArea();
$("#manual").onclick = $("#coordinates").oninput = () => {
  player.pause();
  drawing = true;
  refresh();
};
$("#apply").onclick = () => setArea(coordinates.map(input => input.valueAsNumber));
overlay.onpointerdown = event => {
  if (!drawing || !event.isPrimary || event.button !== 0) return;
  dragStart = point(event);
  overlay.setPointerCapture(event.pointerId);
};
overlay.onpointermove = event => {
  if (dragStart && event.isPrimary) rectangle(bounds(event));
};
overlay.onpointerup = event => {
  if (!dragStart || !event.isPrimary) return;
  const area = bounds(event);
  dragStart = null;
  setArea(area);
};
overlay.onpointercancel = () => {
  dragStart = null;
  refresh();
};

function newJob(item, preview) {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  const id = [...bytes].map(n => n.toString(16).padStart(2, "0")).join("");
  return {id, store: service.job_store_id, preview, settings: JSON.stringify(settings(item))};
}

async function submit(item, job) {
  const payload = settings(item);
  if (job.preview) payload.preview = true;
  const form = new FormData();
  const ext = item.file.name.match(/\.[a-z0-9]{1,8}$/i)?.[0] || ".mp4";
  form.append("video", item.file, "input" + ext);
  form.append("payload", JSON.stringify(payload));
  return request("/api/jobs/remove-subtitle", {method: "POST", job, body: form});
}

function phase(data) {
  if (data.cancel_requested) return "正在取消";
  if (data.status === "receiving") return "接收中";
  if (data.status === "queued") return "服务排队中";
  if (data.stage === "sampling") return "抽取预览片段";
  if (data.stage === "area_detection") return "定位字幕区域";
  if (data.stage === "detector_peek" || data.phase?.startsWith("ocr")) return "识别字幕";
  return ({mask: "提取字形", sttn: "修复画面", stitch: "合并片段", finalize: "封装视频"})[data.phase] || "处理中";
}

function resultPath(job, url) {
  const prefix = "/download/" + job.id + "/";
  if (typeof url !== "string" || !url.startsWith(prefix) || !/^[A-Za-z0-9_-][A-Za-z0-9._-]{0,254}$/.test(url.slice(prefix.length))) {
    throw {code: "INVALID_RESULT"};
  }
  return url;
}

function complete(item, job, data) {
  if (data.status === "failed") {
    const {code, http_status} = data.error || {};
    const cancelled = code === "JOB_CANCELLED";
    update(item, cancelled ? "已取消" : "处理失败", cancelled ? "" : explanation(http_status, code));
    return;
  }
  if (data.status !== "succeeded") throw {code: "JOB_STATE_UNKNOWN"};
  job.url = resultPath(job, data.download_url);
  if (job.preview) job.before = resultPath(job, data.preview?.source_url);
  const name = job.preview ? "preview" : "output";
  item[name] = job;
  const skipped = data.processing?.skipped_reason === "no_editable_glyphs";
  update(item, job.preview ? "预览就绪" : "处理完成",
         skipped ? "未找到可擦除的字形，返回的是未修改的画面。请检查选区或切换均衡模式。" : "");
  if (selected === item) display(name);
}

// Submit one upload at a time. A lost response can only lead to a status query.
async function processItem(item) {
  const job = item.job;
  const lookup = () => request("/api/jobs/" + job.id, {job});
  let submitting = !item.unresolved;
  item.unresolved = null;
  update(item, submitting ? "上传中" : "查询中");
  try {
    let response = await (submitting ? submit(item, job) : lookup());
    submitting = false;
    while (!response.data.done) {
      const {data, retry} = response;
      const percent = data.status === "running" && data.percent > 0 ? data.percent : null;
      item.cancellable = !data.cancel_requested && ["queued", "running"].includes(data.status);
      const progress = Number.isFinite(percent) ? " " + Math.floor(percent) + "%" : "";
      update(item, phase(data) + progress);
      await new Promise(resolve => setTimeout(resolve, retry * 1000));
      response = await lookup();
    }
    complete(item, job, response.data);
  } catch (error) {
    const rejected = submitting && ([400, 401, 413, 422, 429, 507].includes(error.status) ||
      (error.status === 409 && error.code === "JOB_STORE_MISMATCH"));
    if (!rejected) item.unresolved = job;
    const hint = error.code === "JOB_STATE_UNKNOWN" ? "执行结果未知，请核查服务记录，避免重复处理。" :
      explanation(error.status, error.code);
    update(item, rejected ? "未提交" : "待核查", rejected ? hint : hint + " 任务 ID " + job.id + "，工作目录标识 " + job.store);
    // Stop the remaining batch when the service, credentials or capacity are uncertain.
    if (![400, 413, 422].includes(error.status)) {
      for (const other of waiting.splice(0)) {
        other.busy = false;
        update(other, other.unresolved ? "待核查" : "未提交", "队列中断，请检查服务后继续。");
      }
    }
  }
}

async function runQueue() {
  if (active) return;
  while (waiting.length && service) {
    active = waiting.shift();
    await processItem(active);
    active.busy = active.cancellable = false;
    update(active);
    active = null;
  }
}

function enqueue(item, job) {
  if (item.busy) return;
  item.job = job;
  item.busy = true;
  waiting.push(item);
  update(item, "本地等待");
  if (service) runQueue();
  else connect();
}

async function cancel(item) {
  if (item !== active) {
    waiting.splice(waiting.indexOf(item), 1);
    item.busy = false;
    update(item, item.unresolved ? "待核查" : "已取消");
    return;
  }
  const job = item.job;
  item.cancellable = false;
  update(item, "请求取消");
  try {
    await request("/api/jobs/" + job.id + "/cancel", {method: "POST", job});
  } catch {
    notify("未确认取消，结果以任务查询为准。");
  }
}

$("#preview").onclick = () => enqueue(selected, newJob(selected, true));
$("#submit").onclick = () => enqueue(selected, newJob(selected, false));
$("#batch").onclick = () => {
  for (const item of files.filter(needsOutput)) enqueue(item, newJob(item, false));
};
connect();
