import { DrumPlayer } from "./drum-player.js";
import { ChordPreview } from "./chord-preview.js";
import { algorithmLabel, ScorePractice } from "./practice.js";

const byId = (id) => document.getElementById(id);
const track = byId("source-audio");
const timeline = byId("timeline");
const waveform = byId("waveform");
const selectionChordAudio = byId("selection-chord-audio");
const saveSelectionButton = byId("save-selection-chords");
const inputs = { start: byId("start-time"), end: byId("end-time") };
const handles = { start: byId("start-handle"), end: byId("end-handle") };
const phaseText = {
  queued: "等待处理",
  decode: "正在截取选段",
  separate: "正在分离人声",
  transcribe: "正在识别主唱旋律",
  score: "正在排谱并识别各小节的和弦",
  complete: "简谱已生成",
};

let song = null;
let upload = null;
let selection = null;
let revision = 0;
let submitting = false;
let selectionChordRequest = null;
let selectionChordResult = null;
let previewEnd = null;
let playFrame = null;
let historyRevision = 0;
let openingHistoryId = null;
let deletingHistoryId = null;

const chordPreview = new ChordPreview(document.querySelector("main"), () => {
  track.pause();
  selectionChordAudio.pause();
  backing.pause();
  practice.pauseAll();
});

const practice = new ScorePractice({
  request,
  clock,
  onSaved: refreshHistory,
  stopChordPreview: () => chordPreview.stop(),
  onPlay: () => {
    chordPreview.stop();
    track.pause();
    selectionChordAudio.pause();
    backing.pause();
  },
});

const backing = new DrumPlayer(() => {
  chordPreview.stop();
  track.pause();
  selectionChordAudio.pause();
  practice.pauseAll();
}, () => {
  const result = selectionChordResult;
  if (!result) return;
  result.dirty = result.savedSettings !== JSON.stringify(backing.settings);
  if (result.saved && !result.saving) {
    selectionChordStatus(result.dirty ? "配鼓已调整，点「保存配鼓」可在下次练习时继续使用。" : "");
  }
  setControls();
}, clock);

function clock(seconds) {
  const value = Math.max(0, Math.round(seconds * 100));
  return String(Math.floor(value / 6000)).padStart(2, "0") + ":" +
    String(Math.floor(value / 100) % 60).padStart(2, "0") + "." +
    String(value % 100).padStart(2, "0");
}

async function request(url, options) {
  let response;
  try {
    response = await fetch(url, options);
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("连接不到本机服务。请确认启动窗口仍在运行。");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(data.error || "本机服务暂时无法处理，请重试。");
    error.status = response.status;
    throw error;
  }
  return data;
}

function trackMessage(message, error = false) {
  const node = byId("track-message");
  node.textContent = message;
  node.hidden = !message;
  node.classList.toggle("is-error", error);
}

function setControls() {
  for (const input of Object.values(inputs)) input.disabled = !song;
  byId("generate").disabled = !selection || submitting;
  byId("preview-selection").disabled = !selection;
  byId("identify-selection-chords").disabled = !selection || Boolean(selectionChordRequest || selectionChordResult?.saving);
  const result = selectionChordResult;
  saveSelectionButton.hidden = !result || (result.saved && !result.dirty && !result.saving);
  saveSelectionButton.disabled = Boolean(result?.saving);
  saveSelectionButton.textContent = result?.saving ? "正在保存…" : result?.saved ? "保存配鼓" : "保存这段";
}

function selectionChordStatus(message, state = "") {
  const status = byId("selection-chord-status");
  status.textContent = message;
  status.dataset.state = state;
}

function clearSelectionChords() {
  chordPreview.stop();
  selectionChordRequest?.abort();
  selectionChordRequest = null;
  selectionChordResult = null;
  backing.clear();
  byId("selection-chords").hidden = true;
  byId("selection-chord-list").replaceChildren();
  byId("selection-chord-source").hidden = true;
  selectionChordAudio.hidden = true;
  byId("selection-guitar-player").hidden = true;
  if (selectionChordAudio.hasAttribute("src")) {
    selectionChordAudio.pause();
    selectionChordAudio.removeAttribute("src");
    selectionChordAudio.load();
  }
  selectionChordStatus("");
}

function renderSelectionChords(result) {
  byId("selection-chord-list").innerHTML = result.measures_html;
  byId("selection-guitar-player").hidden = !result.guitar_url;
  if (result.guitar_url) {
    backing.load(result);
    selectionChordResult.savedSettings = JSON.stringify(backing.settings);
  }
  setControls();
  byId("selection-chords").hidden = false;
  const timingHint = result.chords?.estimated_bar_timing ? "这条旧记录缺少小节拍点，伴奏按等长小节播放。" : "";
  selectionChordStatus(result.chord_error || timingHint, result.chord_error ? "failed" : "");
}

async function identifySelectionChords() {
  if (!song || !selection || selectionChordRequest || selectionChordResult?.saving) return;
  clearSelectionChords();
  const pending = new AbortController();
  selectionChordRequest = pending;
  setControls();
  byId("selection-chords").hidden = false;
  selectionChordStatus("正在按小节识别和弦…", "loading");
  try {
    const result = await request("/api/selection/chords", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ song_id: song.id, ...selection }), signal: pending.signal,
    });
    if (selectionChordRequest !== pending) return;
    selectionChordResult = { id: result.id, saved: false };
    renderSelectionChords(result);
  } catch (error) {
    if (selectionChordRequest === pending) selectionChordStatus(error.message, "failed");
  } finally {
    if (selectionChordRequest === pending) {
      selectionChordRequest = null;
      setControls();
    }
  }
}

async function saveSelectionChords() {
  const result = selectionChordResult;
  if (!result || (result.saved && !result.dirty) || result.saving) return;
  const body = JSON.stringify(backing.settings);
  const updating = result.saved;
  result.saving = true;
  setControls();
  selectionChordStatus("正在保存…", "loading");
  try {
    const url = "/api/selection/chords/" + result.id + (updating ? "/drum-settings" : "");
    await request(url, { method: "POST", headers: { "Content-Type": "application/json" }, body });
    if (selectionChordResult === result) {
      result.saved = true;
      result.savedSettings = body;
      result.dirty = JSON.stringify(backing.settings) !== body;
      selectionChordStatus(result.dirty ? "有新的配鼓调整待保存。" : "已保存到练习历史。", "ready");
    }
    if (!updating) refreshHistory();
  } catch (error) {
    if (selectionChordResult === result) selectionChordStatus(error.message, "failed");
  } finally {
    if (selectionChordResult === result) {
      result.saving = false;
      setControls();
    }
  }
}

function discardTaskView() {
  revision += 1;
  submitting = false;
  openingHistoryId = null;
  byId("job-panel").hidden = true;
  practice.clear();
  byId("history-list").querySelector('[aria-current="true"]')?.removeAttribute("aria-current");
}

function resetSong() {
  song = null;
  selection = null;
  previewEnd = null;
  track.pause();
  track.removeAttribute("src");
  track.load();
  clearSelectionChords();
  discardTaskView();
  byId("drop-hint").hidden = false;
  byId("track-audio").hidden = true;
  byId("track-title").textContent = "导入歌曲";
  byId("track-meta").textContent = "WAV、MP3、M4A、FLAC、OGG";
  byId("choose-song").textContent = "选择音频";
  byId("selected-length").textContent = "等待导入";
  for (const input of Object.values(inputs)) {
    input.value = "";
    input.removeAttribute("aria-invalid");
    input.removeAttribute("max");
  }
  byId("range-error").hidden = true;
  setControls();
}

function showHistoryMessage(message, canRetry = false) {
  const status = byId("history-status");
  status.textContent = message;
  status.hidden = !message;
  byId("history-refresh").hidden = !canRetry;
}

function setHistoryControls() {
  for (const button of byId("history-list").querySelectorAll("button")) {
    button.disabled = button.dataset.deletePracticeId ? Boolean(deletingHistoryId) :
      button.dataset.practiceId === deletingHistoryId;
  }
}

async function refreshHistory(message = "") {
  const token = ++historyRevision;
  try {
    const { practices } = await request("/api/history");
    if (token !== historyRevision) return;
    const current = practice.session?.jobId ?? (selectionChordResult?.fromHistory ? selectionChordResult.id : null);
    const rows = practices.map((record) => {
      const row = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.className = "history-entry";
      button.dataset.practiceId = record.id;
      if (record.id === current) button.setAttribute("aria-current", "true");
      button.dataset.practiceKind = record.kind || "score";
      const title = document.createElement("span");
      title.className = "history-name";
      title.textContent = record.song_name;
      const range = document.createElement("span");
      range.className = "history-time";
      const description = record.kind === "chords" ? "伴奏和弦" :
        algorithmLabel(record.algorithm_version) + " · 改谱版次 " + record.version;
      range.textContent = clock(record.start_s) + "–" + clock(record.end_s) + " · " + description;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "history-delete";
      remove.dataset.deletePracticeId = record.id;
      remove.dataset.savedAt = record.saved_at;
      remove.textContent = "删除";
      remove.setAttribute("aria-label", "删除练习记录 " + record.song_name + " " + range.textContent);
      button.append(title, range);
      row.append(button, remove);
      return row;
    });
    byId("history-list").replaceChildren(...rows);
    setHistoryControls();
    showHistoryMessage(deletingHistoryId ? "正在删除练习记录…" : message || (rows.length ? "" : "暂无练习记录。"));
  } catch (error) {
    if (token === historyRevision) showHistoryMessage(error.message, true);
  }
}

async function openHistory(practiceId, kind) {
  if (upload) {
    upload.abort();
    upload = null;
  }
  resetSong();
  trackMessage("");
  const token = revision;
  openingHistoryId = practiceId;
  showHistoryMessage("正在打开练习…");
  try {
    const chordsOnly = kind === "chords";
    const url = chordsOnly ? "/api/selection/chords/" + practiceId : "/api/jobs/" + practiceId + "/score";
    const result = await request(url);
    if (token !== revision) return;
    if (chordsOnly) {
      const { song_name, selection: { start_s, end_s }, original_url } = result;
      selectionChordResult = { id: practiceId, saved: true, fromHistory: true };
      renderSelectionChords(result);
      const source = byId("selection-chord-source");
      source.textContent = song_name + " · 原歌 " + clock(start_s) + "–" + clock(end_s);
      source.hidden = false;
      selectionChordAudio.src = original_url;
      selectionChordAudio.hidden = false;
      byId("selection-chords").scrollIntoView({ block: "start" });
      refreshHistory();
    } else {
      practice.load(result, practiceId);
      practice.panel.scrollIntoView({ block: "start" });
    }
    showHistoryMessage("");
  } catch (error) {
    if (token === revision) showHistoryMessage(error.message, true);
  } finally {
    if (token === revision) openingHistoryId = null;
  }
}

async function deleteHistory(button) {
  if (deletingHistoryId) return;
  const { deletePracticeId: id, savedAt } = button.dataset;
  const row = button.closest("li");
  const title = row.querySelector(".history-name").textContent;
  const range = row.querySelector(".history-time").textContent;
  if (!window.confirm("删除这条练习记录？\n" + title + "\n" + range)) return;

  deletingHistoryId = id;
  setHistoryControls();
  showHistoryMessage("正在删除练习记录…");
  let message;
  let refresh;
  try {
    await request("/api/history/" + id, { method: "DELETE", headers: { "If-Match": '"' + savedAt + '"' } });
    if (practice.session?.jobId === id || openingHistoryId === id) {
      if (previewEnd !== null) track.pause();
      discardTaskView();
      setControls();
    }
    if (selectionChordResult?.id === id) {
      clearSelectionChords();
      setControls();
    }
    byId("history-list").querySelector(`button[data-delete-practice-id="${id}"]`)?.closest("li").remove();
    message = "已删除这条练习记录。";
    refresh = true;
  } catch (error) {
    message = error.message;
    refresh = error.status === 409;
  } finally {
    deletingHistoryId = null;
    setHistoryControls();
  }
  if (refresh) await refreshHistory(message);
  else showHistoryMessage(message);
}

async function importSong(file) {
  if (!file) return;
  if (upload) upload.abort();
  const controller = new AbortController();
  upload = controller;
  resetSong();
  trackMessage("正在读取 " + file.name);
  try {
    const imported = await request("/api/songs?name=" + encodeURIComponent(file.name), {
      method: "POST", headers: { "Content-Type": "application/octet-stream" },
      body: file, signal: controller.signal,
    });
    if (upload !== controller) return;
    song = imported;
    byId("track-title").textContent = song.name;
    byId("track-meta").textContent = "歌曲时长 " + clock(song.duration_s);
    byId("choose-song").textContent = "更换歌曲";
    byId("drop-hint").hidden = true;
    byId("track-audio").hidden = false;
    byId("play-duration").textContent = "/ " + clock(song.duration_s);
    inputs.start.value = "0";
    inputs.end.value = String(Math.min(30, song.duration_s));
    for (const input of Object.values(inputs)) input.max = String(song.duration_s);
    const labels = Array.from({ length: 5 }, (_, index) => {
      const label = document.createElement("span");
      label.textContent = clock(song.duration_s * index / 4).slice(0, -3);
      return label;
    });
    byId("ruler").replaceChildren(...labels);
    track.src = song.audio_url;
    updateSelection();
    updatePlayhead();
    trackMessage("");
  } catch (error) {
    if (upload === controller) trackMessage(error.message, true);
  } finally {
    if (upload === controller) upload = null;
  }
}

function updateSelection() {
  if (!song) return;
  const start = inputs.start.valueAsNumber;
  const end = inputs.end.valueAsNumber;
  let error = "";
  if (!Number.isFinite(start) || !Number.isFinite(end)) {
    error = "请输入选段起点和终点。";
  } else if (start < 0 || end < 0 || start > song.duration_s || end > song.duration_s) {
    error = "起点和终点须在歌曲时长内。";
  } else if (end <= start) {
    error = "选段为空。请把终点移到起点之后。";
  }
  const next = error ? null : { start_s: start, end_s: end };
  if (selection?.start_s !== next?.start_s || selection?.end_s !== next?.end_s) {
    if (previewEnd !== null) {
      previewEnd = null;
      track.pause();
    }
    clearSelectionChords();
    discardTaskView();
  }
  selection = next;

  for (const [which, value] of Object.entries({ start, end })) {
    inputs[which].setAttribute("aria-invalid", String(Boolean(error)));
    if (Number.isFinite(value)) {
      const bounded = Math.max(0, Math.min(value, song.duration_s));
      handles[which].style.left = (100 * bounded / song.duration_s) + "%";
      handles[which].setAttribute("aria-valuemax", String(song.duration_s));
      handles[which].setAttribute("aria-valuenow", String(bounded));
      handles[which].setAttribute("aria-valuetext", clock(bounded));
    }
  }
  const warning = byId("range-error");
  warning.textContent = error;
  warning.hidden = !error;
  const region = byId("selection-region");
  region.hidden = !selection;
  if (selection) {
    region.style.left = (100 * start / song.duration_s) + "%";
    region.style.width = (100 * (end - start) / song.duration_s) + "%";
  }
  byId("selected-length").textContent = selection ? "已选 " + clock(end - start) : "检查范围";
  setControls();
  drawWaveform();
}

function drawWaveform() {
  if (!song || !waveform.clientWidth) return;
  const scale = window.devicePixelRatio || 1;
  const width = Math.round(waveform.clientWidth * scale);
  const height = Math.round(waveform.clientHeight * scale);
  waveform.width = width;
  waveform.height = height;
  const context = waveform.getContext("2d");
  const bars = Math.min(song.peaks.length, Math.max(1, Math.floor(waveform.clientWidth / 3)));
  const step = width / bars;
  const maximum = Math.max(0.01, ...song.peaks);
  for (let index = 0; index < bars; index += 1) {
    const left = Math.floor(index * song.peaks.length / bars);
    const right = Math.floor((index + 1) * song.peaks.length / bars);
    const peak = Math.max(...song.peaks.slice(left, right)) / maximum;
    const magnitude = 1 + peak * height * 0.84;
    const time = (index + 0.5) / bars * song.duration_s;
    const inside = selection && selection.start_s <= time && time <= selection.end_s;
    context.fillStyle = inside ? "#ebbe77" : "#80a89b";
    context.fillRect(index * step, (height - magnitude) / 2, Math.max(1, step * 0.63), magnitude);
  }
}

function timeAt(clientX) {
  const bounds = timeline.getBoundingClientRect();
  return Math.max(0, Math.min(1, (clientX - bounds.left) / bounds.width)) * song.duration_s;
}

function moveHandle(which, time) {
  const other = inputs[which === "start" ? "end" : "start"].valueAsNumber;
  const limit = Number.isFinite(other) ? Math.max(0, Math.min(song.duration_s, other)) : null;
  const low = which === "end" ? (limit ?? 0) : 0;
  const high = which === "start" ? (limit ?? song.duration_s) : song.duration_s;
  inputs[which].value = String(Math.min(high, Math.max(low, Math.round(time * 100) / 100)));
  updateSelection();
}

function updatePlayhead() {
  if (!song) return;
  const time = Math.min(song.duration_s, track.currentTime);
  byId("playhead").style.left = (100 * time / song.duration_s) + "%";
  byId("play-time").textContent = clock(time);
}

function tickPlayback() {
  if (track.paused) return;
  stopAtPreviewEnd();
  updatePlayhead();
  if (!track.paused) playFrame = requestAnimationFrame(tickPlayback);
}

function stopAtPreviewEnd() {
  if (previewEnd !== null && !track.paused && track.currentTime >= previewEnd) {
    track.pause();
    track.currentTime = previewEnd;
  }
}

function endPreview() {
  previewEnd = null;
  practice.releasePreview(track);
}

async function playTrack(start, end = null) {
  const current = song;
  previewEnd = end;
  if (start !== null) track.currentTime = start;
  if (end === null) practice.releasePreview(track);
  else practice.followPreview(track, selection);
  try {
    await track.play();
  } catch (error) {
    if (current === song && previewEnd === end && error.name !== "AbortError") {
      endPreview();
      trackMessage("原音无法播放，请重新导入歌曲。", true);
    }
  }
}

function setPlaying(playing) {
  byId("play-symbol").textContent = playing ? "Ⅱ" : "▶";
  byId("play-song").setAttribute("aria-label", playing ? "暂停原音" : "播放原音");
  byId("preview-selection").textContent = playing && previewEnd !== null ? "暂停试听" : "试听选段";
}

function showJob(job) {
  const area = byId("job-panel");
  area.hidden = false;
  area.dataset.state = job.state;
  byId("job-status").textContent = job.state === "failed" ? job.error : phaseText[job.state];
  const steps = byId("job-steps");
  steps.hidden = job.state === "complete" && job.stages.length === 1;
  const failedStep = job.state === "failed" ? job.stages.at(-2) : null;
  for (const item of steps.children) {
    const step = item.dataset.step;
    if (step === failedStep) item.dataset.state = "failed";
    else if (step === job.state) item.dataset.state = "active";
    else item.dataset.state = job.stages.includes(step) ? "complete" : "waiting";
    if (item.dataset.state === "active") item.setAttribute("aria-current", "step");
    else item.removeAttribute("aria-current");
  }
}

async function submitSelection(event) {
  event.preventDefault();
  if (!song || !selection || submitting) return;
  const token = ++revision;
  const payload = { song_id: song.id, ...selection };
  practice.clear();
  submitting = true;
  setControls();
  showJob({ state: "queued", stages: [] });
  try {
    let job = await request("/api/jobs", {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
    });
    while (token === revision) {
      showJob(job);
      if (job.state === "failed") return;
      if (job.state === "complete") {
        const result = await request("/api/jobs/" + job.id + "/score");
        if (token === revision) {
          practice.load(result, job.id);
          if (previewEnd !== null) practice.followPreview(track, selection);
        }
        return;
      }
      await new Promise((resolve) => setTimeout(resolve, 400));
      if (token !== revision) return;
      job = await request("/api/jobs/" + job.id);
    }
  } catch (error) {
    if (token === revision) showJob({ state: "failed", stages: [], error: error.message });
  } finally {
    if (token === revision) {
      submitting = false;
      setControls();
    }
  }
}

const fileInput = byId("song-file");
byId("history-refresh").addEventListener("click", () => refreshHistory());
byId("history-list").addEventListener("click", (event) => {
  const remove = event.target.closest("button[data-delete-practice-id]");
  if (remove) {
    deleteHistory(remove);
    return;
  }
  const entry = event.target.closest("button[data-practice-id]");
  if (entry) openHistory(entry.dataset.practiceId, entry.dataset.practiceKind);
});
saveSelectionButton.addEventListener("click", saveSelectionChords);
refreshHistory();
byId("choose-song").addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => {
  const file = fileInput.files[0];
  fileInput.value = "";
  importSong(file);
});
const trackPanel = byId("track-panel");
trackPanel.addEventListener("dragover", (event) => {
  event.preventDefault();
  trackPanel.classList.add("is-dragging");
});
trackPanel.addEventListener("dragleave", (event) => {
  if (!trackPanel.contains(event.relatedTarget)) trackPanel.classList.remove("is-dragging");
});
trackPanel.addEventListener("drop", (event) => {
  event.preventDefault();
  trackPanel.classList.remove("is-dragging");
  importSong(event.dataTransfer.files[0]);
});
for (const input of Object.values(inputs)) input.addEventListener("input", updateSelection);
for (const [which, handle] of Object.entries(handles)) {
  handle.addEventListener("pointerdown", (event) => {
    if (song) handle.setPointerCapture(event.pointerId);
  });
  handle.addEventListener("pointermove", (event) => {
    if (song && handle.hasPointerCapture(event.pointerId)) moveHandle(which, timeAt(event.clientX));
  });
  handle.addEventListener("keydown", (event) => {
    if (!song) return;
    const current = inputs[which].valueAsNumber || 0;
    const step = event.shiftKey ? 5 : 1;
    const destinations = {
      Home: 0, End: song.duration_s,
      ArrowLeft: current - step, ArrowDown: current - step,
      ArrowRight: current + step, ArrowUp: current + step,
    };
    if (Object.hasOwn(destinations, event.key)) {
      event.preventDefault();
      moveHandle(which, destinations[event.key]);
    }
  });
}
timeline.addEventListener("click", (event) => {
  if (song && !event.target.closest(".range-handle")) {
    endPreview();
    track.currentTime = timeAt(event.clientX);
    setPlaying(!track.paused);
  }
});
new ResizeObserver(drawWaveform).observe(waveform);
byId("play-song").addEventListener("click", () => {
  if (track.paused) playTrack(null);
  else track.pause();
});
byId("preview-selection").addEventListener("click", () => {
  if (!selection) return;
  if (!track.paused && previewEnd !== null) {
    track.pause();
  } else {
    const resume = previewEnd !== null && track.currentTime >= selection.start_s && track.currentTime < selection.end_s;
    playTrack(resume ? null : selection.start_s, selection.end_s);
    setPlaying(!track.paused);
  }
});
track.addEventListener("play", () => {
  if (track.paused) return;
  chordPreview.stop();
  selectionChordAudio.pause();
  backing.pause();
  practice.pauseAll();
  setPlaying(true);
  playFrame = requestAnimationFrame(tickPlayback);
});
track.addEventListener("pause", () => {
  cancelAnimationFrame(playFrame);
  setPlaying(false);
});
track.addEventListener("seeked", updatePlayhead);
track.addEventListener("timeupdate", () => {
  stopAtPreviewEnd();
  updatePlayhead();
});
track.addEventListener("ended", () => {
  setPlaying(false);
});
track.addEventListener("error", () => {
  if (song) trackMessage("原音无法播放，请重新导入歌曲。", true);
});
selectionChordAudio.addEventListener("play", () => {
  if (selectionChordAudio.paused) return;
  chordPreview.stop();
  backing.pause();
  track.pause();
  practice.pauseAll();
});
byId("selection-form").addEventListener("submit", submitSelection);
byId("identify-selection-chords").addEventListener("click", identifySelectionChords);
