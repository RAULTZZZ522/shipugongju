import { ScorePlayback } from "./playback.js";

const byId = (id) => document.getElementById(id);
const EDIT_MESSAGES = { "lyric-text": "已修改歌词。", chord: "已更换本小节的和弦。", raise: "已升高。", lower: "已降低。", undo: "已撤回。",
  "lyric-prev": "歌词已前移一个音。", "lyric-next": "歌词已后移一个音。" };

export function algorithmLabel(algorithm) {
  if (algorithm === "accuracy-v4") return "准确性优化版 v4";
  if (algorithm === "accuracy-v3") return "准确性优化版 v3";
  return algorithm === "accuracy-v2" ? "准确性优化版 v2" : "阶段 6";
}

function scoreSlot(token) {
  const parent = token.parentElement;
  if (parent.classList.contains("score-slot")) return parent;
  const slot = document.createElement("div");
  slot.className = "score-slot";
  token.replaceWith(slot);
  slot.append(token);
  return slot;
}

export class ScorePractice {
  constructor({ request, clock, onPlay, onSaved, stopChordPreview, backing }) {
    this.request = request;
    this.clock = clock;
    this.onSaved = onSaved;
    this.stopChordPreview = stopChordPreview;
    this.panel = byId("score-panel");
    this.measures = byId("measures");
    this.playback = new ScorePlayback(this.measures);
    this.phraseSelect = byId("practice-phrase");
    this.original = byId("result-original");
    this.audition = backing;
    this.mode = byId("audition-mode");
    this.audio = byId("practice-audio");
    this.lyricsButton = byId("identify-lyrics");
    this.refreshLyricsButton = byId("refresh-lyrics");
    this.players = [this.original, this.audition, this.audio];
    this.session = null;
    this.clip = null;
    this.lastPhraseMode = null;
    this.correction = byId("lyric-correction");
    this.panel.addEventListener("click", (event) => this.selectFromScore(event));
    this.lyricsButton.addEventListener("click", () => this.useLyrics());
    this.refreshLyricsButton.addEventListener("click", () => this.useLyrics(true));
    this.phraseSelect.addEventListener("change", () => this.select(this.phraseSelect.value, null));
    this.mode.addEventListener("change", () => {
      if (!this.session) return;
      const playing = !backing.paused;
      this.stopClip(true);
      this.updateAudition();
      this.followAudition();
      if (playing && backing.paused) backing.play();
    });
    backing.addEventListener("drumready", () => this.onSaved());
    backing.addEventListener("seeking", () => {
      if (this.session) {
        onPlay();
        this.pauseAll(backing);
        this.followAudition();
      }
    });
    byId("save-score-drums").onclick = () => this.saveDrums();
    for (const mode of ["original", "score", "note"]) {
      byId("listen-" + mode).addEventListener("click", () => this.playClip(mode));
    }
    for (const [id, action] of [["note-raise", "raise"], ["note-lower", "lower"], ["note-undo", "undo"],
      ["lyric-prev", "lyric-prev"], ["lyric-next", "lyric-next"]]) {
      byId(id).addEventListener("click", () => this.edit(action));
    }
    byId("practice-pause").addEventListener("click", () => this.togglePause());
    byId("practice-replay").addEventListener("click", () => this.playClip(this.lastPhraseMode));
    byId("retry-save").addEventListener("click", () => this.edit("save"));
    for (const player of this.players) {
      player.addEventListener("play", () => {
        if (!this.session || player.paused) return;
        onPlay();
        this.pauseAll(player);
        if (player === this.original) this.playback.follow(player, "source");
        else if (player === this.audition) this.followAudition();
        else this.playback.finishDrag();
      });
    }
    this.audio.addEventListener("playing", () => {
      if (!this.audio.paused && !this.audio.ended) this.setClipState("playing");
    });
    this.audio.addEventListener("pause", () => {
      if (this.audio.paused && !this.audio.ended && this.clip?.state === "playing") this.setClipState("paused");
    });
    this.audio.addEventListener("ended", () => {
      if (this.audio.ended) this.setClipState("ended");
    });
    this.audio.addEventListener("error", () => {
      if (this.audio.error) this.setClipState("error");
    });
  }

  get phrase() {
    return this.session?.score.phrases.find((item) => item.id === this.session.phraseId);
  }

  get note() {
    return this.session?.score.events.find((item) => item.id === this.session.noteId);
  }

  clear() {
    if (!this.session) return;
    this.stopChordPreview();
    this.session.lyricsRequest?.abort();
    this.correction.hidePopover();
    this.session = null;
    this.playback.clear();
    this.stopClip();
    this.panel.hidden = true;
    delete this.panel.dataset.jobId;
    this.audition.clear();
    this.original.pause();
    this.original.removeAttribute("src");
    this.original.load();
  }

  load(result, jobId) {
    this.clear();
    const { score } = result;
    this.session = { jobId, score, phraseId: score.phrases[0]?.id, noteId: null, lyricId: null,
      editing: false, showLyrics: true };
    const { key, meter, tempo, segment } = score;
    byId("score-song").textContent = score.source;
    byId("result-range").textContent = "原歌选段 " + this.clock(segment.start_s) + "–" + this.clock(segment.end_s);
    this.metric("score-key", "1 = " + key.do + " · " + key.tonic + (key.mode === "major" ? "大调" : "小调"), key.uncertain);
    this.metric("score-meter", meter.numerator + "/" + meter.denominator, meter.uncertain);
    this.metric("score-tempo", Math.round(tempo.bpm) + " 拍/分钟", tempo.uncertain);
    byId("score-info").open = false;
    byId("score-warnings").hidden = !score.review.length;
    this.phraseSelect.replaceChildren(...score.phrases.map((phrase, index) =>
      new Option("第 " + (index + 1) + " 句", phrase.id)));
    this.original.src = result.original_url;
    const player = byId("selection-guitar-player");
    byId("score-player-slot").append(player);
    player.hidden = false;
    this.audition.load(result);
    this.session.drumSettings = JSON.stringify(this.audition.settings);
    this.drumChanged();
    this.mode.hidden = !result.audition_modes?.timing;
    this.mode.value = score.default_audition || "score";
    this.applyVersion(result);
    this.followAudition();
    this.editMessage("");
    this.panel.dataset.jobId = jobId;
    this.panel.hidden = false;
    if (result.save.state === "saved") this.onSaved();
  }

  metric(id, text, uncertain) {
    const node = byId(id);
    node.textContent = text;
    if (uncertain) {
      const badge = document.createElement("span");
      badge.className = "review";
      badge.textContent = "估计";
      node.append(badge);
    }
  }

  applyVersion(result) {
    if (result.version < this.session.version || (result.version === this.session.version &&
        result.save.revision < this.session.snapshotRevision)) return;
    Object.assign(this.session, {
      score: result.score, version: result.version, canUndo: result.can_undo,
      undoLabel: result.undo_label, snapshotRevision: result.save.revision,
      lyrics: result.lyrics, lyricsCanUpdate: result.lyrics_can_update,
      auditionModes: result.audition_modes || { score: result.audition_url },
    });
    this.stopChordPreview();
    this.audition.updateHarmony(result);
    this.measures.innerHTML = result.measures_html;
    this.session.bars = [...this.measures.querySelectorAll(".measure")];
    this.audition.setMeasures(this.session.bars);
    this.playback.setScore(result.score);
    this.renderLyrics();
    byId("score-version").textContent = algorithmLabel(result.score.algorithm_version) + " · 改谱版次 " + result.version;
    this.updateAudition();
    this.updateSelection();
    this.rememberSave(result.save);
    this.showSave(this.session.save);
  }

  updateAudition() {
    const track = this.session.auditionModes[this.mode.value];
    if (this.audition.pianoUrl !== track) {
      this.audition.pause();
      this.audition.pianoUrl = track;
    }
  }

  drumChanged(message = "") {
    const session = this.session;
    const dirty = session.drumSettings !== JSON.stringify(this.audition.settings);
    const button = byId("save-score-drums");
    button.disabled = Boolean(session.drumSaving);
    button.hidden = !dirty && !session.drumSaving;
    byId("drum-save-status").textContent = session.drumSaving ? "正在保存配鼓…" :
      message || (dirty ? "配鼓尚未保存" : "");
  }

  async saveDrums() {
    const session = this.session;
    if (!session || session.drumSaving) return;
    const body = JSON.stringify(this.audition.settings);
    session.drumSaving = true;
    this.drumChanged();
    let message = "";
    try {
      const { save } = await this.request("/api/jobs/" + session.jobId + "/drums", {
        method: "POST", headers: { "Content-Type": "application/json" }, body,
      });
      if (this.session !== session) return;
      this.rememberSave(save);
      this.showSave(session.save);
      if (save.state === "saved") {
        session.drumSettings = body;
        if (JSON.stringify(this.audition.settings) === body) message = "配鼓已保存";
        this.onSaved();
      }
    } catch (error) {
      message = error.message;
    } finally {
      session.drumSaving = false;
      if (this.session === session) this.drumChanged(message);
    }
  }

  followAudition() {
    this.playback.follow(this.audition, this.mode.value === "timing" ? "source" : "score");
  }

  followPreview(audio, { start_s, end_s }) {
    if (this.session) this.playback.follow(audio, "source", { start: start_s, span: end_s - start_s });
  }

  releasePreview(audio) {
    if (this.playback.audio === audio) this.followAudition();
  }

  rememberSave(save) {
    // An older response can arrive after a newer save of the same score version.
    if (!this.session.save || save.revision >= this.session.save.revision) this.session.save = save;
  }

  showSave(save) {
    const status = byId("save-state");
    status.dataset.state = save.state;
    status.textContent = { saving: "正在保存…", saved: "已保存", failed: "保存失败" }[save.state];
    const message = byId("save-error");
    message.textContent = save.error || "";
    message.hidden = !save.error;
    byId("retry-save").hidden = save.state !== "failed";
  }

  showLyricsState() {
    const { lyrics, lyricsRequest, lyricsError, showLyrics } = this.session;
    this.lyricsButton.disabled = Boolean(lyricsRequest || this.session.editing);
    this.lyricsButton.textContent = lyricsRequest ? "正在识别歌词…" :
      lyrics ? (showLyrics ? "隐藏歌词" : "显示歌词") : "识别歌词";
    const chinese = ["zh", "yue"].includes(lyrics?.language);
    this.refreshLyricsButton.hidden = lyrics ? (chinese && !this.session.lyricsCanUpdate) : !lyricsError;
    this.refreshLyricsButton.disabled = this.lyricsButton.disabled;
    this.refreshLyricsButton.textContent = chinese ? "重新识别歌词" : "按中文重新识别";
    this.measures.toggleAttribute("data-show-lyrics", Boolean(lyrics && showLyrics));
    byId("lyric-editor").hidden = !(lyrics && showLyrics);
    const status = byId("lyric-status");
    const hints = lyrics ? ["点歌词可修改字词。"] : [];
    if (lyrics?.dropped) hints.push("有 " + lyrics.dropped + " 处歌词未排到谱上。");
    if (lyrics?.items.some((item) => item.uncertain)) hints.push("虚线标出了待确认的字词。");
    if (hints.length > 1) hints.push("可以听原唱核对。");
    status.textContent = lyricsError || (showLyrics ? hints.join("") : "");
    status.dataset.state = lyricsError ? "failed" : "";
  }

  renderLyrics() {
    const lyrics = this.session.lyrics;
    const vocalTimes = [];
    const scoreTimes = [];
    if (lyrics) {
      const notes = new Map();
      const lines = new Map();
      for (const token of this.measures.querySelectorAll(".token")) {
        const slot = scoreSlot(token);
        const line = slot.querySelector(".lyric-text") || document.createElement("span");
        line.className = "lyric-text";
        line.replaceChildren();
        line.removeAttribute("data-check");
        line.removeAttribute("title");
        slot.append(line);
        lines.set(token, line);
        const note = token.dataset.noteId;
        if (!note) continue;
        if (!notes.has(note)) notes.set(note, []);
        notes.get(note).push(token);
      }
      for (const item of lyrics.items) {
        const tokens = notes.get(item.note_id);
        if (!tokens?.length) continue;
        const noteStart = Number(tokens[0].dataset.scoreStartS);
        const noteLength = Number(tokens.at(-1).dataset.scoreEndS) - noteStart;
        const edited = item.syllables.some((word) => word.moved);
        item.syllables.forEach((syllable, index) => {
          const start = syllable.source_start_s;
          const end = syllable.source_end_s;
          const hasTime = Number.isFinite(start) && Number.isFinite(end);
          const scoreStart = noteStart + syllable.note_fraction * noteLength;
          const scoreEnd = noteStart + (item.syllables[index + 1]?.note_fraction ?? 1) * noteLength;
          const token = hasTime && !edited
            ? (index ? this.playback.tokenAtSource(tokens, start) : tokens[0])
            : tokens.findLast((part) => Number(part.dataset.scoreStartS) <= scoreStart) || tokens[0];
          const line = lines.get(token);
          const element = document.createElement("button");
          element.type = "button";
          element.className = "lyric-syllable";
          element.textContent = syllable.text;
          element.dataset.lyricId = syllable.id;
          element.dataset.lyricNote = item.note_id;
          element.setAttribute("aria-pressed", String(syllable.id === this.session.lyricId));
          element.toggleAttribute("data-check", syllable.uncertain);
          if (syllable.original_text) element.dataset.originalText = syllable.original_text;
          element.setAttribute("aria-controls", "lyric-correction");
          element.title = "修改“" + syllable.text + "”" +
            (syllable.original_text ? " · 原词“" + syllable.original_text + "”" : "") + (syllable.moved ? " · 已手动移动" : "") +
            (hasTime ? " · 原歌 " + this.clock(start) : "") +
            (syllable.uncertain ? " · 建议听原唱核对" : "");
          if (line.lastChild && !(/\p{Script=Han}$/u.test(line.lastChild.textContent) &&
              /^\p{Script=Han}/u.test(syllable.text))) line.append(" ");
          line.append(element);
          if (hasTime) vocalTimes.push({ element, start, end });
          scoreTimes.push({ element, start: scoreStart, end: scoreEnd });
        });
      }
    }
    this.playback.setLyrics(vocalTimes, scoreTimes);
    this.showLyricsState();
  }

  async useLyrics(chinese = false) {
    const session = this.session;
    if (!session || session.lyricsRequest || session.editing) return;
    if (session.lyrics && !chinese) {
      session.showLyrics = !session.showLyrics;
      session.lyricId = null;
      this.showLyricsState();
      this.updateSelection();
      return;
    }
    const pending = new AbortController();
    session.lyricsRequest = pending;
    session.lyricsError = "";
    this.showLyricsState();
    this.updateSelection();
    try {
      const url = "/api/jobs/" + session.jobId + "/lyrics" + (chinese ? "?language=zh" : "");
      const result = await this.request(url, { method: "POST", signal: pending.signal });
      if (this.session !== session) return;
      session.showLyrics = true;
      session.lyricId = null;
      this.applyVersion(result);
      if (result.save.state === "saved") this.onSaved();
    } catch (error) {
      if (this.session === session) session.lyricsError = error.message;
    } finally {
      if (this.session === session) {
        session.lyricsRequest = null;
        this.showLyricsState();
        this.updateSelection();
      }
    }
  }

  selectFromScore(event) {
    if (!this.session) return;
    const measure = event.target.closest(".measure");
    if (measure && this.audition.paused && event.target.closest(".token, .lyric-syllable, .drum-lane")) {
      const index = this.session.bars.indexOf(measure);
      this.audition.currentTime = this.audition.bars[index][0];
    }
    const lyric = event.target.closest("button[data-lyric-id]");
    if (lyric) {
      const note = lyric.dataset.lyricNote;
      const phrase = this.session.score.phrases.find((item) => item.note_ids.includes(note));
      this.select(phrase?.id, note, Number(lyric.dataset.lyricId));
      if (!this.session.editing && !this.session.lyricsRequest) this.correctLyric(lyric);
      return;
    }
    const note = event.target.closest("button[data-note-id]")?.dataset.noteId;
    if (note) {
      const phrase = this.session.score.phrases.find((item) => item.note_ids.includes(note));
      this.select(phrase?.id, note);
    }
  }

  correctLyric(button) {
    const form = this.correction;
    const input = byId("lyric-input");
    const save = byId("lyric-apply");
    const restore = byId("lyric-restore");
    const cancel = byId("lyric-cancel");
    const hint = byId("lyric-correction-hint");
    const original = button.dataset.originalText;
    const current = button.textContent;
    if (this.playback.audio && !this.playback.audio.paused) this.playback.audio.pause();
    this.stopChordPreview();
    input.value = current;
    input.disabled = restore.disabled = cancel.disabled = false;
    restore.hidden = !original;
    restore.textContent = original ? "填回“" + original + "”" : "";
    input.oninput = () => {
      const value = input.value.trim();
      save.disabled = !value || value === current;
      hint.textContent = value ? "最多 32 个字符，保留原音符和时间。" : "请输入修改后的歌词。";
      hint.classList.toggle("is-error", !value);
    };
    input.oninput();
    restore.onclick = () => {
      input.value = original;
      input.oninput();
      input.focus();
      input.select();
    };
    cancel.onclick = () => form.hidePopover();
    form.onsubmit = async event => {
      event.preventDefault();
      if (save.disabled || !button.isConnected || this.session.lyricId !== Number(button.dataset.lyricId)) return;
      input.disabled = restore.disabled = cancel.disabled = save.disabled = true;
      hint.textContent = "正在保存…";
      try {
        if (await this.edit("lyric-text", { lyric_text: input.value.trim() })) {
          form.hidePopover();
          this.measures.querySelector('.lyric-syllable[aria-pressed="true"]')?.focus({ preventScroll: true });
        }
      } catch (error) {
        if (!button.isConnected) return form.hidePopover();
        hint.textContent = error.message;
        hint.classList.add("is-error");
        input.disabled = restore.disabled = cancel.disabled = save.disabled = false;
        input.focus();
      }
    };

    // Place the editor beside the lyric even on a long, scrolled score.
    const position = () => {
      const rect = button.getBoundingClientRect();
      const top = rect.bottom + 8;
      const left = rect.left + (rect.width - form.offsetWidth) / 2;
      const view = window.visualViewport;
      const minY = (view?.offsetTop ?? 0) + 12;
      const maxY = minY + (view?.height ?? innerHeight) - 24 - form.offsetHeight;
      const y = top <= maxY ? top : rect.top - form.offsetHeight - 8;
      form.style.left = Math.max(12, Math.min(left, innerWidth - form.offsetWidth - 12)) + "px";
      form.style.top = Math.max(minY, Math.min(y, maxY)) + "px";
    };
    form.showPopover();
    position();
    input.focus({ preventScroll: true });
    input.select();
    const listeners = new AbortController();
    const options = { passive: true, signal: listeners.signal };
    window.addEventListener("scroll", position, options);
    window.visualViewport?.addEventListener("resize", position, options);
    window.visualViewport?.addEventListener("scroll", position, options);
    form.addEventListener("beforetoggle", () => listeners.abort(), { once: true });
  }

  select(phraseId, noteId, lyricId = null) {
    const samePhrase = this.session.phraseId === phraseId;
    if (!samePhrase || this.session.noteId !== noteId || this.session.lyricId !== lyricId) {
      this.session.phraseId = phraseId;
      this.session.noteId = noteId;
      this.session.lyricId = lyricId;
      this.stopClip(samePhrase);
      if (!this.session.editing) this.editMessage("");
    }
    this.updateSelection();
  }

  updateSelection() {
    const { editing, canUndo, lyricId } = this.session;
    let selected;
    for (const button of this.measures.querySelectorAll("button[data-lyric-id]")) {
      const active = Number(button.dataset.lyricId) === lyricId;
      button.setAttribute("aria-pressed", String(active));
      if (active) selected = button;
    }
    if (selected) {
      this.session.noteId = selected.dataset.lyricNote;
      this.session.phraseId = this.session.score.phrases.find((item) => item.note_ids.includes(this.session.noteId))?.id;
    }
    const { noteId } = this.session;
    const phrase = this.phrase;
    const note = this.note;
    this.phraseSelect.disabled = !phrase;
    if (phrase) this.phraseSelect.value = phrase.id;
    const notes = new Set(phrase?.note_ids);
    for (const button of this.measures.querySelectorAll("button[data-note-id]")) {
      button.toggleAttribute("data-in-phrase", notes.has(button.dataset.noteId));
      button.setAttribute("aria-pressed", String(button.dataset.noteId === noteId));
    }
    byId("practice-range").textContent = phrase ? this.sourceTime(phrase) : "";
    const detail = byId("score-selection");
    detail.textContent = note ? "已选音符 " + note.accidental + note.degree : "点一下谱上的数字。";
    detail.toggleAttribute("data-selected", Boolean(note));
    byId("note-raise").disabled = editing || !note || note.midi === 127;
    byId("note-lower").disabled = editing || !note || note.midi === 0;
    const notesInOrder = this.session.score.events.filter((event) => event.kind === "note");
    const index = selected ? notesInOrder.findIndex((event) => event.id === noteId) : -1;
    byId("lyric-selection").textContent = selected ? "已选“" + selected.textContent + "” · 第 " +
      (index + 1) + " 个音符" : "点歌词可改字或调整位置。";
    byId("lyric-prev").disabled = editing || Boolean(this.session.lyricsRequest) || index <= 0;
    byId("lyric-next").disabled = editing || Boolean(this.session.lyricsRequest) || index < 0 || index === notesInOrder.length - 1;
    byId("note-undo").disabled = editing || Boolean(this.session.lyricsRequest) || !canUndo;
    byId("note-undo").textContent = this.session.undoLabel || "撤回";
    byId("retry-save").disabled = editing;
    this.updatePlayback();
  }

  sourceTime(item) {
    return "原歌 " + this.clock(item.source_start_s) + "–" + this.clock(item.source_end_s);
  }

  pauseAll(except = null) {
    for (const player of this.players) {
      if (player === except) continue;
      if (player === this.audio && ["loading", "playing"].includes(this.clip?.state)) this.setClipState("paused");
      player.pause();
    }
  }

  stopClip(keepPhraseMode = false) {
    this.clip = null;
    if (!keepPhraseMode) this.lastPhraseMode = null;
    this.audio.pause();
    if (this.audio.hasAttribute("src")) {
      this.audio.removeAttribute("src");
      this.audio.load();
    }
    this.updatePlayback();
  }

  setClipState(state) {
    if (this.clip) {
      this.clip.state = state;
      this.updatePlayback();
    }
  }

  async playClip(mode) {
    if (!this.session || this.session.editing || !mode) return;
    const { jobId, version } = this.session;
    const item = mode === "note" ? this.note : this.phrase;
    if (!item) return;
    const audition = this.mode.value;
    const track = mode === "score" ? audition : mode;
    const path = mode === "note" ? "/notes/" + item.id + ".wav" : "/phrases/" + item.id + "/" + track + ".wav";
    const phraseName = this.phraseSelect.selectedOptions[0]?.text;
    const label = mode === "note" ? "音符 " + item.accidental + item.degree :
      phraseName + (mode === "original" ? "原唱" : "简谱");
    this.stopClip(true);
    if (mode !== "note") this.lastPhraseMode = mode;
    this.clip = { mode, label, state: "loading" };
    this.audio.src = "/media/jobs/" + jobId + path + "?v=" + version +
      (mode === "note" && audition === "timing" ? "&mode=timing" : "");
    await this.resumeClip();
  }

  async resumeClip() {
    const active = this.clip;
    this.setClipState("loading");
    try {
      await this.audio.play();
    } catch {
      if (this.clip === active && active.state !== "paused") this.setClipState("error");
    }
  }

  togglePause() {
    if (!this.clip) return;
    if (this.clip.state === "paused") this.resumeClip();
    else {
      this.setClipState("paused");
      this.audio.pause();
    }
  }

  updatePlayback() {
    const state = this.clip?.state;
    const busy = !this.session || this.session.editing;
    const phrase = this.phrase;
    const note = this.note;
    byId("listen-original").disabled = busy || !phrase;
    byId("listen-score").disabled = busy || !phrase;
    byId("listen-note").disabled = busy || !note;
    this.mode.disabled = busy;
    byId("backing-play").disabled = Boolean(this.session?.editing);
    byId("backing-preview").disabled = Boolean(this.session?.editing);
    for (const mode of ["original", "score"]) {
      byId("listen-" + mode).setAttribute("aria-pressed", String(this.clip?.mode === mode));
    }
    const pause = byId("practice-pause");
    pause.disabled = busy || !["playing", "paused", "loading"].includes(state);
    pause.textContent = state === "paused" ? "继续" : "暂停";
    byId("practice-replay").disabled = busy || !this.lastPhraseMode || !phrase;
    const prefixes = { loading: "正在载入", playing: "正在播放", paused: "已暂停", ended: "已播完", error: "试听失败" };
    const status = byId("practice-status");
    status.textContent = state ? prefixes[state] + " · " + this.clip.label : "";
    status.classList.toggle("is-error", state === "error");
  }

  editMessage(message, error = false) {
    const status = byId("edit-status");
    status.textContent = message;
    status.classList.toggle("is-error", error);
  }

  async edit(action, changes = {}) {
    const session = this.session;
    if (!session || session.editing) return;
    const url = "/api/jobs/" + session.jobId;
    const retrying = action === "save";
    session.editing = true;
    if (!retrying) {
      this.stopChordPreview();
      this.stopClip(true);
      this.audition.pause();
      this.editMessage("正在更新简谱。");
    }
    this.updateSelection();
    this.showLyricsState();
    this.showSave({ state: "saving" });
    try {
      const result = await this.request(url + (retrying ? "/save" : "/edit"), retrying ? { method: "POST" } : {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, ...changes, note_id: session.noteId, lyric_id: session.lyricId, version: session.version }),
      });
      if (this.session === session) {
        this.applyVersion(result);
        if (!retrying) this.editMessage(EDIT_MESSAGES[action]);
        if (result.save.state === "saved") this.onSaved();
        return true;
      }
    } catch (error) {
      if (this.session !== session) return;
      if (error.status === 409) {
        try {
          const latest = await this.request(url + "/score");
          if (this.session === session) {
            session.lyricId = null;
            this.applyVersion(latest);
          }
        } catch (refreshError) {
          error = refreshError;
        }
      }
      if (this.session === session) {
        if (retrying) {
          this.showSave({ state: "failed", error: error.message });
        } else {
          this.showSave(session.save);
          this.editMessage(error.message, true);
        }
        if (action === "chord" || action === "lyric-text") throw error;
      }
    } finally {
      if (this.session === session) {
        session.editing = false;
        this.updateSelection();
        this.showLyricsState();
      }
    }
  }
}
