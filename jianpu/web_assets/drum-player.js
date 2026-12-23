const byId = id => document.getElementById(id);
const descriptions = {
  gentle: "每拍轻敲，小节开头稍重。", pop: "底鼓和军鼓交替，踩镲把每拍细分。",
  half_time: "军鼓落得更疏，歌曲保持原速。", driving: "反拍更清楚，小节末尾加一脚底鼓。",
  rock: "开头双踩底鼓，军鼓重拍清晰，适合有力的副歌。", dance: "每拍踩底鼓，踩镲落在反拍。",
  shuffle: "踩镲一长一短，军鼓穿插轻击。", funk: "底鼓避开部分正拍，配合切分和轻重交替的军鼓。",
  bossa: "轻柔底鼓搭配军鼓边击，适合木吉他弹唱。", hiphop: "宽松的半拍律动，小节末尾加入快速踩镲。",
};

// Older charts may only have synthetic hits. Derive their original-drum
// markers from the decoded stem, never from the recommended accompaniment.
function originalAccents(buffer, rate) {
  const hop = Math.round(buffer.sampleRate * 0.02);
  const levels = new Float32Array(Math.ceil(buffer.length / hop));
  let peak = 0;
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    const samples = buffer.getChannelData(c);
    for (let i = 0; i < levels.length; i++) {
      const end = Math.min(samples.length, (i + 1) * hop);
      let power = 0;
      for (let j = i * hop; j < end; j++) power += samples[j] ** 2;
      levels[i] = Math.max(levels[i], Math.sqrt(power / hop));
      peak = Math.max(peak, levels[i]);
    }
  }
  const accents = [];
  for (let i = 0; i < levels.length; i++) {
    if (levels[i] < Math.max(0.0008, peak * 0.1)) continue;
    if (levels[i] <= levels[i - 1] || levels[i] < levels[i + 1]) continue;
    const last = accents.at(-1);
    if (i - last < 4) {
      if (levels[i] > levels[last]) accents[accents.length - 1] = i;
    } else accents.push(i);
  }
  return accents.map(i => [Math.round(i * hop * rate / buffer.sampleRate), "original"]);
}

// Both sources use the AudioContext clock; guitar never restarts for a drum change.
export class DrumPlayer extends EventTarget {
  constructor(onStart, onChange, clock) {
    super();
    this.onStart = onStart;
    this.pianoPart = byId("play-piano");
    this.guitarPart = byId("play-guitar");
    this.drumPart = byId("play-drums");
    this.onChange = onChange;
    this.clock = clock;
    this.mode = byId("drum-mode");
    this.pattern = byId("drum-pattern");
    this.volume = byId("drum-volume");
    this.seek = byId("backing-position");
    this.status = byId("selection-guitar-status");
    this.addEventListener("drumchange", () => this.drawDrums());
    this.addEventListener("timeupdate", () => this.highlightBar());
    this.ticket = 0;
    this.clear();
    for (const part of [this.pianoPart, this.guitarPart, this.drumPart]) {
      part.onchange = () => {
        if (![this.pianoPart, this.guitarPart, this.drumPart].some(input => input.checked)) {
          part.checked = true;
          this.status.textContent = "请至少保留一个声部。";
          return;
        }
        this.status.textContent = "";
        if (part === this.drumPart) {
          this.describe();
          this.onChange();
          if (this.playing && part.checked && !this.drum) this.joinDrums();
          else if (this.loading) this.start(this.preview);
          else if (!part.checked) {
            this.ticket++;
            this.cancelSwitch();
            this.stopDrum(this.drum);
            this.drum = null;
            this.activeSettings = null;
          }
        }
        this.mix();
      };
    }
    this.mode.onchange = this.pattern.onchange = () => {
      this.describe();
      this.onChange();
      if (this.playing && !this.preview) this.switchDrums();
      else this.start(!this.loading || this.preview);
    };
    this.volume.oninput = () => {
      byId("drum-level").value = this.volume.value + "%";
      this.mix();
      this.onChange();
    };
    byId("backing-play").onclick = () => {
      if ((this.playing || this.loading) && !this.preview) this.pause();
      else this.start(false);
    };
    byId("backing-preview").onclick = () => {
      if (this.preview && (this.playing || this.loading)) this.pause();
      else this.start(true);
    };
    this.seek.oninput = () => {
      const resume = this.resumeAfterSeek || ((this.playing || this.loading) && !this.preview);
      const position = +this.seek.value;
      this.pause();
      this.resumeAfterSeek = resume;
      this.position = position;
      this.display();
      this.dispatchEvent(new Event("seeking"));
    };
    this.seek.onchange = () => {
      if (this.resumeAfterSeek) this.start(false);
    };
  }

  // Match the media interface used by score scrubbing and lyric highlighting.
  get paused() { return !this.playing && !this.loading; }
  get currentTime() { return this.now(); }
  get duration() { return this.length; }
  get ended() { return this.position >= this.length - 0.001 && this.paused; }
  play() { return this.start(false); }
  set currentTime(seconds) {
    const resume = !this.paused;
    this.pause();
    this.position = Math.max(0, Math.min(seconds, this.length));
    this.display();
    if (resume) this.play();
  }

  mix() {
    if (!this.ctx) return;
    const piano = this.pianoPart.checked, guitar = this.guitarPart.checked, drums = this.drumPart.checked;
    const level = drums ? +this.volume.value / 100 : 0;
    const scale = piano && guitar && level ? 0.79 : 1;
    const now = this.ctx.currentTime;
    const set = (node, value) => {
      node.gain.cancelScheduledValues(now);
      if (this.playing) node.gain.setTargetAtTime(value, now, 0.01);
      else node.gain.setValueAtTime(value, now);
    };
    set(this.pianoGain, piano ? (guitar ? 0.70 * scale : level ? 0.8 : 1) : 0);
    set(this.guitarGain, guitar ? (piano ? 0.64 * scale : 1) : 0);
    set(this.gain, level * scale);
  }

  get displayedDrums() {
    return this.playing && this.drumPart.checked && this.activeSettings ? this.activeSettings : this.settings;
  }

  get settings() {
    return { mode: this.drumPart.checked ? this.mode.value : "off", pattern: this.pattern.value, volume: +this.volume.value };
  }

  load(result) {
    this.clear();
    this.chart = result;
    this.bars = (result.chords || result).strums.map(([, a, b]) => [a / result.sample_rate, b / result.sample_rate]);
    this.length = this.bars.at(-1)[1];
    const settings = result.drum_settings;
    byId("piano-part").hidden = !result.score;
    this.pianoPart.checked = Boolean(result.score);
    this.guitarPart.checked = true;
    this.drumPart.checked = settings.mode !== "off";
    this.mode.value = settings.mode === "off" ? "auto" : settings.mode;
    this.pianoUrl = null;
    this.pattern.value = settings.pattern;
    this.volume.value = settings.volume;
    this.describe();
    this.display();
    this.dispatchEvent(new Event("loadedmetadata"));
  }

  updateHarmony(result) {
    // Keep the playhead, selected parts and any unsaved drum adjustments.
    const spans = chart => (chart.chords || chart).strums;
    const changed = spans(result).some(([name], i) => name !== spans(this.chart)[i]?.[0]);
    if (changed) {
      this.pause();
      this.buffers.delete(this.chart.guitar_url);
    }
    this.chart = result;
  }

  describe() {
    const mode = this.settings.mode;
    byId("drum-controls").hidden = mode === "off";
    const recommendation = this.chart.drum_mode;
    const original = recommendation === "original" ? "保留原曲鼓声中的切分和停顿。"
      : recommendation ? "未检测到明显原鼓，分离出的鼓声可能很轻或有停顿。可切换到自选鼓型。"
      : "播放时从保存的原音中提取鼓声。";
    byId("drum-pattern-field").hidden = mode !== "custom";
    this.volume.disabled = mode === "off";
    byId("drum-level").value = this.volume.value + "%";
    this.dispatchEvent(new Event("drumchange"));
    const auto = { original: "自动推荐沿用原曲鼓声。", quiet: "本段拍点依据较少，自动不加鼓。可切换到自选鼓型。",
      auto: "自动推荐跟随选段的拍点和力度。" };
    byId("drum-description").textContent = { auto: auto[recommendation] || "播放时分析原音。",
      custom: descriptions[this.pattern.value], original, off: "" }[mode];
  }

  setMeasures(elements) {
    this.elements = elements;
    elements.forEach((bar, index) => {
      const button = bar.querySelector(".chord-mix");
      if (!button) return;
      button.disabled = !this.bars[index];
      button.setAttribute("aria-label", "合听第 " + (index + 1) + " 小节所选声部");
      button.onclick = () => {
        if (byId("backing-preview").disabled) return;
        if (button.getAttribute("aria-pressed") === "true") this.pause();
        else this.start(true, index);
      };
    });
    this.drawDrums();
  }

  drawDrums() {
    const chart = this.chart;
    if (!chart || !this.elements) return;
    const { mode, pattern } = this.displayedDrums;
    const original = mode === "original" || (mode === "auto" && chart.drum_mode === "original");
    byId("drum-legend").hidden = mode === "off" || original;
    byId("original-legend").hidden = mode === "off" || !original;
    const hits = mode === "original" && chart.drum_mode !== "original"
      ? this.originalMarks || [] : chart.drum_marks[mode === "custom" ? pattern : "auto"] || [];
    let i = 0;
    for (const [index, bar] of this.elements.entries()) {
      bar.querySelector(".drum-lane")?.remove();
      if (mode === "off" || !this.bars[index]) continue;
      const [start, end] = this.bars[index];
      const lane = document.createElement("div");
      lane.className = "drum-lane";
      const rail = document.createElement("span");
      rail.className = "drum-rail";
      lane.append(original ? "原鼓" : "鼓点", rail);
      while (i < hits.length && hits[i][0] / chart.sample_rate < end) {
        const [frame, kit] = hits[i++];
        const t = frame / chart.sample_rate;
        if (t < start) continue;
        const dot = document.createElement("i");
        dot.className = kit === "rim" ? "snare" : kit;
        dot.style.left = (100 * (t - start) / (end - start)) + "%";
        dot.title = { kick: "底鼓", snare: "军鼓", rim: "军鼓边击", hat: "踩镲", original: "原鼓重音" }[kit];
        rail.append(dot);
      }
      if (!rail.childElementCount) rail.textContent = !chart.drum_mode && mode === "auto" ? "播放时分析" : "—";
      bar.append(lane);
    }
    this.highlightBar();
  }

  highlightBar() {
    if (!this.elements || !this.chart) return;
    const time = this.currentTime;
    const span = this.barAt(time);
    const bar = this.elements[this.bars.indexOf(span)];
    if (this.currentBar !== bar) {
      this.currentBar?.removeAttribute("data-current");
      this.currentBar?.querySelector(".chord-mix")?.setAttribute("aria-pressed", "false");
      this.currentBar = bar;
    }
    if (!bar) return;
    bar.toggleAttribute("data-current", !this.paused);
    bar.querySelector(".chord-mix")?.setAttribute("aria-pressed", String(this.preview && !this.paused));
    bar.style.setProperty("--bar-progress", Math.min(100, 100 * (time - span[0]) / (span[1] - span[0])) + "%");
  }

  async joinDrums() {
    const ticket = ++this.ticket;
    this.activeSettings = this.settings;
    this.dispatchEvent(new Event("drumchange"));
    this.status.textContent = "正在加入鼓点…";
    try {
      const buffer = await this.drumBuffer();
      if (ticket !== this.ticket) return;
      this.drum = this.startDrum(buffer, this.ctx.currentTime, this.now());
      this.status.textContent = buffer ? "" : "这段没有自动鼓点，可选自选鼓型。";
    } catch (error) {
      if (ticket === this.ticket) this.status.textContent = error.message;
    }
  }

  now() {
    return this.playing ? Math.min(this.end, this.ctx.currentTime - this.origin) : this.position;
  }

  barAt(position) {
    return this.bars.find(([a, b]) => a <= position && position < b) || this.bars.at(-1);
  }

  display() {
    const time = this.now();
    this.seek.max = this.length;
    this.dispatchEvent(new Event("timeupdate"));
    this.seek.value = time;
    byId("backing-time").value = this.clock(time) + " / " + this.clock(this.length);
    byId("backing-play").textContent = (this.playing || this.loading) && !this.preview ? "暂停" : "播放整段";
    byId("backing-preview").textContent = (this.playing || this.loading) && this.preview ? "停止试听" : "试听本小节";
  }

  clear() {
    this.pause();
    this.requests?.abort();
    this.requests = new AbortController();
    this.buffers = new Map();
    this.originalMarks = null;
    this.chart = null;
    this.position = 0;
    this.length = 0;
    this.bars = [];
    this.elements = null;
    this.currentBar = null;
    this.dispatchEvent(new Event("emptied"));
  }

  pause() {
    this.ticket++;
    this.resumeAfterSeek = false;
    if (this.playing) this.position = this.preview ? this.previewStart : this.now();
    this.loading = this.playing = false;
    cancelAnimationFrame(this.frame);
    if (this.guitar) {
      this.guitar.onended = null;
      this.guitar.stop();
      this.guitar.disconnect();
      this.guitar = null;
    }
    if (this.piano) {
      this.piano.onended = null;
      this.piano.stop();
      this.piano.disconnect();
      this.piano = null;
    }
    this.cancelSwitch();
    this.stopDrum(this.drum);
    this.drum = null;
    this.status.textContent = "";
    if (this.chart) {
      if (this.activeSettings && (this.settings.mode !== this.activeSettings.mode ||
          this.settings.pattern !== this.activeSettings.pattern)) this.dispatchEvent(new Event("drumchange"));
      this.activeSettings = null;
      this.display();
      this.dispatchEvent(new Event("pause"));
    }
  }

  async buffer(url, cache = this.buffers) {
    if (!cache.has(url)) {
      // Audition clips have their own small cache so they never evict a full drum track.
      const limit = cache === this.buffers ? (this.pianoUrl ? 4 : 3) : 6;
      if (cache.size >= limit) {
        const stale = [...cache.keys()].find(key => key !== this.chart.guitar_url && key !== this.pianoUrl);
        if (stale) cache.delete(stale);
      }
      const load = async () => {
        const response = await fetch(url, { signal: this.requests.signal });
        if (!response.ok) {
          const data = await response.json().catch(() => ({}));
          throw Error(data.error || "无法读取伴奏，请重试。");
        }
        return this.ctx.decodeAudioData(await response.arrayBuffer());
      };
      const promise = load().catch(error => {
        if (cache.get(url) === promise) cache.delete(url);
        throw error;
      });
      cache.set(url, promise);
    }
    return cache.get(url);
  }

  async drumBuffer() {
    const chart = this.chart;
    const { mode, pattern } = this.settings;
    if (mode === "off") return null;
    const needPlan = mode === "custom" ? !chart.drum_marks[pattern] : mode === "auto" && !chart.drum_mode;
    if (needPlan && chart.original_url) {
      const info = chart.score ? "/api/jobs/" + chart.id + "/drums" : "/api/selection/chords/" + chart.id + "?drums=1";
      const response = await fetch(info, { signal: this.requests.signal });
      if (!response.ok) throw Error("无法恢复原鼓信息，请重试。");
      const result = await response.json();
      chart.drum_mode = result.drum_mode;
      if (chart.score) chart.drum_marks.auto = result.marks;
      else chart.drum_marks = result.drum_marks;
      if (chart !== this.chart) return null;
      this.describe();
      this.dispatchEvent(new Event("drumready"));
    }
    if (mode === "auto" && chart.drum_mode === "quiet") return null;
    const url = new URL(chart.drum_url || chart.guitar_url, location.href);
    url.pathname = url.pathname.replace(/guitar\.wav$/, "drums.wav");
    const choice = mode === "custom" ? pattern : mode === "auto" && chart.drum_mode === "original" ? "original" : mode;
    url.searchParams.set("choice", choice);
    const buffer = await this.buffer(url.href);
    if (chart === this.chart && choice === "original" && chart.drum_mode !== "original" && !this.originalMarks) {
      this.originalMarks = originalAccents(buffer, chart.sample_rate);
      this.dispatchEvent(new Event("drumchange"));
    }
    return buffer;
  }

  source(buffer, destination, when, offset, end) {
    const source = this.ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(destination);
    source.start(when, offset, Math.min(end, buffer.duration) - offset);
    return source;
  }

  startDrum(buffer, when, offset) {
    if (!buffer || offset >= Math.min(this.end, buffer.duration)) return null;
    const gate = this.ctx.createGain();
    gate.connect(this.gain);
    return { source: this.source(buffer, gate, when, offset, this.end), gate };
  }

  stopDrum(drum) {
    if (!drum) return;
    drum.source.stop();
    drum.source.disconnect();
    drum.gate.disconnect();
  }

  resumeContext() {
    if (!this.ctx) {
      this.ctx = new AudioContext();
      this.gain = this.ctx.createGain();
      this.pianoGain = this.ctx.createGain();
      this.guitarGain = this.ctx.createGain();
      for (const gain of [this.gain, this.pianoGain, this.guitarGain]) gain.connect(this.ctx.destination);
    }
    return this.ctx.resume();
  }

  async start(preview, barIndex = null) {
    if (!this.chart) return;
    this.pause();
    if (this.position >= this.length - 0.001) this.position = 0;
    if (barIndex !== null) this.position = this.bars[barIndex][0];
    this.preview = preview;
    this.loading = true;
    const ticket = this.ticket;
    this.onStart();
    this.dispatchEvent(new Event("play"));
    this.display();
    this.status.textContent = this.chart.score && !this.chart.drum_mode && this.settings.mode === "auto"
      ? "首次分析旧谱鼓声，可能需要一些时间。选自选鼓型可直接试听。" : "正在准备播放…";
    try {
      await this.resumeContext();
      if (ticket !== this.ticket) return;
      let warning = "";
      const [guitar, piano, percussion] = await Promise.all([
        this.buffer(this.chart.guitar_url), this.pianoUrl ? this.buffer(this.pianoUrl) : null,
        this.drumBuffer().catch(error => {
          warning = error.message || "鼓声暂时无法载入，可切换到自选鼓型。";
          return null;
        }),
      ]);
      if (ticket !== this.ticket) return;
      this.length = Math.max(guitar.duration, piano?.duration || 0);
      if (!percussion && !this.guitarPart.checked && !this.pianoPart.checked) {
        throw Error(warning || "这段没有自动鼓点，请选择自选鼓型。");
      }
      const bar = this.barAt(this.position);
      const offset = preview ? bar[0] : this.position;
      this.previewStart = this.position;
      this.end = preview ? bar[1] : this.length;
      const when = this.ctx.currentTime;
      this.origin = when - offset;
      this.mix();
      this.activeSettings = this.settings;
      this.drum = this.startDrum(percussion, when, offset);
      if (offset < guitar.duration) this.guitar = this.source(guitar, this.guitarGain, when, offset, this.end);
      if (piano && offset < piano.duration) this.piano = this.source(piano, this.pianoGain, when, offset, this.end);
      const last = (piano?.duration || 0) > guitar.duration ? this.piano : this.guitar;
      last.onended = () => this.pause();
      this.playing = true;
      this.loading = false;
      this.status.textContent = warning;
      this.dispatchEvent(new Event("playing"));
      let nextUpdate = 0;
      const tick = (timestamp = 0) => {
        if (!this.playing) return;
        if (timestamp >= nextUpdate) {
          this.settleSwitch();
          this.display();
          nextUpdate = timestamp + 45;
        }
        this.frame = requestAnimationFrame(tick);
      };
      tick();
    } catch (error) {
      if (ticket !== this.ticket) return;
      this.pause();
      this.status.textContent = error.message || "伴奏暂时无法播放。";
    }
  }

  settleSwitch() {
    if (!this.pending || this.ctx.currentTime < this.pending.when) return;
    this.stopDrum(this.drum);
    this.drum = this.pending.drum;
    this.activeSettings = this.pending.settings;
    this.pending = null;
    this.dispatchEvent(new Event("drumchange"));
    this.status.textContent = "";
  }

  cancelSwitch() {
    this.settleSwitch();
    if (!this.pending) return;
    this.stopDrum(this.pending.drum);
    this.pending = null;
    if (this.drum) {
      this.drum.gate.gain.cancelScheduledValues(this.ctx.currentTime);
      this.drum.gate.gain.value = 1;
    }
  }

  async switchDrums() {
    const ticket = ++this.ticket;
    this.cancelSwitch();
    this.status.textContent = "下一小节切换";
    try {
      const buffer = await this.drumBuffer();
      if (ticket !== this.ticket) return;
      const now = this.now();
      const bar = this.bars.find(([start]) => start > now + 0.015);
      if (!bar) {
        this.status.textContent = "已到末小节，下次播放使用所选鼓型。";
        return;
      }
      const when = this.origin + bar[0];
      const drum = this.startDrum(buffer, when, bar[0]);
      this.drum?.gate.gain.setValueAtTime(0, when);
      this.pending = { drum, when, settings: this.settings };
    } catch (error) {
      if (ticket === this.ticket) this.status.textContent = error.message || "鼓轨载入失败。";
    }
  }
}
