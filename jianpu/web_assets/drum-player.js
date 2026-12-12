const byId = id => document.getElementById(id);
const descriptions = {
  gentle: "每拍轻敲，小节开头稍重。", pop: "底鼓和军鼓交替，踩镲把每拍细分。",
  half_time: "军鼓落得更疏，歌曲保持原速。", driving: "反拍更清楚，小节末尾加一脚底鼓。",
};

// Both sources use the AudioContext clock; guitar never restarts for a drum change.
export class DrumPlayer {
  constructor(onStart, onChange, clock) {
    this.onStart = onStart;
    this.onChange = onChange;
    this.clock = clock;
    this.mode = byId("drum-mode");
    this.pattern = byId("drum-pattern");
    this.volume = byId("drum-volume");
    this.seek = byId("backing-position");
    this.status = byId("selection-guitar-status");
    this.ticket = 0;
    this.clear();
    this.mode.onchange = this.pattern.onchange = () => {
      this.describe();
      this.onChange();
      if (this.playing && !this.preview) this.switchDrums();
      else this.start(!this.loading || this.preview);
    };
    this.volume.oninput = () => {
      byId("drum-level").value = this.volume.value + "%";
      if (this.gain) this.gain.gain.setTargetAtTime(+this.volume.value / 100, this.ctx.currentTime, 0.012);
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
    };
    this.seek.onchange = () => {
      if (this.resumeAfterSeek) this.start(false);
    };
  }

  get settings() {
    return { mode: this.mode.value, pattern: this.pattern.value, volume: +this.volume.value };
  }

  load(result) {
    this.clear();
    this.chart = result;
    this.bars = (result.chords || result).strums.map(([, a, b]) => [a / result.sample_rate, b / result.sample_rate]);
    this.length = this.bars.at(-1)[1];
    const settings = result.drum_settings;
    this.mode.value = settings.mode === "original" && result.drum_mode !== "original" ? "auto" : settings.mode;
    this.pattern.value = settings.pattern;
    this.volume.value = settings.volume;
    this.describe();
    this.display();
  }

  describe() {
    const mode = this.mode.value;
    const recommendation = this.chart.drum_mode;
    this.mode.querySelector('[value="original"]').disabled = recommendation !== "original";
    byId("drum-pattern-field").hidden = mode !== "custom";
    this.volume.disabled = mode === "off";
    byId("drum-level").value = this.volume.value + "%";
    const auto = { original: "自动推荐沿用原曲鼓声。", quiet: "本段拍点依据较少，自动推荐纯吉他。",
      auto: "自动推荐跟随选段的拍点和力度。" };
    byId("drum-description").textContent = { auto: auto[recommendation] || "播放时分析原音。",
      custom: descriptions[this.pattern.value], original: "保留原曲鼓声中的切分和停顿。", off: "" }[mode];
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
    this.chart = null;
    this.position = 0;
    this.length = 0;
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
    this.cancelSwitch();
    this.stopDrum(this.drum);
    this.drum = null;
    this.status.textContent = "";
    if (this.chart) this.display();
  }

  async buffer(url) {
    const cache = this.buffers;
    if (!cache.has(url)) {
      // Only the guitar and the last two drum tracks need to stay decoded.
      if (cache.size >= 3) {
        const stale = [...cache.keys()].find(key => key !== this.chart.guitar_url);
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
    if (!chart.drum_mode && chart.original_url) {
      const response = await fetch("/api/selection/chords/" + chart.id + "?drums=1", { signal: this.requests.signal });
      if (!response.ok) throw Error("无法恢复原鼓信息，请重试。");
      chart.drum_mode = (await response.json()).drum_mode;
      if (chart !== this.chart) return null;
      this.describe();
    }
    if (mode === "auto" && chart.drum_mode === "quiet") return null;
    const url = new URL(chart.guitar_url, location.href);
    url.pathname = url.pathname.replace(/guitar\.wav$/, "drums.wav");
    url.searchParams.set("choice", mode === "custom" ? pattern : mode);
    return this.buffer(url.href);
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

  async start(preview) {
    if (!this.chart) return;
    this.pause();
    if (this.position >= this.length - 0.001) this.position = 0;
    this.preview = preview;
    this.loading = true;
    const ticket = this.ticket;
    this.onStart();
    this.display();
    this.status.textContent = "正在准备伴奏…";
    try {
      if (!this.ctx) {
        this.ctx = new AudioContext();
        this.gain = this.ctx.createGain();
        this.gain.connect(this.ctx.destination);
      }
      await this.ctx.resume();
      if (ticket !== this.ticket) return;
      let warning = "";
      const [guitar, percussion] = await Promise.all([this.buffer(this.chart.guitar_url), this.drumBuffer().catch(() => {
        warning = "鼓声暂时无法载入，先播放纯吉他。";
        return null;
      })]);
      if (ticket !== this.ticket) return;
      this.length = guitar.duration;
      const bar = this.barAt(this.position);
      const offset = preview ? bar[0] : this.position;
      this.previewStart = this.position;
      this.end = preview ? bar[1] : this.length;
      const when = this.ctx.currentTime;
      this.origin = when - offset;
      this.gain.gain.cancelScheduledValues(when);
      this.gain.gain.setValueAtTime(+this.volume.value / 100, when);
      this.drum = this.startDrum(percussion, when, offset);
      this.guitar = this.source(guitar, this.ctx.destination, when, offset, this.end);
      this.guitar.onended = () => this.pause();
      this.playing = true;
      this.loading = false;
      this.status.textContent = warning;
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
    this.pending = null;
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
      this.pending = { drum, when };
    } catch (error) {
      if (ticket === this.ticket) this.status.textContent = error.message || "鼓轨载入失败。";
    }
  }
}
