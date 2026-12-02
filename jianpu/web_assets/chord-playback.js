export function chordLabel({ symbol, status }) {
  if (status === "none") return "无和弦";
  if (!symbol) return "待确认";
  return symbol + (status === "uncertain" ? "?" : "");
}

export function chordResultStatus(segments) {
  if (segments.every(({ status }) => status === "none")) return "这段没有检测到和弦。";
  const uncertain = segments.filter(({ status }) => status === "uncertain").length;
  return uncertain ? "有 " + uncertain + " 段待确认。" : "伴奏和弦识别完成。";
}

export function chordButton(index, text, className) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = className;
  button.dataset.chordIndex = index;
  button.textContent = text;
  return button;
}

export class ChordPlayback {
  constructor(root, panel, { clock, onPlay, onFollow, onClear }) {
    this.root = root;
    this.panel = panel;
    this.clock = clock;
    this.onPlay = onPlay;
    this.onFollow = onFollow;
    this.onClear = onClear;
    this.segments = [];
    this.baseUrl = "";
    this.index = -1;
    this.mode = null;
    this.state = "idle";
    this.attempt = 0;

    panel.append(document.getElementById("chord-audition-template").content.cloneNode(true));
    this.audio = panel.querySelector("audio");
    this.range = panel.querySelector("[data-chord-range]");
    this.radius = panel.querySelector("[data-chord-radius]");
    this.status = panel.querySelector("[data-chord-playback-status]");
    this.trackButtons = panel.querySelectorAll("[data-chord-track]");
    this.pauseButton = panel.querySelector("[data-chord-pause]");

    root.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-chord-index]");
      if (button) this.select(Number(button.dataset.chordIndex));
    });
    for (const button of this.trackButtons) {
      button.addEventListener("click", () => this.play(button.dataset.chordTrack));
    }
    this.radius.addEventListener("change", () => {
      const mode = this.mode;
      const playing = ["playing", "loading"].includes(this.state);
      this.resetAudio();
      this.updateSelection();
      if (playing) this.play(mode);
    });
    this.pauseButton.addEventListener("click", () => {
      if (this.state === "paused") this.play(this.mode, true);
      else this.pause();
    });

    this.audio.addEventListener("play", () => {
      if (this.mode && !this.audio.paused) {
        this.onPlay();
        this.setState("loading");
      }
    });
    this.audio.addEventListener("playing", () => {
      if (this.mode && !this.audio.paused) this.setState("playing");
    });
    this.audio.addEventListener("pause", () => {
      if (this.audio.paused && !this.audio.ended && ["loading", "playing"].includes(this.state)) {
        this.setState("paused");
      }
    });
    this.audio.addEventListener("ended", () => {
      if (this.mode && this.audio.ended) this.setState("ended");
    });
    this.audio.addEventListener("error", () => {
      if (this.mode && this.audio.error) this.setState("error");
    });
  }

  get segment() {
    return this.segments[this.index];
  }

  get clipRange() {
    const segment = this.segment;
    const seconds = Number(this.radius.value) / 1000;
    if (!segment || !seconds) return segment;
    return {
      source_start_s: Math.max(this.segments[0].source_start_s, segment.source_start_s - seconds),
      source_end_s: Math.min(this.segments.at(-1).source_end_s, segment.source_start_s + seconds),
    };
  }

  setTimeline(segments, baseUrl) {
    const previous = this.segment;
    const next = segments[this.index];
    if (this.baseUrl !== baseUrl || !next || previous?.source_start_s !== next.source_start_s ||
        previous?.source_end_s !== next.source_end_s) {
      this.resetAudio();
      this.index = segments.length ? 0 : -1;
    }
    this.segments = segments;
    this.baseUrl = baseUrl;
    this.updateSelection();
  }

  select(index) {
    if (!this.segments[index] || this.index === index) return;
    this.resetAudio();
    this.index = index;
    this.updateSelection();
  }

  clear() {
    this.setTimeline([], "");
  }

  resetAudio() {
    this.attempt += 1;
    this.state = "idle";
    this.mode = null;
    if (this.audio.hasAttribute("src")) {
      this.audio.pause();
      this.onClear?.(this.audio);
      this.audio.removeAttribute("src");
      this.audio.load();
    }
  }

  updateSelection() {
    const segment = this.segment;
    this.panel.hidden = !segment || !this.baseUrl;
    for (const button of this.root.querySelectorAll("button[data-chord-index]")) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.chordIndex) === this.index));
    }
    const range = this.clipRange;
    const cues = segment?.review_cues?.join("、");
    this.range.textContent = segment ? chordLabel(segment) +
      (Number(this.radius.value) ? " · 起点 " + this.clock(segment.source_start_s) + " · 试听 " : " · 原歌 ") +
      this.clock(range.source_start_s) + "–" + this.clock(range.source_end_s) + (cues ? " · " + cues : "") : "";
    this.setState(this.state);
  }

  setState(state) {
    this.state = state;
    for (const button of this.trackButtons) {
      button.setAttribute("aria-pressed", String(button.dataset.chordTrack === this.mode));
    }
    this.pauseButton.disabled = !["loading", "playing", "paused"].includes(state);
    this.pauseButton.textContent = state === "paused" ? "继续" : "暂停";
    const track = this.mode === "original" ? "原曲" : "伴奏";
    this.status.textContent = {
      loading: "正在加载" + track + "…",
      playing: "正在播放" + track,
      paused: "已暂停",
      ended: "已播完",
      error: track + "暂时无法播放，请重试。",
    }[state] ?? "";
    this.status.dataset.state = state === "error" ? "failed" : state;
  }

  pause() {
    if (!["loading", "playing"].includes(this.state)) return;
    this.attempt += 1;
    this.audio.pause();
    this.setState("paused");
  }

  async play(mode, resume = false) {
    const segment = this.segment;
    if (!segment || !this.baseUrl || !mode) return;
    const { audio } = this;
    const switching = this.mode && this.mode !== mode;
    const position = (resume || switching) && !audio.ended ? audio.currentTime : 0;
    const url = this.baseUrl + "/" + this.index + "/" + mode + ".wav" +
      (Number(this.radius.value) ? "?radius_ms=" + this.radius.value : "");
    const attempt = ++this.attempt;
    audio.pause();
    this.mode = mode;
    this.onPlay();
    this.setState("loading");
    try {
      if (audio.getAttribute("src") !== url || audio.error) audio.src = url;
      // The two recordings use the same samples of the original song's timeline.
      audio.currentTime = position;
      this.onFollow?.(audio, this.clipRange);
      await audio.play();
    } catch (error) {
      if (attempt === this.attempt) this.setState(error.name === "NotAllowedError" ? "paused" : "error");
    }
  }
}
