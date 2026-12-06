export class ChordPreview {
  constructor(root, beforePlay) {
    this.audio = new Audio();
    this.active = null;
    this.status = null;
    this.beforePlay = beforePlay;
    root.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-chord-audio]");
      if (button) this.toggle(button);
    });
    this.audio.addEventListener("ended", () => {
      if (this.audio.ended) this.stop();
    });
    this.audio.addEventListener("error", () => {
      if (this.active && this.audio.error) this.stop("试听失败，请再点一次。");
    });
  }

  async toggle(button) {
    const playingSame = this.active?.button === button;
    this.stop();
    if (playingSame) return;

    this.beforePlay();
    const active = { button };
    this.active = active;
    this.status = button.closest("[data-chord-preview-panel]").querySelector("[data-chord-preview-status]");
    button.setAttribute("aria-pressed", "true");
    this.status.textContent = "正在载入试听…";
    this.audio.src = button.dataset.chordAudio;
    try {
      await this.audio.play();
      if (this.active === active) this.status.textContent = "正在试听，再点一次可停止。";
    } catch {
      if (this.active === active) this.stop("试听失败，请再点一次。");
    }
  }

  stop(message = "") {
    if (this.active) {
      this.active.button.setAttribute("aria-pressed", "false");
      this.active = null;
      this.audio.pause();
      this.audio.removeAttribute("src");
      this.audio.load();
    }
    if (this.status) {
      this.status.textContent = message;
      if (!message) this.status = null;
    }
  }
}
