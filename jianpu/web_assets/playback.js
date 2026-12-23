function scoreTimelines(measures, { events, segment }) {
  const marks = { source: [], score: [] };
  let index = 0;
  for (const element of measures.querySelectorAll(".token")) {
    const { startTick, durationTicks, scoreStartS, scoreEndS } = element.dataset;
    const tick = Number(startTick);
    const start = Number(scoreStartS);
    const end = Number(scoreEndS);
    if (end > start) marks.score.push({ start, end, element });

    while (index < events.length - 1 && tick >= events[index].start_tick + events[index].duration_ticks) index += 1;
    const event = events[index];
    const nextStart = events[index + 1]?.source_start_s ?? events[index + 2]?.source_start_s ?? segment.end_s;
    // Source rests fill the gap between recorded notes. A note can span several printed tokens.
    const first = event.source_start_s ?? events[index - 1]?.source_end_s ?? segment.start_s;
    const last = Math.min(event.source_end_s ?? nextStart, nextStart);
    const offset = Math.max(0, first - segment.start_s);
    const length = Math.min(segment.duration_s, last - segment.start_s) - offset;
    if (length <= 0) continue;
    const startFraction = (tick - event.start_tick) / event.duration_ticks;
    const endFraction = (tick + Number(durationTicks) - event.start_tick) / event.duration_ticks;
    marks.source.push({ start: offset + startFraction * length, end: offset + endFraction * length, element });
  }
  return {
    marks, origin: segment.start_s,
    byToken: {
      source: new Map(marks.source.map((mark) => [mark.element, mark])),
      score: new Map(marks.score.map((mark) => [mark.element, mark])),
    },
    duration: { source: segment.duration_s, score: marks.score.at(-1)?.end ?? segment.duration_s },
  };
}

function markerAt(marks, seconds) {
  let first = 0;
  let last = marks.length;
  while (first < last) {
    const middle = Math.floor((first + last) / 2);
    if (marks[middle].start <= seconds) first = middle + 1;
    else last = middle;
  }
  const mark = marks[first - 1];
  return mark && seconds < mark.end ? mark.element : null;
}

function closestAt(elements, x, y) {
  let nearest;
  for (const element of elements) {
    const box = element.getBoundingClientRect();
    const vertical = Math.max(0, box.top - y, y - box.bottom);
    const horizontal = Math.max(0, box.left - x, x - box.right);
    // Choose the visual row first, including the space between rows of the score.
    if (nearest && (vertical > nearest.vertical || (vertical === nearest.vertical && horizontal >= nearest.horizontal))) continue;
    nearest = { element, box, vertical, horizontal };
    if (!vertical && !horizontal) break;
  }
  return nearest;
}

export class ScorePlayback {
  constructor(measures) {
    this.measures = measures;
    this.target = null;
    this.timeline = null;
    this.marker = null;
    this.lyricMarker = null;
    this.lyricMarks = { source: [], score: [] };
    this.listeners = null;
    this.frame = null;
    this.drag = null;
    this.suppressClick = false;

    measures.addEventListener("pointerdown", (event) => {
      if (!event.isPrimary || event.button !== 0) return;
      this.suppressClick = false;
      if (event.target.closest("button[data-lyric-id], button[data-chord-audio], .chord-mix, .chord-change, .chord-diagram")) return;
      if (this.target) this.drag = { id: event.pointerId, x: event.clientX, y: event.clientY, moving: false };
    });
    window.addEventListener("pointermove", (event) => this.dragTo(event));
    const finishPointer = (event) => {
      if (event.pointerId === this.drag?.id) this.finishDrag(event.type === "pointerup");
    };
    window.addEventListener("pointerup", finishPointer);
    window.addEventListener("pointercancel", finishPointer);
    window.addEventListener("blur", () => this.finishDrag());
    measures.addEventListener("click", (event) => {
      if (this.suppressClick && event.detail) {
        this.suppressClick = false;
        event.preventDefault();
        event.stopPropagation();
      }
    }, { capture: true });
    measures.addEventListener("keydown", (event) => this.seekFromKey(event));
  }

  get audio() {
    return this.target?.audio;
  }

  get duration() {
    const { audio, mode, span } = this.target;
    return span ?? (Number.isFinite(audio.duration) ? audio.duration : this.timeline.duration[mode]);
  }

  setScore(score) {
    this.finishDrag();
    this.timeline = scoreTimelines(this.measures, score);
    this.setLyrics([], []);
  }

  tokenAtSource(tokens, seconds) {
    const time = seconds - this.timeline.origin;
    return tokens.findLast((token) => this.timeline.byToken.source.get(token)?.start <= time) ?? tokens[0];
  }

  setLyrics(vocalTimes, scoreTimes) {
    const origin = this.timeline.origin;
    const sorted = (marks) => marks.filter(({ start, end }) => end > start).sort((a, b) => a.start - b.start);
    this.lyricMarks = {
      source: sorted(vocalTimes.map(({ element, start, end }) => ({ element, start: start - origin, end: end - origin }))),
      score: sorted(scoreTimes),
    };
    this.refresh();
  }

  follow(audio, mode, { start = 0, span = null, offset = 0 } = {}) {
    if (this.audio !== audio) {
      this.detach();
      this.listeners = new AbortController();
      for (const event of ["play", "pause", "seeking", "seeked", "timeupdate", "durationchange", "emptied", "ended", "error"]) {
        audio.addEventListener(event, () => this.refresh(), { signal: this.listeners.signal });
      }
    }
    this.target = { audio, mode, start, span, offset };
    this.refresh();
  }

  detach() {
    this.listeners?.abort();
    this.listeners = null;
    if (this.frame !== null) cancelAnimationFrame(this.frame);
    this.frame = null;
    this.finishDrag();
  }

  clear() {
    this.detach();
    this.target = null;
    this.timeline = null;
    this.highlight(null);
    this.lyricMarks = { source: [], score: [] };
    this.highlightLyric(null);
    this.measures.removeAttribute("data-timed-lyrics");
  }

  dragTo(event) {
    const drag = this.drag;
    if (!drag || event.pointerId !== drag.id) return;
    const { clientX: x, clientY: y } = event;
    if (!drag.moving) {
      const dx = Math.abs(x - drag.x);
      const dy = Math.abs(y - drag.y);
      if (Math.hypot(dx, dy) < 5 || (event.pointerType === "touch" && dy >= dx)) return;
      drag.moving = true;
      this.suppressClick = true;
      this.measures.setPointerCapture(drag.id);
      this.measures.setAttribute("data-scrubbing", "");
      if (!this.audio.paused && !this.audio.ended) {
        drag.resumeTarget = this.target;
        this.audio.pause();
      }
    }

    const times = this.timeline.byToken[this.target.mode];
    const under = document.elementFromPoint(x, y)?.closest(".measure");
    const measure = under && this.measures.contains(under)
      ? under : closestAt(this.measures.children, x, y)?.element;
    const rail = measure?.querySelector(".drum-rail")?.getBoundingClientRect();
    if (rail && y >= rail.top && y <= rail.bottom) {
      const first = Number(measure.querySelector(".token").dataset.scoreStartS);
      const last = Number([...measure.querySelectorAll(".token")].at(-1).dataset.scoreEndS);
      const fraction = Math.max(0, Math.min(1, (x - rail.left) / Math.max(1, rail.width)));
      this.seek(first + (last - first) * fraction);
      return;
    }
    const tokens = Array.from(measure?.querySelectorAll(".token") ?? []).filter((token) => times.has(token));
    const hit = closestAt(tokens.length ? tokens : times.keys(), x, y);
    if (!hit) return;
    const mark = times.get(hit.element);
    const length = mark.end - mark.start;
    const fraction = Math.min(1, Math.max(0, (x - hit.box.left) / Math.max(1, hit.box.width)));
    this.seek(Math.min(mark.start + length * fraction, mark.end - Math.min(0.001, length / 2)));
  }

  finishDrag(resumePlayback = false) {
    if (!this.drag) return;
    const { id, resumeTarget } = this.drag;
    this.drag = null;
    this.measures.removeAttribute("data-scrubbing");
    if (this.measures.hasPointerCapture(id)) this.measures.releasePointerCapture(id);
    if (resumePlayback && resumeTarget && resumeTarget === this.target) {
      resumeTarget.audio.play().catch(() => this.refresh());
    }
  }

  seekFromKey(event) {
    if (event.target !== this.measures || !this.target || event.altKey || event.ctrlKey || event.metaKey) return;
    const { start, offset } = this.target;
    const time = this.audio.currentTime - start + offset;
    const positions = { ArrowLeft: time - 1, ArrowRight: time + 1, Home: offset, End: offset + this.duration };
    if (!Object.hasOwn(positions, event.key)) return;
    event.preventDefault();
    this.seek(positions[event.key]);
  }

  seek(seconds) {
    const { audio, start, offset } = this.target;
    if (audio.error) return;
    audio.currentTime = start + Math.max(0, Math.min(this.duration, seconds - offset));
    this.refresh();
  }

  highlight(marker) {
    if (this.marker === marker) return;
    this.marker?.removeAttribute("data-playback-position");
    marker?.setAttribute("data-playback-position", "");
    this.marker = marker;
  }

  highlightLyric(marker) {
    if (this.lyricMarker === marker) return;
    this.lyricMarker?.removeAttribute("data-lyric-position");
    marker?.setAttribute("data-lyric-position", "");
    this.lyricMarker = marker;
  }

  refresh() {
    if (!this.target || !this.timeline) return;
    const { audio, mode, start, offset } = this.target;
    const seconds = offset + Math.max(0, Math.min(this.duration, audio.currentTime - start));
    this.highlight(markerAt(this.timeline.marks[mode], seconds));
    const lyrics = this.lyricMarks[mode];
    this.measures.toggleAttribute("data-timed-lyrics", lyrics.length > 0);
    this.highlightLyric(markerAt(lyrics, seconds));
    if (this.frame === null && !audio.paused && !audio.ended && !audio.error) {
      this.frame = requestAnimationFrame(() => {
        this.frame = null;
        this.refresh();
      });
    }
  }
}
