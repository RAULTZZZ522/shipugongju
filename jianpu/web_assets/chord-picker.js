const byId = id => document.getElementById(id);
const kinds = { "": "大三和弦", m: "小三和弦", "7": "属七和弦", m7: "小七和弦",
  maj7: "大七和弦", sus4: "挂四和弦", sus2: "挂二和弦" };

function showShape(container, name) {
  container.querySelector("strong").textContent = name;
  container.querySelector("use").setAttribute("href", "#shape-" + name);
}

function installChordDetail() {
  const detail = byId("chord-detail");
  byId("detail-close").onclick = () => detail.close();
  detail.addEventListener("click", event => {
    if (event.target !== detail) return;
    const rect = detail.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right ||
        event.clientY < rect.top || event.clientY > rect.bottom) detail.close();
  });
  document.addEventListener("click", event => {
    const button = event.target.closest(".chord-diagram");
    if (!button || detail.open) return;
    const name = button.dataset.chord;
    const { position, notes } = byId("shape-" + name).dataset;
    showShape(detail, name);
    byId("detail-position").textContent = position;
    detail.querySelector("svg").setAttribute("aria-label", "六弦到一弦，" + notes);
    detail.showModal();
    detail.scrollTop = 0;
  });
}

// Auditions are isolated from the main transport. Only Apply can change a chart.
export function installChordPicker({ backing, request, busy, pause, apply }) {
  installChordDetail();
  const dialog = byId("chord-picker");
  const panel = byId("picker-panel");
  const status = byId("picker-status");
  const kind = byId("picker-kind");
  const current = byId("picker-current");
  const selected = byId("picker-selected");
  const confirm = byId("picker-apply");
  const reset = byId("picker-reset");
  const stop = byId("picker-stop");
  const hint = "点和弦即可试听，确认后才会换到谱上。";
  const clips = new Map();
  let catalog, state, audition;

  function silence() {
    if (audition) {
      for (const source of audition.sources) {
        source.onended = null;
        source.stop();
        source.disconnect();
      }
      for (const gain of audition.gains) gain.disconnect();
    }
    audition = null;
    stop.hidden = true;
    status.textContent = hint;
  }

  async function listen(name) {
    silence();
    const band = panel.querySelector("input:checked").value === "band";
    const { index } = state;
    const [start, end] = backing.bars[index];
    const rate = backing.chart.sample_rate;
    const frames = Math.min(15 * rate, Math.round((end - start) * rate));
    const sample = "/media/chord.wav?symbol=" + encodeURIComponent(name) + (band ? "&frames=" + frames : "");
    const play = { sources: [], gains: [] };
    audition = play;
    stop.hidden = false;
    status.textContent = "正在准备 " + name + "…";
    try {
      await backing.resumeContext();
      if (audition !== play) return;
      const withPiano = band && backing.pianoPart.checked && backing.pianoUrl;
      let warning = "";
      const [guitar, piano, drums] = await Promise.all([
        backing.buffer(sample, clips),
        withPiano ? backing.buffer(backing.pianoUrl) : null,
        band ? backing.drumBuffer().catch(() => { warning = "（鼓声暂不可用）"; return null; }) : null,
      ]);
      if (audition !== play) return;
      const when = backing.ctx.currentTime + 0.015;
      const duration = band ? Math.min(end - start, guitar.duration) : guitar.duration;
      function add(buffer, offset, level) {
        if (!buffer || buffer.duration <= offset) return;
        const gain = backing.ctx.createGain();
        gain.gain.value = level;
        gain.connect(backing.ctx.destination);
        play.gains.push(gain);
        const source = backing.source(buffer, gain, when, offset, offset + duration);
        play.sources.push(source);
        return source;
      }
      const scale = piano && drums && +backing.volume.value ? 0.79 : 1;
      const main = add(guitar, 0, piano ? 0.64 * scale : 1);
      add(piano, start, 0.70 * scale);
      add(drums, start, +backing.volume.value / 100 * scale);
      main.onended = () => { if (audition === play) silence(); };
      status.textContent = (band ? "本小节合听 · " : "单听吉他 · ") + name + warning;
    } catch (error) {
      if (audition !== play) return;
      silence();
      status.textContent = error.message || "试听失败，请重试。";
    }
  }

  function grid(id, symbols) {
    byId(id).replaceChildren(...symbols.map(name => {
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.symbol = name;
      button.textContent = name;
      button.onclick = () => choose(name);
      return button;
    }));
  }

  function mark() {
    for (const button of panel.querySelectorAll("[data-symbol]")) {
      button.setAttribute("aria-pressed", String(button.dataset.symbol === state.choice));
    }
    showShape(selected, state.choice);
    confirm.disabled = state.choice === state.current;
  }

  function browse() {
    grid("picker-notes", catalog.symbols.filter((_, i) => i % catalog.kinds.length === kind.selectedIndex));
    mark();
  }

  function choose(name, preview = true) {
    state.choice = name;
    const index = catalog.symbols.indexOf(name) % catalog.kinds.length;
    if (kind.selectedIndex !== index) {
      kind.selectedIndex = index;
      browse();
    } else mark();
    if (preview) listen(name);
  }

  document.addEventListener("click", async event => {
    const button = event.target.closest(".chord-change");
    if (!button || dialog.open || !backing.chart || busy()) return;
    const index = backing.elements.indexOf(button.closest(".measure, li"));
    if (index < 0 || !backing.bars[index]) return;
    pause();
    const chart = backing.chart;
    const measures = (chart.score || chart.chords || chart).measures;
    const measure = measures[index];
    const name = measure.chords[0];
    const original = measure.detected_chord || name;
    const opening = { index, number: measure.number, current: name, choice: name };
    state = opening;
    panel.disabled = true;
    byId("picker-title").textContent = "第 " + measure.number + " 小节 · 换和弦";
    showShape(current, name);
    showShape(selected, name);
    reset.hidden = original === name;
    reset.textContent = "选回 " + original;
    reset.title = "试听最初识别的和弦";
    reset.onclick = () => choose(original);
    status.textContent = "正在读取和弦…";
    dialog.showModal();
    dialog.scrollTop = 0;
    try {
      catalog ??= await request("/api/chords");
      if (state !== opening) return;
      kind.replaceChildren(...catalog.kinds.map((suffix, index) =>
        new Option(kinds[suffix] + " · " + catalog.symbols[index], suffix)));
      const counts = new Map();
      for (const { chords: [symbol] } of measures) counts.set(symbol, (counts.get(symbol) || 0) + 1);
      const frequent = [...counts.keys()].sort((a, b) => counts.get(b) - counts.get(a));
      grid("picker-song", frequent.slice(0, 6));
      kind.selectedIndex = -1;
      choose(name, false);
      panel.disabled = false;
      status.textContent = hint;
    } catch {
      if (state === opening) status.textContent = "无法读取和弦，请关闭后重试。";
    }
  });

  kind.onchange = browse;
  current.onclick = () => listen(state.current);
  selected.onclick = () => listen(state.choice);
  for (const radio of panel.querySelectorAll("input")) radio.onchange = () => listen(state.choice);
  stop.onclick = silence;
  byId("picker-cancel").onclick = byId("picker-close").onclick = () => dialog.close();
  dialog.oncancel = event => { if (state?.saving) event.preventDefault(); };
  dialog.onclose = () => {
    silence();
    clips.clear();
    if (state) backing.elements?.[state.index]?.querySelector(".chord-change")?.focus({ preventScroll: true });
    state = null;
  };
  confirm.onclick = async () => {
    if (!state || state.saving || state.current === state.choice) return;
    silence();
    state.saving = true;
    panel.disabled = byId("picker-close").disabled = true;
    status.textContent = "正在更换和弦…";
    try {
      if (await apply(state.number, state.choice, state.current)) dialog.close();
      else status.textContent = "请等待当前操作完成后再试。";
    } catch (error) {
      status.textContent = error.message || "更换失败，请重试。";
    } finally {
      state.saving = false;
      panel.disabled = byId("picker-close").disabled = false;
    }
  };
}
