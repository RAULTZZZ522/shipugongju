from __future__ import annotations

import base64
import subprocess
from html import escape
from pathlib import Path
from string import Template
from typing import Callable
from urllib.parse import quote

from imageio_ffmpeg import get_ffmpeg_exe

from .chords import measure_chord
from .fretboard import fretboard, fretboard_defs


def clock(seconds: float) -> str:
    minutes, centiseconds = divmod(round(seconds * 100), 6000)
    return f"{minutes:02d}:{centiseconds / 100:05.2f}"


def audio_player(label: str, audio, sample_rate: int) -> str:
    channels = audio.shape[1] if audio.ndim == 2 else 1
    command = [
        get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
        "-f", "f32le", "-ar", str(sample_rate), "-ac", str(channels), "-i", "pipe:0",
        "-c:a", "libvorbis", "-q:a", "3", "-f", "ogg", "pipe:1",
    ]
    encoded = subprocess.run(command, input=audio.astype("<f4", copy=False).tobytes(), capture_output=True)
    if encoded.returncode != 0 or not encoded.stdout:
        raise ValueError("无法生成内嵌试听。请检查项目使用的 FFmpeg。")
    data = base64.b64encode(encoded.stdout).decode("ascii")
    return (
        f'<div class="player"><h3>{label}</h3>'
        f'<audio controls preload="metadata" aria-label="{label}" src="data:audio/ogg;base64,{data}"></audio></div>'
    )


def duration_values(ticks: int, rest: bool, quarter: int = 4):
    simple = {quarter >> index for index in range(quarter.bit_length())}
    choices = sorted(simple | {3 * value // 2 for value in simple if value % 2 == 0}, reverse=True)
    while ticks > 0:
        if ticks in choices:
            value = ticks
        elif ticks >= quarter:
            value = quarter if rest else ticks - ticks % quarter
        else:
            value = next(value for value in choices if value <= ticks)
        yield value
        ticks -= value


def octave_dots(octave: int, upper: bool) -> str:
    count = max(0, octave if upper else -octave)
    return '<span class="octave" aria-hidden="true">' + '<i></i>' * count + '</span>'


def number_token(
    event: dict, start: int, ticks: int, *, interactive: bool = False, quarter: int = 4,
    time_at_tick: Callable[[int], float] | None = None,
) -> str:
    rest = event["kind"] == "rest"
    accidental = event.get("accidental", "")
    degree = event.get("degree", 0)
    octave = event.get("octave", 0)
    unit = ticks * 2 // 3
    dotted = ticks % 3 == 0 and 2 <= unit <= quarter and (unit & (unit - 1)) == 0
    base = unit if dotted else ticks
    lines = max(0, quarter.bit_length() - base.bit_length())
    extension = "·" if dotted else "–" * max(0, ticks // quarter - 1)
    css = "token"
    note_metadata = ""
    if rest:
        label = "这里停一下"
    else:
        label = (
            f'音符 {accidental}{degree}，原唱 {clock(event["source_start_s"])}–{clock(event["source_end_s"])}'
        )
        note_id = event["id"]
        note_metadata = f' data-note-id="{note_id}"'
        if start == event["start_tick"]:
            note_metadata += f' id="{note_id}"'
        if start + ticks < event["start_tick"] + event["duration_ticks"]:
            css += " tied"
            label += "，延续到下一个记号"
        if event.get("continues_before"):
            label += "，选段从这个音的中途开始"
        if event.get("continues_after"):
            label += "，这个音延续到选段之后"
    access_label = f"{label}，长度 {ticks / quarter:g} 个四分音符"
    tag = "button" if interactive and not rest else "span"
    control = ' type="button" aria-pressed="false"' if tag == "button" else ""
    timing = ""
    if time_at_tick is not None:
        timing = (f' data-score-start-s="{time_at_tick(start):.6f}"'
                  f' data-score-end-s="{time_at_tick(start + ticks):.6f}"')
    return (
        f'<{tag}{control} class="{css}" data-start-tick="{start}" data-duration-ticks="{ticks}"'
        f'{timing}{note_metadata} title="{label}" aria-label="{access_label}">'
        f'<span class="accidental">{accidental}</span><span class="sign">'
        f'{octave_dots(octave, True)}<span class="degree">{degree}</span>'
        f'<span class="underlines" aria-hidden="true">{"<i></i>" * lines}</span>'
        f'{octave_dots(octave, False)}</span><span class="extension">{extension}</span></{tag}>'
    )


def measure_heading(measure: dict, *, audition: bool = False, ensemble: bool = False, mix_url: str | None = None) -> str:
    label = f'第 {measure["number"]} 小节'
    if measure.get("partial_start") or measure.get("partial_end"):
        label += " · 片段小节"
    symbol = measure_chord(measure)
    name = escape(symbol)
    if audition:
        title = f'试听第 {measure["number"]} 小节的 {name} 和弦'
        name = (
            f'<button class="chord-preview" type="button" aria-pressed="false" aria-label="{title}" '
            f'data-chord-audio="/media/chord.wav?symbol={quote(symbol)}">{name}</button>'
        )
    if ensemble:
        name += '<button class="chord-preview chord-mix" type="button" aria-pressed="false">合听</button>'
        name += (f'<button class="chord-preview chord-change" type="button" aria-haspopup="dialog" '
                 f'aria-label="第 {measure["number"]} 小节换和弦">换和弦</button>')
    elif mix_url:
        title = f'合听第 {measure["number"]} 小节的旋律和和弦'
        name += (
            f'<button class="chord-preview chord-mix" type="button" aria-pressed="false" aria-label="{title}" '
            f'data-chord-audio="{escape(mix_url)}">合听</button>'
        )
    return (
        f'<div class="bar-heading"><div class="bar-controls"><div class="bar-label">{label}</div>'
        f'<div class="bar-chords">{name}</div></div>{fretboard(symbol, interactive=audition)}</div>'
    )


def render_measure(
    measure: dict, events: list[dict], *, interactive: bool = False, quarter: int = 4,
    time_at_tick: Callable[[int], float] | None = None, mix_url: str | None = None,
) -> str:
    tokens = []
    for event in events:
        start = max(measure["start_tick"], event["start_tick"])
        end = min(measure["end_tick"], event["start_tick"] + event["duration_ticks"])
        for ticks in duration_values(end - start, event["kind"] == "rest", quarter):
            tokens.append(number_token(event, start, ticks, interactive=interactive, quarter=quarter,
                                       time_at_tick=time_at_tick))
            start += ticks

    heading = measure_heading(measure, audition=interactive, ensemble=interactive and not mix_url, mix_url=mix_url)
    return f'<div class="measure">{heading}<div class="symbols">{"".join(tokens)}</div></div>'


def render_preview(score: dict, melody, melody_rate: int, original=None, original_rate: int | None = None, *,
                   timing=None, guitar=None) -> str:
    key, tempo, meter, segment = (score[field] for field in ("key", "tempo", "meter", "segment"))
    mode = "大调" if key["mode"] == "major" else "小调"
    key_label = f'1 = {key["do"]} · {key["tonic"]}{mode}'
    meter_label = f'{meter["numerator"]}/{meter["denominator"]}'
    tempo_label = f'{tempo["bpm"]:.0f} 拍/分钟'
    review_label = '<span class="review">估计</span>'
    key_label += review_label if key["uncertain"] else ""
    tempo_label += review_label if tempo["uncertain"] else ""
    meter_label += review_label if meter["uncertain"] else ""

    notices = '<p class="notice">简谱有些地方可能不准，可以听原唱对照。</p>' if score["review"] else ""
    players = audio_player("按原唱节奏", timing, melody_rate) if timing is not None else ""
    players += audio_player("按简谱节奏" if timing is not None else "简谱试听", melody, melody_rate)
    if guitar is not None:
        players += audio_player("自动和弦伴奏 · 吉他", guitar, melody_rate)
    if original is not None:
        players += audio_player("原唱片段", original, original_rate)
    preview_file = Path(__file__).with_name("score_preview.html")
    return Template(preview_file.read_text(encoding="utf-8")).substitute(
        fretboards=fretboard_defs(measure_chord(measure) for measure in score["measures"]),
        notation_css=preview_file.with_name("score_notation.css").read_text(encoding="utf-8"),
        title=escape(Path(score["source"]).stem),
        time_range=f'{clock(segment["start_s"])}–{clock(segment["end_s"])}',
        key_label=key_label, tempo_label=tempo_label, meter_label=meter_label,
        players=players,
        notices=notices,
        measures="".join(render_measure(measure, score["events"], quarter=score["grid"]["ticks_per_quarter"])
                         for measure in score["measures"]),
    )
