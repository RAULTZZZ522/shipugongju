from __future__ import annotations

import base64
import subprocess
from html import escape
from pathlib import Path
from string import Template
from typing import Callable

from imageio_ffmpeg import get_ffmpeg_exe


REVIEW_GUIDANCE = {
    "possible_voice": "这里可能漏了一个音，谱上暂时写成 0。",
    "possible_extra": "可能多音。听听这处短音是否单独唱了出来。",
    "possible_wrong_pitch": "可能错音。两种识别对音高有分歧，可对照原唱。",
    "too_short_for_grid": "这里可能漏了一个很短的音。",
    "low_strength": "这个音的高低或长短可能不准。",
    "merged_neighbor_pitch": "这几个音可能是同一个长音，谱上合在了一起。",
}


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


def measure_heading(measure: dict) -> str:
    label = f'第 {measure["number"]} 小节'
    if measure.get("partial_start") or measure.get("partial_end"):
        label += " · 片段小节"
    symbols = '<span class="chord-change"> → </span>'.join(escape(symbol) for symbol in measure["chords"])
    return f'<div class="bar-label">{label}</div><div class="bar-chords">{symbols}</div>'


def render_measure(
    measure: dict, events: list[dict], *, interactive: bool = False, quarter: int = 4,
    time_at_tick: Callable[[int], float] | None = None,
) -> str:
    tokens = []
    for event in events:
        start = max(measure["start_tick"], event["start_tick"])
        end = min(measure["end_tick"], event["start_tick"] + event["duration_ticks"])
        for ticks in duration_values(end - start, event["kind"] == "rest", quarter):
            tokens.append(number_token(event, start, ticks, interactive=interactive, quarter=quarter,
                                       time_at_tick=time_at_tick))
            start += ticks

    return f'<div class="measure">{measure_heading(measure)}<div class="symbols">{"".join(tokens)}</div></div>'


def render_phrase(phrase: dict, number: int, *, interactive: bool = False) -> str:
    start, end = (clock(phrase[f"source_{side}_s"]) for side in ("start", "end"))
    target = phrase["note_ids"][0]
    if interactive:
        control = (
            f'<button class="phrase-select" type="button" data-phrase-id="{phrase["id"]}" '
            f'aria-pressed="false">第 {number} 句</button>'
        )
    else:
        control = f'<a href="#{target}">第 {number} 句</a>'
    heading = f'{control}<span class="time">{start}–{end}</span>'
    if not phrase["review"]:
        return f'<li class="phrase"><div class="phrase-line">{heading}</div></li>'
    reasons = "".join(
        f'<li><span class="time">原唱 {clock(item["source_start_s"])}–{clock(item["source_end_s"])}</span>'
        f'<span>{REVIEW_GUIDANCE.get(item.get("code"), "这一小段可能识别得不准。")}</span></li>'
        for item in phrase["review"]
    )
    review_label = f'建议听原唱（{len(phrase["review"])} 处）'
    if interactive:
        return (
            f'<li class="phrase needs-review"><div class="phrase-line">{heading}</div>'
            f'<details><summary class="review" data-review-phrase-id="{phrase["id"]}">'
            f'{review_label}</summary>'
            f'<ul class="reasons">{reasons}</ul></details></li>'
        )
    return (
        f'<li class="phrase needs-review"><details><summary class="phrase-line">{heading}'
        f'<span class="review">{review_label}</span></summary>'
        f'<ul class="reasons">{reasons}</ul></details></li>'
    )


def render_preview(score: dict, melody, melody_rate: int, original=None, original_rate: int | None = None, *,
                   timing=None) -> str:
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
    if original is not None:
        players += audio_player("原唱片段", original, original_rate)
    preview_file = Path(__file__).with_name("score_preview.html")
    return Template(preview_file.read_text(encoding="utf-8")).substitute(
        notation_css=preview_file.with_name("score_notation.css").read_text(encoding="utf-8"),
        title=escape(Path(score["source"]).stem),
        time_range=f'{clock(segment["start_s"])}–{clock(segment["end_s"])}',
        key_label=key_label, tempo_label=tempo_label, meter_label=meter_label,
        players=players,
        notices=notices,
        measures="".join(render_measure(measure, score["events"], quarter=score["grid"]["ticks_per_quarter"])
                         for measure in score["measures"]),
        phrases="".join(render_phrase(phrase, number) for number, phrase in enumerate(score["phrases"], start=1)),
    )
