"""Shared SVG guitar shapes for the workbench and offline sheet music."""

from __future__ import annotations

from html import escape
from typing import Iterable

from .guitar import guitar_fingering


def _shape(symbol: str) -> str:
    frets, fingers = guitar_fingering(symbol)
    pressed = [fret for fret in frets if fret]
    first = 1 if 0 in frets else min(pressed)
    rows = max(4, max(pressed) - first + 1)
    step = 112 / rows
    strings = range(30, 151, 24)
    barre = [x for x, finger in zip(strings, fingers) if finger == 1]
    position = f"第 {first} 品横按" if len(barre) > 1 else "开放和弦"
    notes = "，".join("不弹" if fret is None else "空弦" if not fret else f"{fret} 品用 {finger} 指"
                     for fret, finger in zip(frets, fingers))
    parts = [
        f'<g id="shape-{escape(symbol)}" data-position="{position}" data-notes="{notes}">',
        '<g class="fret-wires">',
        ''.join(f'<path d="M{x} 30v112" stroke-width="{width}"/>'
                for x, width in zip(strings, (2.3, 2.1, 1.9, 1.7, 1.5, 1.4))),
        '<path stroke-width="1.6" d="' + ''.join(f'M30 {30 + n * step:g}h120' for n in range(rows + 1)) + '"/>',
        '</g>',
    ]
    if first == 1:
        parts.append('<rect x="28" y="24" width="124" height="6" rx="2"/>')
    else:
        parts.append(f'<text class="fret-start" x="9" y="{36 + step / 2:g}">{first}</text>')
    for x, fret, finger in zip(strings, frets, fingers):
        if fret is None:
            parts.append(f'<path class="fret-mute" d="M{x - 5} 6l10 10m0 -10l-10 10"/>')
        elif not fret:
            parts.append(f'<circle class="fret-open" cx="{x}" cy="11" r="6"/>')
        else:
            y = 30 + (fret - first + 0.5) * step
            if finger == 1 and len(barre) > 1:
                if x != barre[0]:
                    continue
                width = barre[-1] - x
                parts.append(f'<rect x="{x - 10}" y="{y - 10:g}" width="{width + 20}" height="20" rx="10"/>')
                x += width // 2
            else:
                parts.append(f'<circle cx="{x}" cy="{y:g}" r="10.5"/>')
            parts.append(f'<text class="fret-finger" x="{x}" y="{y + 5.6:g}">{finger}</text>')
    return ''.join(parts) + '</g>'


def fretboard_defs(symbols: Iterable[str]) -> str:
    # One definition per chord, even on a song with hundreds of measures.
    shapes = ''.join(_shape(symbol) for symbol in dict.fromkeys(symbols))
    return f'<svg width="0" height="0" aria-hidden="true" style="position:absolute"><defs>{shapes}</defs></svg>'


def fretboard(symbol: str, *, interactive: bool) -> str:
    name = escape(symbol)
    diagram = f'<svg class="fretboard" viewBox="0 0 176 154" aria-hidden="true"><use href="#shape-{name}"/></svg>'
    if not interactive:
        return f'<span role="img" aria-label="{name} 吉他指法">{diagram}</span>'
    title = f'放大查看 {name} 吉他指法'
    return (f'<button type="button" class="chord-diagram" data-chord="{name}" aria-haspopup="dialog" '
            f'aria-label="{title}" title="{title}">{diagram}</button>')
