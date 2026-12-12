"""Compare reference and detected notes on the original recording's time axis."""

import argparse
import json
import math
from itertools import groupby
from pathlib import Path


def read_notes(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    origin = 0
    if isinstance(data, dict):
        origin = data.get("segment", {}).get("start_s", 0)
        data = data["notes"] if "notes" in data else data["events"]
    notes = []
    for item in data:
        if item.get("kind", "note") != "note":
            continue
        start = item["source_start_s"] if "source_start_s" in item else origin + item["start_s"]
        pitch = item["midi"]
        if not math.isfinite(start) or start < 0 or type(pitch) is not int or not 0 <= pitch <= 127:
            raise ValueError("音符需要有效的原歌起点和 MIDI 音高。")
        notes.append((float(start), pitch))
    return sorted(notes)


def pair_onsets(reference, detected, tolerance):
    # Match in singing order. Maximize matched attacks, then minimize their
    # total onset deviation. Pitch is excluded so a wrong note counts once.
    n = len(detected)
    previous = [(0, 0.0)] * (n + 1)
    steps = [bytearray(n + 1) for _ in range(len(reference) + 1)]
    for i, (start, _) in enumerate(reference, 1):
        row = [(0, 0.0)]
        for j, (other, _) in enumerate(detected, 1):
            best, action = (previous[j], 1) if previous[j] >= row[-1] else (row[-1], 2)
            delta = abs(start - other)
            if delta <= tolerance + 1e-9:
                count, cost = previous[j - 1]
                candidate = count + 1, cost - delta
                if candidate >= best:
                    best, action = candidate, 3
            row.append(best)
            steps[i][j] = action
        previous = row
    i, j = len(reference), n
    matches = []
    while i and j:
        action = steps[i][j]
        if action == 3:
            matches.append((i - 1, j - 1))
        i -= action != 2
        j -= action != 1
    return matches


def compare(reference, detected, tolerance=0.10):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("起音容差必须为非负数。")
    errors = {"extra": [], "wrong": [], "missed": []}
    # No note can match across a gap wider than the tolerance.
    merged = sorted([(time, 0, pitch) for time, pitch in reference] +
                    [(time, 1, pitch) for time, pitch in detected])
    block = 0
    def group_key(entry):
        nonlocal block, last_time
        if entry[0] - last_time > tolerance + 1e-9:
            block += 1
        last_time = entry[0]
        return block

    last_time = -math.inf
    for _, entries in groupby(merged, group_key):
        ref, est = [], []
        for time, kind, pitch in entries:
            (est if kind else ref).append((time, pitch))
        pairs = pair_onsets(ref, est, tolerance)
        used_ref = {i for i, _ in pairs}
        used_est = {j for _, j in pairs}
        errors["extra"].extend(note for j, note in enumerate(est) if j not in used_est)
        errors["missed"].extend(note for i, note in enumerate(ref) if i not in used_ref)
        errors["wrong"].extend((ref[i], est[j]) for i, j in reversed(pairs) if ref[i][1] != est[j][1])
    return errors


def main():
    parser = argparse.ArgumentParser(description="分别统计多音、错音和漏音，按原歌起音时间配对。")
    parser.add_argument("reference", type=Path)
    parser.add_argument("detected", type=Path)
    parser.add_argument("--tolerance", type=float, default=0.10, help="起音容差（秒），默认 0.10")
    parser.add_argument("--details", action="store_true", help="列出每处的原歌秒数和 MIDI 音高")
    args = parser.parse_args()
    try:
        reference = read_notes(args.reference)
        detected = read_notes(args.detected)
        errors = compare(reference, detected, args.tolerance)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    correct = len(reference) - len(errors["missed"]) - len(errors["wrong"])
    print(f"参考 {len(reference)} 个音，检出 {len(detected)} 个，音高和起音均匹配 {correct} 个。")
    if reference and detected:
        print(f"精确率 {correct / len(detected):.1%}，召回率 {correct / len(reference):.1%}，"
              f"F1 {2 * correct / (len(reference) + len(detected)):.1%}。")
    for key, label in (("extra", "多音"), ("wrong", "错音"), ("missed", "漏音")):
        print(f"{label}  {len(errors[key])}")
        if args.details and key == "wrong":
            for (reference_s, reference_pitch), (detected_s, detected_pitch) in errors[key]:
                print(f"  参考 {reference_s:.3f} 秒 MIDI {reference_pitch}，识别 {detected_s:.3f} 秒 MIDI {detected_pitch}")
        elif args.details:
            for start, pitch in errors[key]:
                print(f"  原歌 {start:.3f} 秒，MIDI {pitch}")


if __name__ == "__main__":
    main()
