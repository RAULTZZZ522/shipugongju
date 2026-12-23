"""Run the Jianpu workbench on the local Windows machine."""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from typing import BinaryIO
from urllib.parse import parse_qs, urlsplit

import numpy as np

from .chords import ChordError, KINDS, NAMES
from .drums import DEFAULT_SETTINGS, PATTERNS, drum_marks, score_grid
from .fretboard import fretboard_defs
from .guitar import CHORD_PREVIEW_SECONDS, guitar_strum
from .history import HistoryConflict, HistoryError
from .lyrics import display_lyrics, lyrics_need_update
from .pipeline import SAMPLE_RATE
from .practice import EditConflict, PracticeDeleted, PracticeError, PracticeSnapshot, ScorePractice, wav_stream
from .score import score_frame, score_strums
from .score_preview import measure_heading, render_measure
from .workbench import InputError, Workbench


HERE = Path(__file__).resolve().parent
ASSETS = HERE / "web_assets"
STATIC = {
    "/workbench.css": (ASSETS / "workbench.css", "text/css; charset=utf-8"),
    "/workbench.js": (ASSETS / "workbench.js", "text/javascript; charset=utf-8"),
    "/practice.js": (ASSETS / "practice.js", "text/javascript; charset=utf-8"),
    "/playback.js": (ASSETS / "playback.js", "text/javascript; charset=utf-8"),
    "/chord-picker.js": (ASSETS / "chord-picker.js", "text/javascript; charset=utf-8"),
    "/chord-preview.js": (ASSETS / "chord-preview.js", "text/javascript; charset=utf-8"),
    "/drum-player.js": (ASSETS / "drum-player.js", "text/javascript; charset=utf-8"),
    "/score_notation.css": (HERE / "score_notation.css", "text/css; charset=utf-8"),
}
ID = r"([0-9a-f]{64})"
HISTORY_ITEM = re.compile(rf"/api/history/{ID}")
SELECTION_CHORD_API = re.compile(rf"/api/selection/chords/{ID}")
SELECTION_CHORD_MEDIA = re.compile(rf"/media/selection/chords/{ID}\.wav")
SELECTION_ACCOMPANIMENT_MEDIA = re.compile(rf"/media/selection/chords/{ID}/accompaniment\.wav")
SELECTION_GUITAR_MEDIA = re.compile(rf"/media/selection/chords/{ID}/guitar\.wav")
SELECTION_DRUM_MEDIA = re.compile(rf"/media/selection/chords/{ID}/drums\.wav")
CHANGE_CHORD = re.compile(rf"/api/selection/chords/{ID}/edit")
DRUM_SETTINGS = re.compile(rf"/api/selection/chords/{ID}/drum-settings")
SONG_MEDIA = re.compile(rf"/media/songs/{ID}\.wav")
SCORE_DRUM_API = re.compile(rf"/api/jobs/{ID}/drums")
SCORE_DRUM_MEDIA = re.compile(rf"/media/jobs/{ID}/drums\.wav")
JOB_API = re.compile(rf"/api/jobs/{ID}(/score)?")
JOB_ACTION = re.compile(rf"/api/jobs/{ID}/(edit|save|lyrics)")
JOB_MEDIA = re.compile(rf"/media/jobs/{ID}/(original|score|timing|accompaniment)\.wav")
PHRASE_MEDIA = re.compile(rf"/media/jobs/{ID}/phrases/(p[0-9]+)/(original|score|timing)\.wav")
NOTE_MEDIA = re.compile(rf"/media/jobs/{ID}/notes/(n[0-9]+)\.wav")
MEASURE_MEDIA = re.compile(rf"/media/jobs/{ID}/measures/([1-9][0-9]{{0,7}})/accompanied\.wav")
MEDIA_RANGE = re.compile(r"bytes=([0-9]*)-([0-9]*)")
LOGGER = logging.getLogger(__name__)


class LocalServer(ThreadingHTTPServer):
    def __init__(self, port: int, workbench: Workbench):
        super().__init__(("127.0.0.1", port), Handler)
        self.workbench = workbench
        self.hosts = {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}"}


class Handler(BaseHTTPRequestHandler):
    server: LocalServer

    def log_message(self, _format, *_args):
        pass

    def send_json(self, data: dict, status: int = 200) -> None:
        payload = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def send_file(self, path: Path, mime: str, *, audio: bool = False) -> None:
        with path.open("rb") as stream:
            self.send_stream(stream, path.stat().st_size, mime, audio=audio)

    def send_stream(self, stream: BinaryIO, size: int, mime: str, *, audio: bool = False) -> None:
        first, last = 0, size - 1
        requested = self.headers.get("Range") if audio else None
        if requested is not None:
            match = MEDIA_RANGE.fullmatch(requested)
            if match and any(match.groups()):
                left, right = match.groups()
                if left:
                    first = int(left)
                    last = min(last, int(right)) if right else last
                else:
                    first = max(0, size - int(right))
            if not match or not any(match.groups()) or not 0 <= first <= last < size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        length = last - first + 1
        self.send_response(206 if requested is not None else 200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if audio:
            self.send_header("Accept-Ranges", "bytes")
        if requested is not None:
            self.send_header("Content-Range", f"bytes {first}-{last}/{size}")
        self.end_headers()
        if self.command != "HEAD":
            stream.seek(first)
            while length:
                chunk = stream.read(min(length, 256 * 1024))
                if not chunk:
                    break
                self.wfile.write(chunk)
                length -= len(chunk)

    def body_size(self) -> int:
        try:
            return int(self.headers.get("Content-Length", "0"))
        except ValueError as error:
            raise InputError("请求大小无效，请重试。") from error

    def parameters(self, message: str) -> dict:
        length = self.body_size()
        if self.headers.get_content_type() != "application/json" or not 0 < length <= 4096:
            raise InputError(message)
        try:
            params = json.loads(self.rfile.read(length))
        except ValueError as error:
            raise InputError(message) from error
        if not isinstance(params, dict):
            raise InputError(message)
        return params

    def drum_settings(self):
        settings = self.parameters("配鼓设置无效，请重新选择。")
        if (settings.get("mode") not in ("auto", "original", "custom", "off")
                or settings.get("pattern") not in PATTERNS or type(settings.get("volume")) is not int
                or not 0 <= settings["volume"] <= 100):
            raise InputError("请选择配鼓方式、鼓型和 0–100 的音量。")
        return {key: settings[key] for key in DEFAULT_SETTINGS}

    def create(self, path: str, query: str) -> None:
        workbench = self.server.workbench
        if path == "/api/songs":
            if self.headers.get_content_type() != "application/octet-stream":
                raise InputError("请选择本机音频文件。")
            name = parse_qs(query).get("name", [""])[0]
            song = workbench.import_song(name, self.rfile, self.body_size())
            self.send_json(song.response(), 201)
        elif path in ("/api/jobs", "/api/selection/chords"):
            params = self.parameters("选段信息有误，请重新设置起点和终点。")
            song_id = params.get("song_id")
            song = workbench.get_song(song_id) if isinstance(song_id, str) else None
            if song is None:
                raise InputError("请先选择一首歌。")
            start_s, end_s = params.get("start_s"), params.get("end_s")
            if path == "/api/selection/chords":
                result = workbench.identify_selection_chords(song, start_s, end_s)
                self.show_chord_chart(result, result.get("chords", result))
            else:
                job = workbench.submit(song, start_s, end_s, instrumental=params.get("instrumental") is True)
                self.send_json(job, 200 if job["state"] == "complete" else 202)
        else:
            match = SCORE_DRUM_API.fullmatch(path)
            if match:
                settings = self.drum_settings()
                practice = workbench.get_practice(match[1])
                if not practice:
                    self.send_json({"error": "找不到这条简谱练习。"}, 404)
                    return
                snapshot = practice.update_drums(settings=settings)
                self.send_json({"save": snapshot.save_status})
                return
            match = CHANGE_CHORD.fullmatch(path)
            if match:
                params = self.parameters("请选择小节和和弦。")
                result = workbench.change_selection_chord(
                    match[1], params.get("number"), params.get("symbol"), params.get("expected"),
                    saved=parse_qs(query).get("saved") == ["1"],
                )
                self.show_chord_chart(result, result.get("chords", result))
                return
            match = DRUM_SETTINGS.fullmatch(path)
            if match:
                if not workbench.history.save_drum_settings(match[1], self.drum_settings()):
                    self.send_json({"error": "找不到这条和弦练习。"}, 404)
                    return
                self.send_json({"id": match[1]})
                return
            match = SELECTION_CHORD_API.fullmatch(path)
            if match:
                workbench.save_selection_chords(match[1], self.drum_settings() if self.body_size() else None)
                self.send_json({"id": match[1]})
                return
            match = JOB_ACTION.fullmatch(path)
            if match:
                practice = workbench.get_practice(match[1])
                if practice is not None:
                    practice.score_with_chords()
                    if match[2] == "edit":
                        params = self.parameters("修改信息有误，请重新选择。")
                        snapshot = practice.edit(params.get("version"), params.get("action"),
                                                 params.get("note_id"), params.get("lyric_id"),
                                                 number=params.get("number"), symbol=params.get("symbol"),
                                                 lyric_text=params.get("lyric_text"))
                    elif match[2] == "lyrics":
                        language = parse_qs(query).get("language", ["auto"])[0]
                        if language not in ("auto", "zh"):
                            raise InputError("请选择自动识别或中文。")
                        snapshot = practice.identify_lyrics(
                            chinese=language == "zh", read_vocals=lambda: self.practice_track(practice, vocals=True),
                        )
                    else:
                        snapshot = practice.save()
                    self.show_score(match[1], snapshot)
                    return
            self.send_json({"error": "找不到这个操作。"}, 404)

    def remove_history(self, path: str) -> None:
        match = HISTORY_ITEM.fullmatch(path)
        if match is None:
            self.send_json({"error": "找不到这条练习记录。"}, 404)
            return
        saved_at = re.fullmatch(r'"([0-9]{1,19})"', self.headers.get("If-Match", ""))
        if saved_at is None:
            raise InputError("请刷新练习历史，再选择要删除的记录。")
        self.server.workbench.delete_practice(match[1], saved_at[1])
        self.send_json({"id": match[1]})

    def show(self, path: str, query: str) -> None:
        workbench = self.server.workbench
        if path == "/":
            page = (ASSETS / "index.html").read_text(encoding="utf-8")
            payload = page.replace("<!-- fretboards -->", fretboard_defs(NAMES)).encode("utf-8")
            self.send_stream(BytesIO(payload), len(payload), "text/html; charset=utf-8")
            return
        if path in STATIC:
            self.send_file(*STATIC[path])
            return
        if path == "/api/history":
            self.send_json({"practices": workbench.history.entries()})
            return
        match = SELECTION_CHORD_API.fullmatch(path)
        if match:
            drums = parse_qs(query).get("drums") == ["1"]
            result = workbench.chord_practice_response(match[1], drums=drums, grid=drums)
            if result is not None:
                self.show_chord_chart(result, result.get("chords"))
                return
        match = SELECTION_CHORD_MEDIA.fullmatch(path)
        if match:
            practice = workbench.get_chord_practice(match[1])
            if practice is not None:
                self.send_file(practice.original, "audio/wav", audio=True)
                return
        match = SELECTION_ACCOMPANIMENT_MEDIA.fullmatch(path)
        if match:
            audio = workbench.selection_accompaniment(match[1])
            if audio is not None:
                self.send_wav(wav_stream(audio))
                return
        match = SELECTION_DRUM_MEDIA.fullmatch(path)
        if match:
            options = parse_qs(query)
            media = workbench.selection_percussion(match[1], options.get("choice", ["auto"])[0],
                                                   saved=options.get("saved") == ["1"])
            if media:
                self.send_file(media, "audio/wav", audio=True)
                return
        match = SELECTION_GUITAR_MEDIA.fullmatch(path)
        if match:
            options = parse_qs(query)
            media = workbench.selection_guitar(
                match[1], saved=options.get("saved") == ["1"], drums=options.get("drums") == ["1"],
            )
            if media is not None:
                self.send_file(media, "audio/wav", audio=True)
                return
        match = SONG_MEDIA.fullmatch(path)
        if match:
            song = workbench.get_song(match[1])
            if song is not None:
                self.send_file(song.path, "audio/wav", audio=True)
                return
        match = SCORE_DRUM_API.fullmatch(path) or SCORE_DRUM_MEDIA.fullmatch(path)
        if match:
            practice = workbench.get_practice(match[1])
            if practice is not None:
                if path.endswith(".wav"):
                    choice = parse_qs(query).get("choice", ["auto"])[0]
                    self.send_file(workbench.score_drums(practice, choice), "audio/wav", audio=True)
                else:
                    plan = workbench.score_drums(practice)
                    self.send_json({"drum_mode": plan["mode"], "marks": drum_marks(plan, "auto")})
                return
        match = JOB_MEDIA.fullmatch(path)
        if match:
            practice = workbench.get_practice(match[1])
            if practice is not None:
                mode = match[2]
                if mode == "accompaniment":
                    self.send_wav(wav_stream(self.practice_track(practice, vocals=False)))
                else:
                    arrangement = parse_qs(query).get("arrangement", ["piano"])[0]
                    if arrangement not in ("piano", "guitar", "mix"):
                        raise InputError("请选择钢琴、吉他或合奏。")
                    media = practice.original if mode == "original" else practice.score_audio(
                        self.media_version(practice, query), mode, arrangement,
                    )
                    self.send_file(media, "audio/wav", audio=True)
                return
        if path == "/api/chords":
            self.send_json({"kinds": KINDS, "symbols": NAMES})
            return
        if path == "/media/chord.wav":
            options = parse_qs(query)
            symbol = options.get("symbol", [""])[0]
            frames = options.get("frames", [str(round(CHORD_PREVIEW_SECONDS * SAMPLE_RATE))])[0]
            if not re.fullmatch(r"[0-9]{1,7}", frames) or not 0 < int(frames) <= SAMPLE_RATE * 15:
                raise InputError("和弦试听长度无效。")
            self.send_wav(wav_stream(guitar_strum(symbol, int(frames))))
            return
        match = MEASURE_MEDIA.fullmatch(path)
        if match:
            practice = workbench.get_practice(match[1])
            if practice is not None:
                self.send_wav(practice.measure_audio(int(match[2]), self.media_version(practice, query)))
                return
        phrase_match = PHRASE_MEDIA.fullmatch(path)
        note_match = NOTE_MEDIA.fullmatch(path)
        match = phrase_match or note_match
        if match:
            practice = workbench.get_practice(match[1])
            if practice is not None:
                version = self.media_version(practice, query)
                if phrase_match:
                    stream = practice.phrase_audio(match[2], match[3], version)
                else:
                    mode = parse_qs(query).get("mode", ["score"])[0]
                    if mode not in ("score", "timing"):
                        raise InputError("试听方式无效。请重新选择。")
                    stream = practice.note_audio(match[2], version, mode)
                self.send_wav(stream)
                return
        match = JOB_API.fullmatch(path)
        if match:
            job = workbench.job_response(match[1])
            if match[2] and job and job["instrumental"]:
                if job["state"] != "complete":
                    self.send_json({"error": "伴奏还没有生成。"}, 409)
                    return
                result = workbench.selection_result(match[1])
                if result is None:
                    self.send_json({"error": "找不到这段伴奏，请重新生成。"}, 404)
                    return
                self.show_chord_chart(result, result.get("chords", result))
                return
            if match[2]:
                practice = workbench.get_practice(match[1])
                if practice is not None:
                    self.show_score(match[1], practice.score_with_chords())
                    return
                if job is not None:
                    self.send_json({"error": "简谱还没有生成。"}, 409)
                    return
            elif job is not None:
                self.send_json(job)
                return
        self.send_json({"error": "找不到此文件或任务。请重新选择歌曲。"}, 404)

    def practice_track(self, practice: ScorePractice, *, vocals: bool) -> np.ndarray:
        segment = practice.view().score["segment"]
        return self.server.workbench.practice_track(
            practice.id, practice.original, segment["start_s"], segment["end_s"], vocals=vocals,
        )

    def send_wav(self, stream: BytesIO) -> None:
        with stream:
            self.send_stream(stream, stream.getbuffer().nbytes, "audio/wav", audio=True)

    def show_chord_chart(self, result: dict, chart: dict | None) -> None:
        measures = chart["measures"] if chart else ()
        plan = (chart or {}).get("drum_plan", {})
        # Only the renderer needs the saved hit-by-hit performance.
        result = {key: value for key, value in result.items() if key != "drum_plan"}
        if chart and "chords" in result:
            result["chords"] = {key: value for key, value in chart.items() if key != "drum_plan"}
        guitar_url = f'/media/selection/chords/{result["id"]}/guitar.wav'
        settings = DEFAULT_SETTINGS
        if result.get("original_url"):
            guitar_url += "?saved=1"
            settings = self.server.workbench.history.drum_settings(result["id"]) or DEFAULT_SETTINGS
        self.send_json({
            **result, "measures_html": "".join(f"<li>{measure_heading(measure, audition=True, ensemble=True)}</li>" for measure in measures),
            "guitar_url": guitar_url if chart and chart.get("strums") else None,
            "drum_mode": plan.get("mode"), "drum_styles": plan.get("styles", []),
            "drum_marks": {key: drum_marks(plan, key) for key in ("auto", *PATTERNS)
                           if key == "auto" or "grid" in plan},
            "drum_settings": settings, "sample_rate": SAMPLE_RATE,
        })

    def media_version(self, practice: ScorePractice, query: str) -> int:
        requested = parse_qs(query, keep_blank_values=True).get("v")
        if requested is None:
            return practice.view().version
        if not re.fullmatch("[0-9]{1,16}", requested[0]):
            raise InputError("试听版本无效。请重新打开谱面。")
        return int(requested[0])

    def show_score(self, job_id: str, snapshot: PracticeSnapshot) -> None:
        score, version = snapshot.score, snapshot.version

        def time_at_tick(tick: int) -> float:
            return score_frame(score, tick) / SAMPLE_RATE

        quantized = f"/media/jobs/{job_id}/score.wav?v={snapshot.audio_version}"
        modes = {"score": quantized}
        if "default_audition" in score:
            modes["timing"] = f"/media/jobs/{job_id}/timing.wav?v={snapshot.audio_version}"
        spans = score_strums(score)
        plan = score.get("drum_plan") or {"grid": score_grid(score, spans)}
        self.send_json({
            "score": {k: v for k, v in score.items() if k not in ("drum_plan", "drum_settings")},
            "id": job_id, "sample_rate": SAMPLE_RATE, "strums": spans,
            "guitar_url": quantized + f"&arrangement=guitar&revision={version}",
            "drum_url": f"/media/jobs/{job_id}/drums.wav",
            "drum_mode": plan.get("mode"), "drum_settings": score.get("drum_settings", DEFAULT_SETTINGS),
            "drum_marks": {key: drum_marks(plan, key) for key in ("auto", *PATTERNS)},
            "version": version,
            "can_undo": snapshot.can_undo,
            "undo_label": snapshot.undo_label,
            "lyrics": display_lyrics(snapshot.lyrics, score),
            "lyrics_can_update": lyrics_need_update(snapshot.lyrics),
            "save": snapshot.save_status,
            "measures_html": "".join(
                render_measure(
                    measure, score["events"], interactive=True, quarter=score["grid"]["ticks_per_quarter"],
                    time_at_tick=time_at_tick,
                )
                for measure in score["measures"]
            ),
            "original_url": f"/media/jobs/{job_id}/original.wav",
            "accompaniment_url": f"/media/jobs/{job_id}/accompaniment.wav",
            "audition_url": quantized,
            "audition_modes": modes,
        })

    def handle_request(self):
        try:
            host = self.headers.get("Host", "")
            origin = self.headers.get("Origin")
            if host not in self.server.hosts or (origin is not None and origin != f"http://{host}"):
                self.send_json({"error": "请从本机页面打开识谱工具。"}, 403)
                return
            url = urlsplit(self.path)
            if self.command == "POST":
                self.create(url.path, url.query)
            elif self.command == "DELETE":
                self.remove_history(url.path)
            else:
                self.show(url.path, url.query)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except (EditConflict, HistoryConflict) as error:
            self.send_json({"error": str(error)}, 409)
        except PracticeDeleted as error:
            self.send_json({"error": str(error)}, 404)
        except (InputError, PracticeError, ChordError) as error:
            self.send_json({"error": str(error)}, 400)
        except HistoryError:
            LOGGER.exception("Could not access practice history")
            operation = "删除" if self.command == "DELETE" else "读取"
            if self.command == "POST" and SELECTION_CHORD_API.fullmatch(url.path):
                operation = "保存"
            self.send_json({"error": f"{operation}练习历史失败，请检查本机保存位置后重试。"}, 503)
        except Exception:
            LOGGER.exception("Unexpected error while serving the local app")
            self.send_json({"error": "本机服务处理时出错。请查看启动窗口后重试。"}, 500)

    do_POST = do_GET = do_HEAD = do_DELETE = handle_request


def main() -> int:
    logging.basicConfig(format="%(levelname)s %(message)s")
    logging.getLogger("jianpu").setLevel(logging.INFO)
    parser = argparse.ArgumentParser(description="启动本机识谱网页。")
    parser.add_argument("--port", type=int, default=8765, help="本机端口，默认为 8765")
    parser.add_argument("--open", action="store_true", help="启动后在默认浏览器打开网页")
    parser.add_argument("--quit-on-enter", action="store_true", help="在启动窗口按 Enter 停止服务")
    parser.add_argument("--work-dir", type=Path, default=HERE.parent / ".cache", help="本次运行的临时工作目录")
    parser.add_argument("--history-dir", type=Path, default=HERE.parent / "practice-history",
                        help="保存练习和原唱选段的本机目录")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("端口须在 0 到 65535 之间。")
    try:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix="jianpu-web-", dir=args.work_dir) as directory:
            workbench = Workbench(Path(directory).resolve(), args.history_dir.resolve())
            try:
                with LocalServer(args.port, workbench) as server:
                    address = f"http://127.0.0.1:{server.server_port}/"
                    print(f"请在浏览器打开 {address}", flush=True)
                    if args.open:
                        webbrowser.open(address)
                    if args.quit_on_enter:
                        serve_until_enter(server)
                    else:
                        server.serve_forever()
            finally:
                workbench.close()
    except KeyboardInterrupt:
        pass
    except OSError as error:
        print(f"启动失败。请检查端口和工作目录。{error}", file=sys.stderr)
        return 1
    print("本机识谱服务已停止。")
    return 0


def serve_until_enter(server: LocalServer) -> None:
    thread = Thread(target=server.serve_forever)
    thread.start()
    try:
        print("使用完毕后，在此窗口按 Enter 退出。", flush=True)
        sys.stdin.readline()
    finally:
        server.shutdown()
        thread.join()


if __name__ == "__main__":
    sys.exit(main())
