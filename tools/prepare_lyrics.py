"""Prepare the optional local lyrics model for the workbench."""

from __future__ import annotations

import hashlib
import sys
import tarfile
from collections.abc import Collection
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from jianpu.lyric_timing import TIMING_DIR, TIMING_FILES, load_timing_model, timing_ready
from jianpu.lyrics import (MANDARIN_DIR, MANDARIN_FILES, MODEL_DIR, MODEL_FILES, MODEL_REPO, MODEL_REVISION,
                           load_mandarin_model, load_model, mandarin_ready, model_ready)


SHERPA_RELEASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models"
MANDARIN_SHA256 = "eb43d7ccc2e86b243f6a03b7df361033dda66db9523d1a92bf6aca2b50c9476b"
TIMING_SHA256 = "b3b309f7ce4a737195fcc6963ea19b0653a7d3401580af5ae0d3e284cbb71f0b"


def install_archive(archive: Path, directory: Path, files: Collection[str], checksum: str) -> None:
    with archive.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != checksum:
            raise ValueError("中文模型没有下载完整，请重新准备。")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as work:
        staging = Path(work)
        expected = {f"{directory.name}/{name}": name for name in files}
        with tarfile.open(archive, mode="r|bz2") as bundle:
            for member in bundle:
                name = expected.pop(member.name.removeprefix("./"), None)
                if name is None:
                    continue
                if not member.isfile():
                    raise ValueError("中文模型文件格式异常。")
                target = staging / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as source, target.open("wb") as output:
                    copyfileobj(source, output, 1024 * 1024)
        if expected:
            raise ValueError("中文模型文件不齐全，请重新准备。")
        for name in files:
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            (staging / name).replace(target)


def download_archive(directory: Path, files: Collection[str], checksum: str) -> None:
    with TemporaryDirectory(dir=directory.parent) as work:
        archive = Path(work) / "model.tar.bz2"
        with urlopen(f"{SHERPA_RELEASE}/{directory.name}.tar.bz2", timeout=90) as response, archive.open("wb") as output:
            copyfileobj(response, output, 1024 * 1024)
        install_archive(archive, directory, files, checksum)


def main() -> int:
    try:
        from huggingface_hub import snapshot_download

        if not model_ready():
            print("首次准备歌词识别，需要下载约 485 MB 的模型。", flush=True)
            snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir=MODEL_DIR,
                              allow_patterns=list(MODEL_FILES), token=False)
        load_model()
        if not mandarin_ready():
            import sherpa_onnx  # Check the runtime before downloading the model.

            print("正在准备中文演唱识别，首次需下载约 842 MB。", flush=True)
            download_archive(MANDARIN_DIR, MANDARIN_FILES, MANDARIN_SHA256)
        load_mandarin_model()
        if not timing_ready():
            print("正在准备中文歌词对齐，首次需下载约 21 MB。", flush=True)
            download_archive(TIMING_DIR, TIMING_FILES, TIMING_SHA256)
        load_timing_model()
    except Exception as error:
        print(f"歌词识别准备失败。{error}", file=sys.stderr)
        return 1
    print("歌词识别已准备好，之后可以离线使用。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
