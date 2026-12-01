"""Verify the installed FFmpeg, Demucs weights and Basic Pitch ONNX model."""

import subprocess
import sys

from jianpu.pipeline import DEMUCS_MODEL, MODEL_CACHE, load_vocal_model, pitch_model_path


def main() -> int:
    try:
        import onnxruntime
        from imageio_ffmpeg import get_ffmpeg_exe

        ffmpeg = subprocess.run(
            [get_ffmpeg_exe(), "-version"], check=True, capture_output=True, text=True, encoding="utf-8",
        )
        print(ffmpeg.stdout.splitlines()[0], flush=True)
        print(f"正在准备 Demucs {DEMUCS_MODEL}。首次运行可能需要下载模型。", flush=True)
        load_vocal_model()
        print(f"Demucs 模型可用。缓存目录 {MODEL_CACHE / 'checkpoints'}", flush=True)
        pitch = pitch_model_path()
        onnxruntime.InferenceSession(str(pitch), providers=["CPUExecutionProvider"])
        print(f"Basic Pitch ONNX 模型可用。{pitch.name}", flush=True)
    except Exception as error:
        print(f"本机模型准备失败。请核对 README 中的安装步骤。{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
