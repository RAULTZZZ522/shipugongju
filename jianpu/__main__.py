import argparse
import sys
from pathlib import Path

from .pipeline import TranscriptionError, transcribe


class ArgumentParser(argparse.ArgumentParser):
    def error(self, message):
        self.exit(2, f"参数有误（{message}）。运行 python -m jianpu --help 查看用法。\n")


def main() -> int:
    parser = ArgumentParser(description="从本地歌曲的选段中提取主唱旋律，并生成试听和音符数据。")
    parser.add_argument("audio", type=Path, help="本地音频文件路径")
    parser.add_argument("--start", type=float, required=True, metavar="秒", help="选段的开始时间，可用小数")
    parser.add_argument("--end", type=float, required=True, metavar="秒", help="选段的结束时间，可用小数")
    parser.add_argument("--out-dir", type=Path, required=True, metavar="目录", help="本次结果目录，请使用新目录名")
    parser.add_argument("--ffmpeg", type=Path, metavar="路径", help="可选，指定 FFmpeg 可执行文件的路径")
    parser.add_argument("--stage6", action="store_true", help="用阶段 6 的算法生成对照基线")
    args = parser.parse_args()

    try:
        result = transcribe(args.audio, args.start, args.end, args.out_dir, ffmpeg=args.ffmpeg, stage6=args.stage6)
    except (TranscriptionError, OSError) as error:
        print(f"识别失败。{error}", file=sys.stderr)
        return 1

    print(f"识别完成。{len(result['notes'])} 个音符，耗时 {result['timings_s']['total']:.2f} 秒。")
    output_dir = args.out_dir.resolve()
    print(f"旋律试听 {output_dir / 'melody.wav'}")
    print(f"原音对照 {output_dir / 'original.wav'}")
    print(f"音符表与运行记录位于 {output_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
