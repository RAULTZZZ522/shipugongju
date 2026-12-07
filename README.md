# 识谱工具｜使用说明

在 Windows 上选取一段带伴奏的歌曲，将主唱旋律排成数字简谱。每小节上方都有吉他伴奏和弦，可以照谱弹唱、对照原唱练习、调整音高和歌词位置。当前旋律版本为 `accuracy-v3`。

## 启动

双击项目根目录的 `start-jianpu.cmd`，程序会打开默认浏览器。也可在项目目录打开 PowerShell，运行 `.\start-jianpu.cmd`。如果浏览器没打开，可手动访问 [本机识谱网页](http://127.0.0.1:8765/)。

使用时保留启动窗口。退出前等谱面显示「已保存」，再回到启动窗口按 **Enter**。如果 8765 被占用，运行 `.\start-jianpu.cmd --port 8766`，访问窗口显示的地址。

## 使用

1. 点「选择音频」，或把文件拖入页面。支持 WAV、MP3、M4A、FLAC 和 OGG，文件上限 256 MiB。
2. 拖动波形两端的标记，或填写「起点」与「终点」的原歌秒数。第一次可选 15–30 秒、主唱清楚的片段，先点「试听选段」。
3. 点「生成简谱」，等待结果。谱上的 `0` 表示停一下。
4. 简谱试听使用立式钢琴音色，连着的音之间会保留一点余响，休止处逐渐收住。在「简谱试听」旁可选择「按原唱节奏」或「按简谱节奏」。这项选择也用于一句一句听和单音试听。黄色方块会标出播放位置，可直接拖动谱面跳到想听的地方。拖动时声音会暂停，松手后从新位置继续。
5. 选一句，交替点「听原唱」和「听简谱」。点一下谱上的数字，再用「高一点」或「低一点」改音。点「听这个音」核对，点「撤回」取消上一次修改。调号、拍号和速度可在「谱面信息」里查看。
6. 每个小节编号下方就是本小节的吉他和弦。比如 `Em` 表示整小节弹 Em，`Am → G` 表示先弹 Am 再弹 G。相邻小节即使用同一个和弦也会分别标出。打开旧练习会自动补上小节和弦。单练前奏或间奏时，选好片段后可点「只看小节和弦」，再点「保存这段」。

   在网页点和弦名可听约 4 秒的模拟吉他扫弦。点同一小节的「合听」，可以听和弦配上钢琴旋律，最后一个和弦会自然延音。再点一次当前播放的按钮可停止。

7. 点「识别歌词」，歌词会排在相应音符下方。播放整段原唱或选择「按原唱节奏」时，中文歌词会跟着发声时间逐字高亮。页面会提示有几处歌词未排到谱上，并用虚线标出待确认的字词。可以点「听原唱」核对。打开以前的中文练习时，点「重新识别歌词」可更新位置。如果把中文歌识别成了其他语言，点「按中文重新识别」即可。

   **字排错位置时，直接点那个字。** 在「歌词位置」里点「前移一个音」或「后移一个音」，会跳过休止符。目标音已有歌词时，两个字可以并排。按简谱节奏试听会跟随新位置，原唱试听仍按实际发声时间亮字。点「撤回歌词移动」可还原，重开练习后也能撤回。

8. 简谱、改音和歌词位置会自动保存。下次启动后从「练习历史」继续使用。重新导入旧练习的原歌曲并选取相同秒数，再生成一次，会新增一份「准确性优化版 v3」练习。历史会显示算法版本和改谱版次。若显示「保存失败」，检查项目目录可写且磁盘空间足够，再点「重试保存」。
9. 在「练习历史」找到要移除的记录，点击该行的「删除」并确认。删除后可以重新识别同一段音频来生成一份新记录。

随附的 `samples/amazing-grace-rocks-from-the-garden.ogg` 可直接试用。输入起点 `8`、终点 `38`，生成后试改一个音，等「已保存」再退出和重开。[样本来源](https://commons.wikimedia.org/wiki/File:Amazing_Grace_with_vocals_and_guitar_by_Rocks_From_The_Garden_-_20060603.ogg)

历史数据库位于 `practice-history/practices.sqlite3`，内含已保存的简谱、歌词、伴奏和弦和原音选段。换电脑时，可在退出程序后复制整个 `practice-history` 文件夹。

## 首次安装与环境修复

项目已有可用的 `.venv-audio` 时，可直接启动。首次在另一台 Windows 电脑运行，先准备 `uv` 和 Python 3.11 x64。以下命令在**项目根目录的 PowerShell** 中执行，首次下载安装包和模型需要联网。

```powershell
uv venv --python 3.11 .venv-audio
$audioPython = '.\.venv-audio\Scripts\python.exe'
uv pip install --link-mode copy --python $audioPython --index https://download.pytorch.org/whl/cpu 'torch==2.5.1+cpu' 'torchaudio==2.5.1+cpu'
uv pip install --link-mode copy --python $audioPython -r .\requirements-stage1.txt
uv pip install --link-mode copy --python $audioPython --no-deps 'basic-pitch==0.4.0'
& $audioPython -X utf8 -m tools.prepare_models
```

准备成功后会显示 Demucs 与 Basic Pitch ONNX 模型可用。之后可离线识谱。FFmpeg 随音频依赖安装。如果项目移动了位置，或虚拟环境原来依赖的 Python 路径已失效，请把旧 `.venv-audio` 改名备份，再按上面命令创建新环境。

### 准备歌词识别

在项目根目录运行以下命令。已有完整歌词识别模型的电脑只需补充下载约 21 MB 的中文定时模型，安装后约占 26 MB。全新安装还需约 842 MB 的中文演唱模型和约 485 MB 的基础模型。准备好后可离线识别。中文演唱模型负责听写歌词，基础模型和定时模型共同核对每个字什么时候唱出来。

```powershell
uv pip install --link-mode copy --python .\.venv-audio\Scripts\python.exe 'faster-whisper==1.2.1' 'sherpa-onnx==2.0.3'
& .\.venv-audio\Scripts\python.exe -X utf8 -m tools.prepare_lyrics
```

| 遇到的问题 | 处理方法 |
|---|---|
| 文件打不开或格式不支持 | 先确认文件能在播放器中打开，再选择上述五种格式之一。 |
| 选段为空或超出歌曲范围 | 修改起止秒数，使终点晚于起点且在歌曲时长内。 |
| 静音或找不到清晰主唱 | 先试听选段，再换一段主唱容易听清的位置。 |
| 歌词模型加载失败 | 重新执行「准备歌词识别」里的命令，再回到谱面点「识别歌词」。 |
| 简谱模型加载失败 | 重新执行首次安装里的 `tools.prepare_models` 命令，再点「生成简谱」。 |

## 分轨与缓存

生成简谱时，程序会从乐器分轨提取和声音高，结合稳定的低音，按谱上的小节判断用一个还是两个和弦。伴奏太弱的小节参考最近有伴奏的小节。整段缺少可辨认的和声时，按旋律与调性给出可弹唱的配和弦。歌词识别继续复用分轨缓存，缓存上限为 192 MiB。各阶段耗时和分轨复用次数可在启动窗口查看。

### 钢琴采样

立式钢琴音色取自 Versilian Studios / Sam Gossner 的 VSCO 2 Community Edition（Upright Nr. 1）。项目选用了 14 个中等力度的单音，裁剪、校准音高、转成单声道后打包在 `jianpu/upright-piano.ogg` 中。[采样来源](https://github.com/sgossner/VSCO-2-CE/tree/440300901dfe9275fd84e0b7763af1f8443ae62e/Keys/Upright%20Nr1) · [CC0 1.0](https://github.com/sgossner/VSCO-2-CE/blob/440300901dfe9275fd84e0b7763af1f8443ae62e/LICENSE)
