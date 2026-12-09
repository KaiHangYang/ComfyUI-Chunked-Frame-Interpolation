# ComfyUI 分块视频插帧

一个 ComfyUI 视频插帧节点：将视频按重叠分块逐段解码、插帧并直接写入 H.264 MP4。复用 ComfyUI 内置的 FILM/RIFE 模型和插帧实现，保留原音轨，并以磁盘文件形式输出视频，避免把整段视频展开成 IMAGE batch。

[English](README.md)

## 功能

- 分块解码、插帧和编码，内存主要取决于当前块，而不是整段视频长度。
- 分块间共享一张原始帧，并正确处理边界，避免插帧结果漏帧或重复。
- 自动计算插帧倍数：`ceil(目标帧率 / 源帧率)`；再由 FFmpeg 转换到目标帧率，保持播放速度。
- 目标帧率不高于源帧率时，仅由 FFmpeg 转帧率，不加载插帧模型。
- 保留音轨：AAC、MP3、ALAC、AC-3、E-AC-3 等常见 MP4 音频码流直接复制；其他音频转为 AAC。
- 输出磁盘文件支撑的 VIDEO、视频预览和最终 MP4 路径。
- 每次运行保存 manifest、已完成分块日志、拼接清单和 FFmpeg 日志；失败或中断时保留已完成块。

## 运行要求

- ComfyUI 版本需提供内置 V3 Video API 和帧插值节点。
- 在 `ComfyUI/models/frame_interpolation` 中安装 FILM 或 RIFE `.safetensors` 模型。
- 系统 PATH 中可调用带有 `libx264` 支持的 `ffmpeg`。
- 使用 ComfyUI 已安装的 PyAV、NumPy、PyTorch；本插件不增加 Python 包依赖。

插件不会自动下载模型。

## 安装

将仓库克隆或复制到 `ComfyUI/custom_nodes/ComfyUI-Chunked-Frame-Interpolation`，然后重启 ComfyUI 并刷新浏览器。

## 使用

1. 添加 **Frame Interpolation · Chunked MP4 Output** 节点（分类为 `video/frame interpolation`）。
2. 将 ComfyUI **Load Video** 节点的 `VIDEO` 输出连接到本节点的 `video` 输入。
3. 选择目标帧率和已安装的 FILM/RIFE 模型，然后运行工作流。

节点会将 MP4 保存到 ComfyUI 的 `output` 目录并显示预览。`video` 输出是磁盘文件支撑的 VIDEO，`file_path` 输出最终 MP4 的绝对路径，无需另接保存节点。

示例工作流：[`example_workflows/chunked_interpolation.json`](example_workflows/chunked_interpolation.json)。导入后，在 **Load Video** 节点中选择自己的视频。

## 节点参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `video` | — | ComfyUI VIDEO 输入，建议连接 **Load Video**。 |
| `target_fps` | `60` | 目标帧率；高于源帧率时先插帧，再转到目标帧率。 |
| `model_name` | — | 已安装的 FILM/RIFE 模型；仅在需要插帧时使用。 |
| `chunk_frames` | `8` | 每块最多解码的原始帧数，包含 1 张重叠帧；内存紧张时可设为 `2–4`。 |
| `crf` | `23` | H.264 质量参数，数值越大通常文件越小、画质越低。 |
| `preset` | `fast` | H.264 编码预设：`ultrafast`、`fast`、`medium` 或 `slow`。 |
| `filename_prefix` | `video/interpolation` | ComfyUI 输出路径前缀。 |
| `keep_chunks` | `false` | 成功后是否保留中间分块 MP4；失败或中断时会自动保留。 |

### 帧率处理

插帧倍数为 `ceil(目标帧率 / 源帧率)`。例如 24→60 FPS 使用 3 倍插帧，得到 72 FPS 中间结果，再由 FFmpeg 转成 60 FPS；30→60 FPS 使用 2 倍插帧。处理会保持源视频播放速度和音频时间。若 `target_fps <= 源帧率`，则直接用 FFmpeg 转帧率，不加载插帧模型。

## 输出与恢复信息

每次运行都会在 `ComfyUI/output` 下创建独立目录，避免运行之间互相覆盖。目录内容如下：

```text
result.mp4          最终视频；完成前写入 result.partial.mp4
manifest.json       帧率、倍数、分块、音轨方式和完成状态等信息
segments.jsonl      已完成分块记录
concat.txt          FFmpeg concat 拼接清单
ffmpeg.log          FFmpeg 错误日志
chunks/             处理中间 MP4；keep_chunks=true 时成功后也保留
```

停止运行会结束 FFmpeg，并保留已完成块和日志。目前不支持自动断点续跑。

## 内存与格式说明

对于文件型视频输入，本节点使用 ComfyUI 流式视频解码器（包含 trim、crop、旋转处理），不会调用整段视频组件加载。像素数据主要限于当前块、少量前瞻帧和当前块的插帧结果；实际占用也受块大小、插帧倍数、分辨率和模型影响。音频由 FFmpeg 流式处理。

建议直接连接 **Load Video**。如果上游节点已经将视频展开成 IMAGE batch 或内存型 VIDEO，本节点无法释放上游已占用的内存。其他 VIDEO 类型会先保存到临时文件。下游节点若请求完整视频组件，仍可能将最终视频全部展开到内存。本节点有意不输出整段 IMAGE。

输出为有损 8-bit MP4，不保留透明通道。可变帧率输入按 ComfyUI 的平均帧率规律化；不提供 HDR 色调映射。低帧率且带空间裁剪的输入会先通过 ComfyUI 视频保存流程流式应用裁剪，再由 FFmpeg 转帧率。
