# ComfyUI Chunked Frame Interpolation

A ComfyUI video frame interpolation node that processes videos in overlapping chunks and writes the result directly to MP4. It reuses ComfyUI's built-in FILM/RIFE models and interpolation implementation, preserves the source audio, and keeps the final video file-backed instead of expanding the whole clip into an IMAGE batch.

[中文说明](README_zh.md)

## Features

- Chunked decode, interpolation, and H.264 encoding to keep working memory bounded by the current chunk rather than total video length.
- One-frame overlap between chunks, with boundary handling to avoid missing or duplicated interpolated frames.
- Automatic interpolation multiplier: `ceil(target_fps / source_fps)`. FFmpeg converts the intermediate frame rate to the requested target frame rate while preserving playback speed.
- FFmpeg-only frame-rate conversion when the target frame rate is no higher than the source rate; no interpolation model is loaded in this mode.
- Audio stream preservation: common MP4 audio codecs (AAC, MP3, ALAC, AC-3, E-AC-3) are copied; other codecs are converted to AAC.
- File-backed VIDEO output and an output preview, plus a final MP4 path.
- Per-run manifest, completed-segment journal, concat list, and FFmpeg log for diagnosis. Completed chunks are retained after failure or interruption.

## Requirements

- A ComfyUI version that provides the built-in V3 Video API and frame interpolation nodes.
- A FILM or RIFE `.safetensors` model installed in `ComfyUI/models/frame_interpolation`.
- `ffmpeg` available on `PATH`, built with `libx264` support.
- ComfyUI's existing PyAV, NumPy, and PyTorch dependencies. This extension adds no Python package dependencies.

The extension does not download models automatically.

## Installation

Clone or copy this repository into `ComfyUI/custom_nodes/ComfyUI-Chunked-Frame-Interpolation`, then restart ComfyUI and refresh the browser.

## Usage

1. Add **Frame Interpolation · 分块写入 MP4** (under `video/frame interpolation`).
2. Connect the `VIDEO` output of ComfyUI's **Load Video** node to its `video` input.
3. Choose the target frame rate and an installed FILM/RIFE model, then queue the workflow.

The node saves an MP4 under ComfyUI's `output` directory and displays a preview. Its `video` output is file-backed; `file_path` contains the absolute path to the finished MP4. No additional save node is needed.

An example workflow is available at [`example_workflows/chunked_interpolation.json`](example_workflows/chunked_interpolation.json). Import it and select an input video in **Load Video**.

## Node inputs

| Input | Default | Description |
| --- | --- | --- |
| `video` | — | ComfyUI VIDEO input; connect a video source such as **Load Video**. |
| `target_fps` | `60` | Desired output frame rate. If above the source rate, interpolation is applied before conversion to this rate. |
| `model_name` | — | Installed FILM/RIFE model. Used only when interpolation is needed. |
| `chunk_frames` | `8` | Maximum original frames decoded per chunk, including the one-frame overlap. Use `2–4` to reduce chunk memory use. |
| `crf` | `23` | H.264 quality setting; a higher value generally produces a smaller, lower-quality file. |
| `preset` | `fast` | H.264 encoder preset: `ultrafast`, `fast`, `medium`, or `slow`. |
| `filename_prefix` | `video/interpolation` | ComfyUI output path prefix. |
| `keep_chunks` | `false` | Keep intermediate chunk MP4 files after a successful run. Chunks are kept automatically on failure or interruption. |

### Frame-rate behavior

The interpolation multiplier is calculated as `ceil(target_fps / source_fps)`. For example, 24→60 FPS uses 3× interpolation to produce 72 FPS, then FFmpeg converts to 60 FPS. A 30→60 FPS conversion uses 2× interpolation. The source playback speed and audio timing are preserved. When `target_fps <= source_fps`, FFmpeg changes the frame rate directly without loading an interpolation model.

## Output and recovery files

Each run gets its own directory under `ComfyUI/output`, avoiding collisions between runs. It contains:

```text
result.mp4          Finished video (written as result.partial.mp4 until complete)
manifest.json       Frame-rate, multiplier, segment, audio-mode, and completion metadata
segments.jsonl      Journal of completed chunks
concat.txt          FFmpeg concat input list
ffmpeg.log          FFmpeg error log
chunks/             Intermediate MP4s while processing, or after success if keep_chunks=true
```

Stopping a run terminates FFmpeg and leaves completed chunks and the journal for inspection. Automatic resume is not currently supported.

## Memory and format notes

For file-backed video input, the node uses ComfyUI's streaming video decoder (including trim, crop, and rotation handling) and does not call the full-video component loader. Pixel memory is limited to the current chunk, a small look-ahead, and that chunk's interpolated result; actual usage also depends on chunk size, multiplier, resolution, and model. Audio is handled as a stream by FFmpeg.

Prefer connecting **Load Video** directly. If an upstream node has already expanded the video into an IMAGE batch or in-memory VIDEO, this node cannot release that upstream allocation. Other VIDEO implementations are first serialized to a temporary file. Downstream nodes that request full video components may expand the finished video into memory. This node intentionally does not output a full IMAGE batch.

Output is lossy 8-bit MP4 and does not preserve alpha. Variable-frame-rate input is regularized using ComfyUI's average frame-rate behavior. HDR tone mapping is not provided. Low-frame-rate inputs with spatial cropping are streamed through ComfyUI's video save path before FFmpeg frame-rate conversion.

