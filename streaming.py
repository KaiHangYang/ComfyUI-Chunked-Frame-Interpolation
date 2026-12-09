from collections import deque
from fractions import Fraction
from itertools import chain, islice, repeat
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

import av
import numpy as np
import torch

from comfy_api.latest import InputImpl, Types


def prepare_source(video, directory):
    """File inputs stay lazy; other VIDEO implementations serialize to disk first."""
    if not isinstance(video, InputImpl.VideoFromFile):
        path = directory / "source.mp4"
        video.save_to(str(path), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
        return InputImpl.VideoFromFile(str(path)), path
    source = video.get_stream_source()
    if isinstance(source, (str, os.PathLike)):
        return video, Path(source)
    path = directory / "source.bin"
    with path.open("wb") as dest:
        shutil.copyfileobj(source, dest, length=1024 * 1024)
    source.seek(0)
    return video, path


def decode_frames(video, check_cancelled):
    with av.open(video.get_stream_source(), mode="r") as container:
        if not container.streams.video:
            raise ValueError("输入没有视频流")
        stream = container.streams.video[0]
        stream.thread_type = "SLICE"
        stream.codec_context.thread_count = 2
        # Reuse native crop, trim, rotation and color conversion, but never the
        # native full-video frame store or audio accumulator. MP4 discards alpha.
        for frame in video._decode_frames(container, stream, None, [], deque(maxlen=0)):
            check_cancelled()
            yield frame


def overlapped_chunks(frames, chunk_frames):
    if chunk_frames < 2:
        raise ValueError("chunk_frames 必须至少为 2")
    frames = iter(frames)
    batch = list(islice(frames, chunk_frames))
    while batch:
        following = next(frames, None)
        final = following is None
        yield batch, final
        if final:
            return
        # Copy the single shared endpoint; do not retain a larger backing array.
        batch = [batch[-1].copy(), following, *islice(frames, chunk_frames - 2)]


def image_tensor(frames):
    array = np.stack(frames)
    images = torch.from_numpy(array).to(dtype=torch.float32)
    if array.dtype == np.uint8:
        images.div_(255)
    return images


def write_chunk(images, path, fps, crf, preset, check_cancelled, tail_repeats=0):
    temporary = path.with_suffix(".partial.mp4")
    height, width = images.shape[1:3]
    try:
        with av.open(str(temporary), mode="w", options={"movflags": "+faststart"}) as output:
            stream = output.add_stream("libx264", rate=fps)
            stream.width, stream.height = width, height
            stream.pix_fmt = "yuv420p" if width % 2 == 0 and height % 2 == 0 else "yuv444p"
            stream.options = {"crf": str(crf), "preset": preset, "bf": "0"}
            stream.codec_context.thread_count = 2
            for index, image in enumerate(chain(images, repeat(images[-1], tail_repeats))):
                check_cancelled()
                pixels = (image[..., :3].detach().to(device="cpu").clamp(0, 1) * 255).round().to(torch.uint8).numpy()
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                frame.pts = index
                frame.time_base = 1 / fps
                output.mux(stream.encode(frame))
            output.mux(stream.encode(None))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def run_ffmpeg(command, log, check_cancelled):
    with log.open("w+") as errors:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=errors)
        try:
            while process.poll() is None:
                check_cancelled()
                time.sleep(0.1)
            check_cancelled()
            if process.returncode:
                errors.seek(max(0, errors.tell() - 4000))
                raise RuntimeError(f"FFmpeg 拼接/音轨处理失败：{errors.read()}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def audio_options(source, source_index):
    with av.open(str(source)) as container:
        audio_codecs = [stream.codec_context.name for stream in container.streams.audio]
    if not audio_codecs:
        return [], "none"
    options = ["-map", f"{source_index}:a?", "-map_metadata", str(source_index)]
    if all(codec in {"aac", "mp3", "alac", "ac3", "eac3"} for codec in audio_codecs):
        return options + ["-c:a", "copy"], "copy"
    return options + ["-c:a", "aac", "-b:a", "192k"], "aac"


def finish_ffmpeg(command, directory, check_cancelled):
    destination = directory / "result.mp4"
    temporary = directory / "result.partial.mp4"
    command += ["-movflags", "+faststart", str(temporary)]
    try:
        run_ffmpeg(command, directory / "ffmpeg.log", check_cancelled)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def join_chunks(ffmpeg, directory, source, video, fps, target_fps, frame_count, crf, preset, check_cancelled):
    start, _ = video.get_active_trim_window()
    audio, audio_mode = audio_options(source, 1)
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
               "-f", "concat", "-safe", "1", "-i", str(directory / "concat.txt")]
    if audio:
        command += ["-ss", str(start), "-i", str(source)]
    command += ["-map", "0:v:0", *audio]
    if fps == target_fps:
        command += ["-c:v", "copy"]
    else:
        command += ["-vf", f"fps={target_fps}", "-c:v", "libx264", "-crf", str(crf), "-preset", preset, "-threads", "2"]
    command += ["-t", f"{float(frame_count / fps):.12f}"]
    return finish_ffmpeg(command, directory, check_cancelled), audio_mode


def convert_fps(ffmpeg, directory, source, video, target_fps, crf, preset, check_cancelled):
    # get_stream_source() intentionally exposes the uncropped file. A crop is
    # materialized through native streaming save_to before the FFmpeg-only path.
    with av.open(str(source)) as container:
        stream = container.streams.video[0]
        raw_dimensions = (stream.width, stream.height)
    audio_source = source
    audio_start, _ = video.get_active_trim_window()
    cropped = video.get_dimensions() != raw_dimensions
    if cropped:
        source = directory / "cropped.mp4"
        check_cancelled()
        video.save_to(str(source), format=Types.VideoContainer.MP4, codec=Types.VideoCodec.H264)
        video = InputImpl.VideoFromFile(str(source))
    start, _ = video.get_active_trim_window()
    audio, audio_mode = audio_options(audio_source, 1 if cropped else 0)
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-ss", str(start),
               "-i", str(source)]
    if cropped and audio:
        command += ["-ss", str(audio_start), "-i", str(audio_source)]
    command += ["-map", "0:v:0", *audio,
               "-vf", f"fps={target_fps}", "-c:v", "libx264", "-crf", str(crf), "-preset", preset,
               "-threads", "2", "-t", f"{video.get_duration():.12f}"]
    return finish_ffmpeg(command, directory, check_cancelled), audio_mode


def render(video, directory, target_fps, chunk_frames, crf, preset,
           keep_chunks, interpolate, check_cancelled, progress):
    """Each model call and encoder own one chunk; the final VIDEO stays file-backed."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("找不到 ffmpeg，请安装 FFmpeg 并加入 PATH")
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError("target_fps 必须为正数")
    if preset not in {"ultrafast", "fast", "medium", "slow"}:
        raise ValueError("不支持的 H.264 preset")
    try:
        video, source = prepare_source(video, directory)
        input_fps = Fraction(video.get_frame_rate())
        if input_fps <= 0:
            raise ValueError("输入视频帧率无效")
        target_fps = Fraction(str(target_fps)).limit_denominator(1000000)
        multiplier = math.ceil(target_fps / input_fps)
        fps = input_fps * multiplier
        duration = video.get_duration()
        estimated_frames = max(1, round(duration * float(input_fps)))
        # Reserve one unit for the final mux; only report 100% after it succeeds.
        progress(0, estimated_frames + 1)
        manifest = {"input_fps": str(input_fps), "output_fps": str(target_fps),
                    "intermediate_fps": str(fps), "multiplier": multiplier,
                    "chunk_frames": chunk_frames, "overlap_frames": 1, "segments": [],
                    "input_frames": 0, "output_frames": 0, "complete": False}
        if multiplier <= 1:
            destination, audio_mode = convert_fps(ffmpeg, directory, source, video, target_fps, crf, preset, check_cancelled)
            with av.open(str(destination)) as output:
                output_frames = output.streams.video[0].frames
            manifest.update(complete=True, mode="ffmpeg_only", audio_mode=audio_mode, result=destination.name,
                            input_frames=None, output_frames=output_frames, intermediate_frames=0)
            (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
            progress(estimated_frames + 1, estimated_frames + 1)
            return destination
        chunks_dir = directory / "chunks"
        chunks_dir.mkdir()
        with (directory / "concat.txt").open("w", encoding="utf-8") as concat, \
                (directory / "segments.jsonl").open("w", encoding="utf-8") as journal:
            frames = decode_frames(video, check_cancelled)
            try:
                for index, (batch, final) in enumerate(overlapped_chunks(frames, chunk_frames)):
                    check_cancelled()
                    images = image_tensor(batch)
                    result = interpolate(images, multiplier)
                    expected = (len(batch) - 1) * multiplier + 1
                    if result.shape[0] != expected:
                        raise RuntimeError(f"官方插帧返回 {result.shape[0]} 帧，预期 {expected} 帧")
                    # The right endpoint belongs to the next chunk, except at EOF.
                    encoded = result if final else result[:-1]
                    path = chunks_dir / f"part_{index:06}.mp4"
                    # Hold the final source frame for its remaining frame period
                    # so output duration and the original audio stay aligned.
                    tail_repeats = multiplier - 1 if final else 0
                    write_chunk(encoded, path, fps, crf, preset, check_cancelled, tail_repeats)
                    count = len(encoded) + tail_repeats
                    del encoded, result, images
                    segment = {"file": path.name, "input_frames": len(batch), "output_frames": count}
                    manifest["segments"].append(segment)
                    manifest["input_frames"] += len(batch) - (1 if index else 0)
                    manifest["output_frames"] += count
                    journal.write(json.dumps(segment) + "\n")
                    journal.flush()
                    concat.write(f"file 'chunks/{path.name}'\n")
                    concat.flush()
                    progress(min(manifest["input_frames"], estimated_frames), estimated_frames + 1)
            finally:
                frames.close()
                (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if not manifest["output_frames"]:
            raise ValueError("所选视频/裁剪范围没有可处理的帧")
        progress(estimated_frames, estimated_frames + 1)
        destination, audio_mode = join_chunks(ffmpeg, directory, source, video, fps, target_fps,
                                              manifest["output_frames"], crf, preset, check_cancelled)
        with av.open(str(destination)) as output:
            output_frames = output.streams.video[0].frames
        manifest.update(complete=True, mode="interpolation", audio_mode=audio_mode, result=destination.name,
                        intermediate_frames=manifest["output_frames"], output_frames=output_frames)
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        if not keep_chunks:
            shutil.rmtree(chunks_dir)
        progress(estimated_frames + 1, estimated_frames + 1)
        return destination
    finally:
        # Only generated staging files live under these fixed names.
        for name in ("source.mp4", "source.bin", "cropped.mp4"):
            (directory / name).unlink(missing_ok=True)
