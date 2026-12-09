import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

sys.path.insert(0, os.environ.get("COMFYUI_PATH", "/home/k/Programs/ComfyUI"))
import comfy.cli_args
comfy.cli_args.args.cpu = True
import av
import numpy as np
import torch
from comfy_api.latest import InputImpl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streaming import render, write_chunk


def no_cancel():
    pass


def no_progress(current, total):
    pass


def linear_interpolate(images, multiplier):
    frames = []
    for left, right in zip(images[:-1], images[1:]):
        frames.extend(torch.lerp(left, right, index / multiplier) for index in range(multiplier))
    frames.append(images[-1])
    return torch.stack(frames)


class LazyVideo(InputImpl.VideoFromFile):
    def get_components(self):
        raise AssertionError("Full-video get_components must never be called")


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="test-chunked-vfi-")
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def source(self, count=11):
        images = torch.stack([torch.full((32, 48, 3), i / 16) for i in range(count)])
        path = self.root / "source.mp4"
        write_chunk(images, path, Fraction(12), 1, "fast", no_cancel)
        return path

    def run_render(self, source, name="result", **kwargs):
        directory = self.root / name
        directory.mkdir()
        calls = []

        def interpolate(images, multiplier):
            calls.append(len(images))
            return linear_interpolate(images, multiplier)

        options = dict(target_fps=36, chunk_frames=4, crf=10, preset="fast",
                       keep_chunks=True, interpolate=interpolate, check_cancelled=no_cancel, progress=no_progress)
        options.update(kwargs)
        result = render(source, directory, **options)
        return result, json.loads((directory / "manifest.json").read_text()), calls

    def test_overlap_exact_tail_and_bounded_model_calls(self):
        for count in (1, 2, 10, 11):
            with self.subTest(count=count):
                result, manifest, calls = self.run_render(LazyVideo(str(self.source(count))), name=f"n{count}")
                self.assertLessEqual(max(calls), 4)
                expected = count * 3
                self.assertEqual(manifest["output_frames"], expected)
                self.assertEqual(manifest["input_frames"], count)
                with av.open(str(result)) as video:
                    self.assertEqual(video.streams.video[0].average_rate, Fraction(36))
                    means = [float(frame.to_ndarray(format="rgb24").mean()) for frame in video.decode(video=0)]
                self.assertEqual(len(means), expected)
                # Every temporal sample, including chunk boundaries, appears once.
                for index, mean in enumerate(means):
                    self.assertAlmostEqual(mean, min(index / 3, count - 1) / 16 * 255, delta=3)
                self.assertEqual(manifest["audio_mode"], "none")

    def test_trim_and_crop_are_applied_without_materializing(self):
        path = self.source(12)
        video = LazyVideo(str(path), start_time=0.25, duration=0.5, crop=(2, 2, 24, 20))
        result, manifest, _ = self.run_render(video)
        self.assertEqual(manifest["input_frames"], 6)
        self.assertEqual(manifest["output_frames"], 18)
        with av.open(str(result)) as output:
            self.assertEqual((output.streams.video[0].width, output.streams.video[0].height), (24, 20))

    def audio_source(self, codec="aac"):
        path = self.source(12)
        dest = self.root / ("audio.mkv" if codec == "pcm_s16le" else "audio.mp4")
        subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(path),
                        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000", "-map", "0:v:0",
                        "-map", "1:a:0", "-c:v", "copy", "-c:a", codec, "-t", "1", str(dest)], check=True)
        return dest

    def test_audio_copy_at_intermediate_and_target_fps_and_cleanup(self):
        path = self.audio_source()
        source_packets = set()
        with av.open(str(path)) as source:
            for packet in source.demux(audio=0):
                if packet.size:
                    source_packets.add(bytes(packet))
        for target_fps in (36, 25):
            with self.subTest(target_fps=target_fps):
                result, manifest, _ = self.run_render(LazyVideo(str(path)), name=str(target_fps),
                                                       target_fps=target_fps, keep_chunks=False)
                self.assertFalse((result.parent / "chunks").exists())
                self.assertEqual(manifest["audio_mode"], "copy")
                with av.open(str(result)) as output:
                    self.assertEqual(len(output.streams.audio), 1)
                    self.assertEqual(output.streams.audio[0].codec_context.name, "aac")
                    audio_duration = float(output.streams.audio[0].duration * output.streams.audio[0].time_base)
                    self.assertEqual(output.streams.video[0].average_rate, Fraction(target_fps))
                    self.assertEqual(output.streams.video[0].frames, target_fps)
                    self.assertAlmostEqual(audio_duration, 1, delta=0.04)
                    self.assertTrue(all(bytes(packet) in source_packets for packet in output.demux(audio=0) if packet.size))

    def test_no_interpolation_for_lower_or_equal_target(self):
        path = self.audio_source()

        def unexpected_interpolation(images, multiplier):
            self.fail("目标帧率不高于原帧率时，不应调用插帧模型")

        for fps in (6, 12):
            result, manifest, _ = self.run_render(LazyVideo(str(path)), name=f"direct{fps}", target_fps=fps,
                                                   interpolate=unexpected_interpolation)
            self.assertEqual(manifest["mode"], "ffmpeg_only")
            self.assertEqual(manifest["output_frames"], fps)
            self.assertFalse((result.parent / "chunks").exists())
            with av.open(str(result)) as output:
                self.assertEqual(output.streams.video[0].average_rate, Fraction(fps))
                self.assertEqual(len(output.streams.audio), 1)

    def test_ffmpeg_only_trim_and_crop(self):
        path = self.audio_source()
        video = LazyVideo(str(path), start_time=0.25, duration=0.5, crop=(2, 2, 24, 20))
        result, manifest, _ = self.run_render(video, target_fps=6)
        self.assertEqual(manifest["output_frames"], 3)
        with av.open(str(result)) as output:
            self.assertEqual((output.streams.video[0].width, output.streams.video[0].height), (24, 20))
            self.assertEqual(len(output.streams.audio), 1)

    def test_fractional_source_and_target_rates(self):
        path = self.root / "fractional.mp4"
        write_chunk(torch.zeros(10, 32, 48, 3), path, Fraction(25, 2), 10, "fast", no_cancel)
        result, manifest, _ = self.run_render(LazyVideo(str(path)), target_fps=29.97)
        self.assertEqual(manifest["multiplier"], 3)
        self.assertEqual(manifest["intermediate_fps"], "75/2")
        with av.open(str(result)) as output:
            self.assertEqual(output.streams.video[0].average_rate, Fraction(2997, 100))
            self.assertEqual(output.streams.video[0].frames, 24)

    def test_mp4_incompatible_audio_is_retained_as_aac(self):
        result, manifest, _ = self.run_render(LazyVideo(str(self.audio_source("pcm_s16le"))))
        self.assertEqual(manifest["audio_mode"], "aac")
        with av.open(str(result)) as output:
            self.assertEqual(output.streams.audio[0].codec_context.name, "aac")

    def test_cancel_retains_finished_chunks(self):
        video = LazyVideo(str(self.source()))
        directory = self.root / "cancel"
        directory.mkdir()

        def cancel_after_first_chunk():
            if (directory / "chunks" / "part_000000.mp4").exists():
                raise RuntimeError("cancelled")

        with self.assertRaisesRegex(RuntimeError, "cancelled"):
            render(video, directory, 36, 4, 23, "fast", False,
                   linear_interpolate, cancel_after_first_chunk, no_progress)
        self.assertTrue((directory / "chunks" / "part_000000.mp4").exists())
        self.assertFalse((directory / "result.mp4").exists())
        self.assertFalse(json.loads((directory / "manifest.json").read_text())["complete"])


if __name__ == "__main__":
    unittest.main()
