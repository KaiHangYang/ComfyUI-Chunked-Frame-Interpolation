import logging
from functools import partial
from pathlib import Path
import tempfile
from types import FunctionType, MethodType, SimpleNamespace

import folder_paths
import torch
from tqdm import tqdm
from comfy import model_management
from comfy.utils import ProgressBar
from comfy_api.latest import InputImpl, io, ui
from comfy_extras.nodes_frame_interpolation import FrameInterpolate, FrameInterpolationModelLoader
from comfy_extras.frame_interpolation_models.film_net import FILMNet

from .streaming import render


def _film_forward(self, img0, img1, timestep=0.5, cache=None):
    # The native OOM fallback expands one frame pair across several timesteps.
    # FILM.forward() assumes a scalar; its multi-timestep method handles this pair.
    timesteps = timestep.mean(dim=(1, 2, 3)).tolist() if isinstance(timestep, torch.Tensor) else [timestep]
    return self.forward_multi_timestep(img0[:1], img1[:1], timesteps, cache=cache)


class ChunkedFrameInterpolation(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="ChunkedFrameInterpolation",
            display_name="Frame Interpolation · 分块写入 MP4",
            category="video/frame interpolation",
            description="复用官方 FILM/RIFE 插帧。逐块解码、插帧和编码，自动去除重叠端点并拼接，保留音轨。输出磁盘 VIDEO，不展开整段 IMAGE。",
            inputs=[
                io.Video.Input("video"),
                io.Float.Input("target_fps", default=60.0, min=0.001, max=1000.0, step=0.01,
                               tooltip="目标帧率。自动取 ceil(目标/原帧率) 倍插帧，再由 FFmpeg 转到目标帧率；目标不高于原帧率时直接 FFmpeg。"),
                io.Combo.Input("model_name", options=folder_paths.get_filename_list("frame_interpolation")),
                io.Int.Input("chunk_frames", default=8, min=2, max=256,
                             tooltip="每块最多解码的原始帧数，含 1 帧 overlap；内存紧张时设为 2~4。"),
                io.Int.Input("crf", default=23, min=1, max=51, tooltip="H.264 质量，数值越大文件越小。"),
                io.Combo.Input("preset", options=["fast", "medium", "ultrafast", "slow"]),
                io.String.Input("filename_prefix", default="video/interpolation"),
                io.Boolean.Input("keep_chunks", default=False,
                                 tooltip="成功后保留分块 MP4；失败或中断时始终保留已完成的块。"),
            ],
            outputs=[io.Video.Output("video"), io.String.Output("file_path")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, video, target_fps, model_name, chunk_frames, crf,
                preset, filename_prefix, keep_chunks):
        model = None
        progress = ProgressBar(10000)
        console = tqdm(total=10000, desc="Video interpolation", unit="step")
        completed_frames, total_frames = 0, 1

        def show_progress(value):
            value = max(console.n, min(9999, int(10000 * value / total_frames)))
            progress.update_absolute(value)
            console.update(value - console.n)

        def report_progress(value, total):
            nonlocal completed_frames, total_frames
            completed_frames, total_frames = value, total
            if value >= total:
                progress.update_absolute(10000)
                console.update(10000 - console.n)
            else:
                show_progress(value)
                if value >= total - 1:
                    console.set_description("Video finalizing / 拼接与音轨处理")

        def interpolate(images, multiplier):
            nonlocal model
            if model is None:
                model = FrameInterpolationModelLoader.execute(model_name)[0]
                if isinstance(model.model, FILMNet):
                    # Only adapt this node's model instance, leaving core nodes unchanged.
                    model.model.forward = MethodType(_film_forward, model.model)

            class BlockProgress:
                def __init__(self, total):
                    self.total, self.current = total, 0

                def update(self, value):
                    self.current += value
                    fraction = self.current / max(1, self.total)
                    show_progress(completed_frames + (len(images) - 1) * fraction)

            # Bind progress reporters in a private function namespace. Do not
            # replace global hooks or affect other nodes running concurrently.
            native = FrameInterpolate.execute.__func__
            scope = dict(native.__globals__)
            scope["comfy"] = SimpleNamespace(utils=SimpleNamespace(ProgressBar=BlockProgress))
            scope["tqdm"] = partial(tqdm, disable=True)
            run = FunctionType(native.__code__, scope, native.__name__, native.__defaults__, native.__closure__)
            return run(FrameInterpolate, model, images, multiplier)[0]

        parent, filename, counter, _, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory())
        directory = Path(tempfile.mkdtemp(prefix=f"{filename}_{counter:05}_", dir=parent))
        try:
            path = render(video, directory, target_fps, chunk_frames, crf, preset,
                          keep_chunks, interpolate,
                          model_management.throw_exception_if_processing_interrupted, report_progress)
        except BaseException:
            logging.error("分块插帧未完成，已写入的块保留在 %s", directory)
            raise
        finally:
            console.close()
        subfolder = str(directory.relative_to(folder_paths.get_output_directory()))
        return io.NodeOutput(InputImpl.VideoFromFile(str(path)), str(path),
                             ui=ui.PreviewVideo([ui.SavedResult(path.name, subfolder, io.FolderType.output)]))
