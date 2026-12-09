from comfy_api.latest import ComfyExtension

from .nodes import ChunkedFrameInterpolation


class ChunkedInterpolationExtension(ComfyExtension):
    async def get_node_list(self):
        return [ChunkedFrameInterpolation]


async def comfy_entrypoint():
    return ChunkedInterpolationExtension()
