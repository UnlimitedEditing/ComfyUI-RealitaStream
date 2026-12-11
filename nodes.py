# SPDX-License-Identifier: GPL-3.0-or-later
"""SenseNova-Realita streaming for ComfyUI builds that don't ship PR #18366 yet.

Nothing in core stays patched: the loader makes core build the vendored H3 model class only for
its own load, and the sampler talks to it through transformer_options."""
import contextlib
import logging
import re
import time
from types import SimpleNamespace

import psutil
import torch

import comfy.k_diffusion.sampling
import comfy.model_base
import comfy.model_management
import comfy.samplers
import comfy.sd
import comfy.utils
import folder_paths

from . import realita_h3_model as h3

CHUNK_FRAMES = 17          # one streaming chunk = 5 latent frames = 17 video frames
DEFAULT_ACTION_FRAMES = 85
# "ACTION:" or "ACTION 102:" separates motion prompts inside one prompt line (Graydient collapses newlines)
_ACTION = re.compile(r"\bACTION(?:\s+(\d+))?\s*:", re.IGNORECASE)


def split_prompt(text):
    """"<scene> ACTION: a ACTION 51: b" -> (scene, [(a, 85), (b, 51)])."""
    parts = _ACTION.split(text or "")
    scene = parts[0].strip()
    actions = []
    for frames, body in zip(parts[1::2], parts[2::2]):
        if body.strip():
            actions.append((body.strip(), int(frames) if frames else DEFAULT_ACTION_FRAMES))
    return scene, actions


MAX_AREA = 640 * 640        # what fits Graydient's run limit; raise once real timings exist
DEFAULT_FRAMES = 124
MAX_FRAMES = 243           # about 10 s at 24 fps


def fit_canvas(width, height, max_area=MAX_AREA):
    """Multiples of 32 with the area capped; 0 means 640. Done here so a platform default never rejects a job."""
    width, height = width or 640, height or 640
    scale = min(1.0, (max_area / (width * height)) ** 0.5)
    return tuple(max(256, round(side * scale / 32) * 32) for side in (width, height))


def frame_length(length):
    """Frames at 24 fps, rounded up to H3's 17k+5 grid; 0 means the default."""
    frames = min(max(length or DEFAULT_FRAMES, 22), MAX_FRAMES)
    return max(0, -(-(frames - 5) // 17)) * 17 + 5


class RealitaSettings:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "width": ("INT", {"default": 640, "min": 0, "max": 8192}),
            "height": ("INT", {"default": 640, "min": 0, "max": 8192}),
            "frames": ("INT", {"default": DEFAULT_FRAMES, "min": 0, "max": 100000}),
        }}

    RETURN_TYPES = ("INT", "INT", "INT")
    RETURN_NAMES = ("width", "height", "length")
    FUNCTION = "fit"
    CATEGORY = "Realita"

    def fit(self, width, height, frames):
        return (*fit_canvas(width, height), frame_length(frames))


class RealitaSplitPrompt:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"prompt": ("STRING", {"multiline": True, "default": ""})}}

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("scene_prompt", "motion_prompts")
    FUNCTION = "split"
    CATEGORY = "Realita"

    def split(self, prompt):
        scene, actions = split_prompt(prompt)
        # <Picture 1> is how ref2va prompts point at the reference image
        if "<Picture" not in scene:
            scene = f"The character is the one in <Picture 1>. {scene}".strip()
        motion = " ".join(f"ACTION {frames}: {body}" for body, frames in actions)
        return (scene, motion)


@contextlib.contextmanager
def vendored_h3():
    """Make core build H3 models from the vendored class for the duration of one load. Patches
    BaseModel wiring rather than the module attribute: newer core binds that class at import time."""
    cls = comfy.model_base.MiniMaxH3
    original = cls.__init__

    def init(self, model_config, model_type=comfy.model_base.ModelType.FLOW_AV, device=None, **kwargs):
        comfy.model_base.BaseModel.__init__(self, model_config, model_type, device=device, unet_model=h3.MiniMaxH3Model)

    cls.__init__ = init
    try:
        yield
    finally:
        cls.__init__ = original


class RealitaModelLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"unet_name": (folder_paths.get_filename_list("diffusion_models"),)}}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "Realita"

    def load(self, unet_name):
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        with vendored_h3():
            model = comfy.sd.load_diffusion_model(path)
        if not isinstance(model.model.diffusion_model, h3.MiniMaxH3Model):
            raise ValueError(f"{unet_name} did not load as a MiniMax H3 model")
        return (model,)


def _cache_bytes(diffusion_model, plan, text_len, ref_rows, motion):
    attn = diffusion_model.blocks[0].attn
    rows = text_len + ref_rows + max([e.shape[1] for e, _, _ in motion] or [0])
    # one extra video + audio entry is alive while a commit replaces old ones
    slots = plan.chunk_slots()
    rows += sum((count + 1) * size for count, size in slots.values())
    return rows * attn.heads * attn.head_dim * 2 * len(diffusion_model.blocks)  # int8 K and V


def _clock():
    """Seconds since ComfyUI started: hosted runners time a job from there."""
    return time.time() - psutil.Process().create_time()


def sample_realita_streaming(model, x, sigmas, extra_args=None, callback=None, disable=None, motion=(), cache_device="auto"):
    """Block-causal chunk sampler: every chunk runs all sigmas as x0 plus fresh noise, then a clean
    pass commits it to the KV cache. The model computes only the current chunk of the full latent."""
    logging.info("Realita sampling starts at %.0f s", _clock())
    noise_sampler = comfy.k_diffusion.sampling.default_noise_sampler(x, seed=extra_args.get("seed", None))
    guider = model.inner_model
    model_sampling = guider.model_patcher.get_model_object("model_sampling")
    diffusion_model = guider.inner_model.diffusion_model
    if not isinstance(diffusion_model, h3.MiniMaxH3Model):
        raise ValueError("Realita Streaming Sampler needs the model from Realita Model Loader")
    if len(guider.conds) != 1:
        raise ValueError("Realita runs at cfg 1: use BasicGuider (positive conditioning only)")
    shapes = guider.inner_model.latent_shapes
    if shapes is None or len(shapes) != 2:
        raise ValueError("Realita needs the video+audio latent from MiniMaxH3ReferenceToVideo")
    video_shape, audio_shape = shapes
    chunks = h3.stream_chunks(video_shape[2], audio_shape[-1])

    store_device = None
    if cache_device == "cpu":
        store_device = torch.device("cpu")
    elif cache_device == "auto" and x.device.type != "cpu":
        cond = next(iter(guider.conds.values()))[0]["model_conds"]
        payload = cond["minimax_payload"].cond
        plan = diffusion_model.stream_plan(shapes, payload, list(motion))
        text_len = cond["c_crossattn"].cond.shape[1]
        refs = payload.get("refs")
        ref_rows = 0
        if refs:
            layout = h3.PackedLayout(text_len, 0, video_shape[3], video_shape[4], 0, refs=refs)
            ref_rows = layout.position_ids.shape[0] - text_len
        need = _cache_bytes(diffusion_model, plan, text_len, ref_rows, motion)
        comfy.model_management.free_memory(need * 1.2, x.device, keep_loaded=comfy.model_management.current_loaded_models[:1])
        free = comfy.model_management.get_free_memory(x.device)
        if free < need * 1.2:
            store_device = torch.device("cpu")
        logging.info("Realita KV cache: %.1f GB needed, %.1f GB free, stored on %s",
                     need / 1e9, free / 1e9, store_device or x.device)

    transformer_options = extra_args["model_options"].setdefault("transformer_options", {})
    # not a dict: calc_cond_batch rebuilds nested dicts of transformer_options on every call
    stream = SimpleNamespace(chunk=0, commit=False, cache=None, motion=list(motion), store_device=store_device)
    transformer_options["realita_stream"] = stream
    s_in = x.new_ones([x.shape[0]])
    steps = len(sigmas) - 1
    try:
        for c, (f0, f1, a0, a1) in enumerate(chunks):
            comfy.model_management.throw_exception_if_processing_interrupted()
            video_mask = torch.zeros(video_shape, dtype=torch.bool, device=x.device)
            video_mask[:, :, f0:f1] = True
            audio_mask = torch.zeros(audio_shape, dtype=torch.bool, device=x.device)
            audio_mask[..., a0:a1] = True
            chunk_mask = comfy.utils.pack_latents([video_mask, audio_mask])[0]
            stream.chunk = c
            stream.commit = False
            for i in range(steps):
                denoised = torch.where(chunk_mask, model(x, sigmas[i] * s_in, **extra_args), x)
                if callback is not None:
                    callback({"x": x, "i": (c * steps + i) // len(chunks), "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})
                if sigmas[i + 1] > 0:
                    denoised = model_sampling.noise_scaling(sigmas[i + 1], noise_sampler(sigmas[i], sigmas[i + 1]), denoised)
                x = torch.where(chunk_mask, denoised, x)
            if c + 1 < len(chunks):
                stream.commit = True
                model(x, 0 * s_in, **extra_args)
            logging.info("Realita chunk %d/%d done at %.0f s", c + 1, len(chunks), _clock())
    finally:
        transformer_options.pop("realita_stream", None)
        stream.cache = None
    return x


class RealitaStreamingSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",),
            "motion_prompts": ("STRING", {"multiline": True, "default": ""}),
            "cache_device": (["auto", "gpu", "cpu"],),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "build"
    CATEGORY = "Realita"

    def build(self, clip, motion_prompts, cache_device):
        leading, actions = split_prompt(motion_prompts)
        if leading:
            actions.insert(0, (leading, DEFAULT_ACTION_FRAMES))
        logging.info("Realita encoding %d motion prompts at %.0f s", len(actions), _clock())
        motion, start = [], 0
        for text, frames in actions:
            cond = clip.encode_from_tokens_scheduled(clip.tokenize(text))
            motion.append((cond[0][0], cond[0][1].get("minimax_token_tags"), start))
            start += max(1, round(frames / CHUNK_FRAMES))
        sampler = comfy.samplers.KSAMPLER(sample_realita_streaming, extra_options={"motion": motion, "cache_device": cache_device})
        return (sampler,)


NODE_CLASS_MAPPINGS = {
    "RealitaSettings": RealitaSettings,
    "RealitaSplitPrompt": RealitaSplitPrompt,
    "RealitaModelLoader": RealitaModelLoader,
    "RealitaStreamingSampler": RealitaStreamingSampler,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RealitaSettings": "Realita Settings",
    "RealitaSplitPrompt": "Realita Split Prompt",
    "RealitaModelLoader": "Realita Model Loader",
    "RealitaStreamingSampler": "Realita Streaming Sampler",
}
