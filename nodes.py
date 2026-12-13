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

import comfy.conds
import comfy.k_diffusion.sampling
import comfy.ldm.qwen_image21.model
import comfy.model_base
import comfy.model_management
import comfy.model_state
import comfy.nested_tensor
import comfy.samplers
import comfy.sd
import comfy.utils
import hashlib
import os
import urllib.request
import folder_paths
import nodes

from . import realita_h3_model as h3

CHUNK_FRAMES = 17          # one streaming chunk = 5 latent frames = 17 video frames
DEFAULT_ACTION_FRAMES = 85
# "ACTION:" or "ACTION 102:" separates motion prompts inside one prompt line (Graydient collapses newlines)
_ACTION = re.compile(r"\bACTION(?:\s+(\d+))?\s*:", re.IGNORECASE)
_PICTURE = re.compile(r"(?<!<)\b(?:image|picture)\s*([1-4])\b", re.IGNORECASE)


def split_prompt(text):
    """"<scene> ACTION: a ACTION 51: b" -> (scene, [(a, 85), (b, 51)])."""
    parts = _ACTION.split(text or "")
    scene = parts[0].strip()
    actions = []
    for frames, body in zip(parts[1::2], parts[2::2]):
        if body.strip():
            actions.append((body.strip(), int(frames) if frames else DEFAULT_ACTION_FRAMES))
    return scene, actions


DEFAULT_FRAMES = 124


def fit_canvas(width, height):
    """Multiples of 32; 0 means 640. No upper limit: the platform's run time and the GPU's memory decide."""
    return tuple(max(256, round((side or 640) / 32) * 32) for side in (width, height))


def frame_length(length):
    """Frames at 24 fps, rounded up to H3's 17k+5 grid; 0 means the default. No upper limit: the platform's own applies."""
    frames = max(length or DEFAULT_FRAMES, 22)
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


class RealitaReferenceImage:
    """The main reference picture. Each way a platform can deliver it gets its own widget, so an unused one
    cannot overwrite the picture that was supplied. The log says which one was used."""

    SOURCES = ("image1", "init_image_filename", "init_image_url")

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {name: ("STRING", {"default": ""}) for name in cls.SOURCES}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "load"
    CATEGORY = "Realita"

    def load(self, **values):
        for source in self.SOURCES:
            name = (values.get(source) or "").strip()
            if name and name not in ("<unset>", "example.png"):
                logging.info(f"Realita reference picture from {source}: {name[:200]}")
                if name.startswith(("http://", "https://")):
                    name = _download(name)
                return (nodes.LoadImage().load_image(name)[0],)
        logging.warning("Realita: no reference picture arrived, using the placeholder example.png")
        return (nodes.LoadImage().load_image("example.png")[0],)


def _download(url):
    request = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-RealitaStream"})
    name = "realita_ref_" + hashlib.sha1(url.encode()).hexdigest()[:16]
    with urllib.request.urlopen(request, timeout=60) as response:
        data = response.read()
    with open(os.path.join(folder_paths.get_input_directory(), name), "wb") as f:
        f.write(data)
    return name


class RealitaOptionalImage:
    """An extra reference picture. Left blank it outputs None, which the reference node skips, so an unused
    platform slot adds nothing."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("STRING", {"default": ""})}}

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "load"
    CATEGORY = "Realita"

    def load(self, image):
        name = (image or "").strip()
        if not name:
            return (None,)
        return (nodes.LoadImage().load_image(name)[0],)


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
        # platforms treat < > as their own syntax, so users write "image2" or "picture 2"
        scene = _PICTURE.sub(r"<Picture \1>", scene)
        if "<Picture 1>" not in scene:
            scene = f"The character is the one in <Picture 1>. {scene}".strip()
        motion = " ".join(f"ACTION {frames}: {body}" for body, frames in actions)
        return (scene, motion)


_QUOTED = re.compile(r'["\u201c]([^"\u201c\u201d]+)["\u201d]')


def tag_speech(text):
    """Quoted words -> <d>[English] words</d>, the dialogue form of Realita's own examples."""
    if "<d>" in text:  # already tagged by hand
        return text
    return _QUOTED.sub(lambda m: f"<d>[English] {m.group(1).strip()}</d>", text)


class RealitaSplitPromptTagged(RealitaSplitPrompt):
    """RealitaSplitPrompt with two switches: tag quoted speech, and tell each action when to stop talking.
    Both happen in-graph because platforms strip < > from prompts."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "tag_dialogue": ("INT", {"default": 1, "min": 0, "max": 1}),
            "quiet": ("INT", {"default": 0, "min": 0, "max": 1}),
        }}

    FUNCTION = "split_tagged"

    def split_tagged(self, prompt, tag_dialogue, quiet):
        scene, actions = split_prompt(prompt)
        out = []
        for body, frames in actions:
            spoken = bool(_QUOTED.search(body))
            if tag_dialogue:
                body = tag_speech(body)
            if quiet:
                body = body.rstrip(" .") + ("." if not body.rstrip().endswith("</d>") else "")
                body += (" After the line they stop talking and keep their mouth closed." if spoken
                         else " They do not speak; their mouth stays closed.")
            out.append((body, frames))
        if tag_dialogue:
            scene = tag_speech(scene)
        scene = self.split(scene)[0]
        motion = " ".join(f"ACTION {frames}: {body}" for body, frames in out)
        logging.info("Realita scene prompt: %s", scene)
        logging.info("Realita motion prompts: %s", motion)
        return (scene, motion)


def silent_chunks(prompt, chunk_count):
    """Indices of streaming chunks that belong to a beat with no quoted line. Beats map to chunks the way the
    sampler maps them; the last one holds to the end."""
    scene, actions = split_prompt(prompt)
    if not actions:
        return []  # a scene-only prompt is left to H3
    starts, start = [], 0
    for _, frames in actions:
        starts.append(start)
        start += max(1, round(frames / CHUNK_FRAMES))
    silent = []
    for i, (body, _) in enumerate(actions):
        end = starts[i + 1] if i + 1 < len(actions) else chunk_count
        if not _QUOTED.search(body) and "<d>" not in body:
            silent.extend(range(starts[i], min(end, chunk_count)))
    return silent


def room_tone(samples, rate):
    """Quiet low-passed stereo noise: a stand-in ambience that contains no voice."""
    import torchaudio
    noise = torch.randn((1, 2, samples), generator=torch.Generator().manual_seed(0))
    noise = torchaudio.functional.lowpass_biquad(noise, rate, 500.0)
    return noise * (0.015 / noise.pow(2).mean().sqrt())


class RealitaLockSilentAudio:
    """Fills the audio of unscripted beats with ambience and masks it from denoising, so H3 generates only the
    picture there and cannot invent speech."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT",),
            "audio_vae": ("VAE",),
            "prompt": ("STRING", {"multiline": True, "default": ""}),
            "enable": ("INT", {"default": 1, "min": 0, "max": 1}),
        }}

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "lock"
    CATEGORY = "Realita"

    def lock(self, latent, audio_vae, prompt, enable):
        if not enable:
            return (latent,)
        video, audio = latent["samples"].unbind()
        audio_t = audio.shape[-1]
        chunks = h3.stream_chunks(video.shape[2], audio_t)
        silent = silent_chunks(prompt, len(chunks))
        if not silent:
            logging.info("Realita audio lock: every beat has a line, nothing locked")
            return (latent,)
        rate = getattr(audio_vae, "audio_sample_rate", 32000)
        tone = room_tone(audio_t * rate // 40, rate)
        encoded = audio_vae.encode(tone.movedim(1, -1))
        if encoded.shape[1:3] != audio.shape[1:3]:
            raise ValueError(f"audio VAE gave {tuple(encoded.shape)}, the latent is {tuple(audio.shape)}")
        audio = audio.clone()
        mask = torch.ones((1, 1, audio.shape[2], audio_t))
        for c in silent:
            _, _, a0, a1 = chunks[c]
            a1 = min(a1, encoded.shape[-1])
            audio[..., a0:a1] = encoded[..., a0:a1].to(audio)
            mask[..., a0:a1] = 0.0
        logging.info("Realita audio lock: chunks %s of %d (%.1f s of %.1f s)", silent, len(chunks),
                     float((mask[0, 0, 0] == 0).sum()) / 40, audio_t / 40)
        out = latent.copy()
        out["samples"] = comfy.nested_tensor.NestedTensor([video, audio])
        out["noise_mask"] = comfy.nested_tensor.NestedTensor(
            [torch.ones((1, 1) + tuple(video.shape[2:])), mask])
        return (out,)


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


def _clock():
    """Seconds since ComfyUI started: hosted runners time a job from there."""
    return time.time() - psutil.Process().create_time()


def _stream_writable_model(guider, diffusion_model, latent_shapes, motion):
    """The PR's BaseModel.extra_conds and stream_writable_model steps, done here so core stays untouched: motion
    prompts go into the payload, and every cond gets its own StreamCache."""
    dtype = guider.inner_model.get_dtype_inference()
    caches = []
    for conditions in guider.conds.values():
        for cond in conditions:
            cond["model_conds"] = c = cond["model_conds"].copy()
            payload = c["minimax_payload"].cond
            if motion:
                payload["motion_prompts"] = [(diffusion_model.preprocess_text_embeds(
                    embeds.to(device=guider.model_patcher.load_device, dtype=dtype))[0], tags, start)
                    for embeds, tags, start in motion]
            cache = diffusion_model.stream_cache(latent_shapes, c["c_crossattn"].cond.shape[1], payload, dtype)
            c["minimax_stream_cache"] = comfy.conds.CONDConstant(cache)
            caches.append(cache)
    return comfy.ldm.qwen_image21.model.KVCacheModel([slot for cache in caches for slot in cache.slots])


def sample_realita_streaming(model, x, sigmas, extra_args=None, callback=None, disable=None, motion=()):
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

    cache_model = _stream_writable_model(guider, diffusion_model, shapes, list(motion))
    # the K/V caches load as a writable model that dynamic VRAM pages like weights, released when the node ends
    state = comfy.model_state.ModelState()
    state.load(cache_model, x.device)
    comfy.model_management.register_ephemeral_model(state)
    transformer_options = extra_args["model_options"].setdefault("transformer_options", {})
    # not a dict: calc_cond_batch rebuilds nested dicts of transformer_options on every call
    stream = SimpleNamespace(chunk=0, commit=False)
    transformer_options["minimax_h3_stream"] = stream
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
        transformer_options.pop("minimax_h3_stream", None)
    return x


class RealitaStreamingSampler:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "clip": ("CLIP",),
            "motion_prompts": ("STRING", {"multiline": True, "default": ""}),
        }}

    RETURN_TYPES = ("SAMPLER",)
    FUNCTION = "build"
    CATEGORY = "Realita"

    def build(self, clip, motion_prompts):
        leading, actions = split_prompt(motion_prompts)
        if leading:
            actions.insert(0, (leading, DEFAULT_ACTION_FRAMES))
        logging.info("Realita encoding %d motion prompts at %.0f s", len(actions), _clock())
        motion, start = [], 0
        for text, frames in actions:
            cond = clip.encode_from_tokens_scheduled(clip.tokenize(text))
            motion.append((cond[0][0], cond[0][1].get("minimax_token_tags"), start))
            start += max(1, round(frames / CHUNK_FRAMES))
        sampler = comfy.samplers.KSAMPLER(sample_realita_streaming, extra_options={"motion": motion})
        return (sampler,)


NODE_CLASS_MAPPINGS = {
    "RealitaSettings": RealitaSettings,
    "RealitaSplitPrompt": RealitaSplitPrompt,
    "RealitaSplitPromptTagged": RealitaSplitPromptTagged,
    "RealitaOptionalImage": RealitaOptionalImage,
    "RealitaLockSilentAudio": RealitaLockSilentAudio,
    "RealitaReferenceImage": RealitaReferenceImage,
    "RealitaModelLoader": RealitaModelLoader,
    "RealitaStreamingSampler": RealitaStreamingSampler,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "RealitaSettings": "Realita Settings",
    "RealitaSplitPrompt": "Realita Split Prompt",
    "RealitaSplitPromptTagged": "Realita Split Prompt (tagged speech)",
    "RealitaOptionalImage": "Realita Optional Reference Image",
    "RealitaLockSilentAudio": "Realita Lock Silent Audio",
    "RealitaReferenceImage": "Realita Reference Image",
    "RealitaModelLoader": "Realita Model Loader",
    "RealitaStreamingSampler": "Realita Streaming Sampler",
}
