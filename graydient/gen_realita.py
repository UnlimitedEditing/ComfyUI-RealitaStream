"""Writes the Graydient backup JSONs for SenseNova-Realita.

    python gen_realita.py /path/to/graydient-workflow-tooling-unofficial

realita            character image + scene prompt + ACTION: motion prompts -> video with speech
audio2ref-realita  the same, plus a reference voice clip (RefA2VA); was realita-voice until v15
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "graydient-workflow-tooling-unofficial"))
from graydient_builder import GraydientWorkflow, lint_workflow  # noqa: E402

HF_H3 = "https://huggingface.co/Comfy-Org/MiniMax-H3/resolve/main/"
UNET = "minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors"
TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
VIDEO_VAE = "minimax_h3_video_vae_int8_convrot.safetensors"
AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
PACK = "https://github.com/UnlimitedEditing/ComfyUI-RealitaStream"
AUDIO_UTILS = "https://github.com/UnlimitedEditing/unlimitededting-comfy-audio-utils"

# The runner image ships a cu128 torch, which ComfyUI warns is very slow on newer GPUs. Same cu130 wheels as the
# omni-pih3-cu130 workflow, for the runner's Python 3.12.
CU130 = [f"https://download.pytorch.org/whl/cu130/{pkg}%2Bcu130-cp312-cp312-manylinux_2_28_x86_64.whl"
         for pkg in ("torch-2.11.0", "torchvision-0.26.0", "torchaudio-2.11.0")]

DEFAULT_PROMPT = ('A person looks into the camera in a softly lit room and speaks in a warm, clear voice. '
                  'ACTION 68: they smile and say "Hello there, it is good to see you." '
                  'ACTION 56: they lean in and say "I have something to show you."')

# the verified recipe (2026-12-13): every ACTION has a quoted line, so no beat is left for the model to fill
EXAMPLE_PROMPT = ('A woman in a teal field shirt stands in a desert canyon camp at sunset and speaks in a calm, warm voice. '
                  'ACTION: she looks at the camera and says "We finally made it to the camp." '
                  'ACTION: she crouches down and says "The river is two miles north of here." '
                  'ACTION: she stands up, smiles and says "We should leave at first light."')

PROMPT_HELP = ('Scene first (who, where, how they sound), then one ACTION: per beat, and give EVERY beat a spoken line in '
               'double quotes if it should be spoken; a beat without one gets quiet ambience and no speech. About 6 to 9 words per beat (3.5 s). The quotes are '
               'turned into dialogue tags for you; do not type angle brackets. Do not write "stay quiet" instructions, '
               'they can be read aloud. Set length to about 85 per beat. Example, with /length:243: ' + EXAMPLE_PROMPT)


class Graph:
    """One description of each node, serialised to both the UI graph and the API graph."""

    def __init__(self):
        self.nodes, self.api, self.links = [], {}, []

    def node(self, class_type, widgets=(), sockets=(), outputs=(), extra_widgets=()):
        """widgets: [(name, type, value)], value may be a link (node_id, slot) for a converted widget.
        sockets: [(name, type, (node_id, slot))]. extra_widgets: UI-only values by position {after_name: value}."""
        nid = len(self.nodes) + 1
        std_inputs, api_inputs, values = [], {}, []
        extra = dict(extra_widgets)
        for name, kind, src in sockets:
            std_inputs.append({"name": name, "type": kind, "link": self._link(src, nid, len(std_inputs), kind)})
            api_inputs[name] = [str(src[0]), src[1]]
        for name, kind, value in widgets:
            if isinstance(value, tuple):
                std_inputs.append({"name": name, "type": kind, "widget": {"name": name},
                                   "link": self._link(value, nid, len(std_inputs), kind)})
                api_inputs[name] = [str(value[0]), value[1]]
                values.append(0 if kind in ("INT", "FLOAT") else "")
            else:
                api_inputs[name] = value
                values.append(value)
            if name in extra:
                values.append(extra[name])
        self.nodes.append({"id": nid, "type": class_type, "pos": [340 * ((nid - 1) % 6), 320 * ((nid - 1) // 6)],
                           "size": [300, 260], "flags": {}, "order": nid - 1, "mode": 0, "inputs": std_inputs,
                           "outputs": [{"name": n, "type": t, "slot_index": i, "links": []} for i, (n, t) in enumerate(outputs)],
                           "properties": {"Node name for S&R": class_type}, "widgets_values": values})
        self.api[str(nid)] = {"class_type": class_type, "inputs": api_inputs, "_meta": {"title": class_type}}
        return nid

    def _link(self, src, dst, dst_slot, kind):
        link_id = len(self.links) + 1
        self.links.append([link_id, src[0], src[1], dst, dst_slot, kind])
        self.nodes[src[0] - 1]["outputs"][src[1]]["links"].append(link_id)
        return link_id

    def standard(self):
        return {"last_node_id": len(self.nodes), "last_link_id": len(self.links), "nodes": self.nodes,
                "links": self.links, "groups": [], "config": {}, "extra": {}, "version": 0.4}


def build(voice):
    name = "audio2ref-realita" if voice else "realita"
    description_file = os.path.join(HERE, f"{name}-description.txt")
    wf = GraydientWorkflow(
        name=name,
        # the human + agent description lives next to this script when it exists (audio2ref-realita)
        description=open(description_file, encoding="utf-8").read().strip() if os.path.isfile(description_file) else
                    ("Reference-to-video only: your picture shows who the character is, and your text sets the scene and action. "
                     "The picture is not used as the first frame, and there is no text-only mode. Attach or reply to a picture, "
                     "or a placeholder drawing is used. You can add up to three more pictures as image2, image3 and image4 "
                     "and name them that way in your text.\n\n"
                     "HOW TO WRITE THE PROMPT\nOne sentence for who, where and how they sound, then ACTION: lines in order. "
                     "Put each spoken line in double quotes. An ACTION with no quoted line is given quiet ambience and no speech "
                     "(no other sound effects there either); /slot1:0 lets H3 make that sound itself, which may include gibberish. "
                     "Use about 6 to 9 words per beat. The workflow turns your quotes into dialogue tags (as English), so do "
                     "not type angle brackets, and keep quotes for spoken words only. Avoid 'stays quiet' instructions, "
                     "they can be read aloud.\n\n"
                     "EXAMPLE, with /length:243 (10 s)\n" + EXAMPLE_PROMPT + "\n\n"
                     "Each beat lasts about 3.5 s, so set /length to about 85 per beat; the last beat holds to the end. "
                     "Makes video with sound, built on SenseNova-Realita and MiniMax-H3. "
                     "Long clips need a Max plan: 800 frames (33 s) at 640x960 took 167 s; /length above about 800 is refused."))
    g = Graph()
    unet = g.node("RealitaModelLoader", [("unet_name", "COMBO", UNET)], outputs=[("MODEL", "MODEL")])
    clip = g.node("CLIPLoader", [("clip_name", "COMBO", TEXT_ENCODER), ("type", "COMBO", "minimax"), ("device", "COMBO", "default")],
                  outputs=[("CLIP", "CLIP")])
    vae = g.node("VAELoader", [("vae_name", "COMBO", VIDEO_VAE)], outputs=[("VAE", "VAE")])
    audio_vae = g.node("VAELoader", [("vae_name", "COMBO", AUDIO_VAE)], outputs=[("VAE", "VAE")])
    sources = ("image1", "init_image_filename", "init_image_url")
    image = g.node("RealitaReferenceImage", [(n, "STRING", "") for n in sources], outputs=[("IMAGE", "IMAGE")])
    extras = [g.node("RealitaOptionalImage", [("image", "STRING", "")], outputs=[("IMAGE", "IMAGE")]) for _ in range(3)]
    prompt = g.node("RealitaSplitPromptTagged", [("prompt", "STRING", DEFAULT_PROMPT), ("tag_dialogue", "INT", 1), ("quiet", "INT", 0)],
                    outputs=[("scene_prompt", "STRING"), ("motion_prompts", "STRING")])
    settings = g.node("RealitaSettings", [("width", "INT", 640), ("height", "INT", 640), ("frames", "INT", 124)],
                      outputs=[("width", "INT"), ("height", "INT"), ("length", "INT")])

    sockets = [("clip", "CLIP", (clip, 0)), ("vae", "VAE", (vae, 0)), ("audio_vae", "VAE", (audio_vae, 0)),
               ("ref_images.ref_image_0", "IMAGE", (image, 0))]
    sockets += [(f"ref_images.ref_image_{i}", "IMAGE", (node, 0)) for i, node in enumerate(extras, 1)]
    if voice:
        loader = g.node("Load Audio Any", [("audio_source", "STRING", ""), ("audio_source_alt", "STRING", ""),
                                           ("audio_source_filename", "STRING", "")], outputs=[("audio", "AUDIO")])
        sockets.append(("ref_audios.ref_audio_0", "AUDIO", (loader, 0)))
    cond = g.node("MiniMaxH3ReferenceToVideo",
                  [("prompt", "STRING", (prompt, 0)), ("width", "INT", (settings, 0)), ("height", "INT", (settings, 1)),
                   ("length", "INT", (settings, 2)), ("ref_image_size", "COMBO", "match")],
                  sockets=sockets, outputs=[("positive", "CONDITIONING"), ("latent", "LATENT")])
    shift = g.node("MiniMaxH3SigmaShift", [("shift_video", "FLOAT", 5.0), ("shift_audio", "FLOAT", 3.0)],
                   sockets=[("model", "MODEL", (unet, 0))], outputs=[("MODEL", "MODEL")])
    sigmas = g.node("BasicScheduler", [("scheduler", "COMBO", "simple"), ("steps", "INT", 4), ("denoise", "FLOAT", 1.0)],
                    sockets=[("model", "MODEL", (shift, 0))], outputs=[("SIGMAS", "SIGMAS")])
    sampler = g.node("RealitaStreamingSampler",
                     [("motion_prompts", "STRING", (prompt, 1))],
                     sockets=[("clip", "CLIP", (clip, 0))], outputs=[("SAMPLER", "SAMPLER")])
    guider = g.node("BasicGuider", sockets=[("model", "MODEL", (shift, 0)), ("conditioning", "CONDITIONING", (cond, 0))],
                    outputs=[("GUIDER", "GUIDER")])
    noise = g.node("RandomNoise", [("noise_seed", "INT", 42)], outputs=[("NOISE", "NOISE")],
                   extra_widgets={"noise_seed": "randomize"})
    # beats with no quoted line get quiet ambience locked into the audio latent, so H3 cannot invent speech there
    lock = g.node("RealitaLockSilentAudio", [("prompt", "STRING", (prompt, 1)), ("enable", "INT", 1)],
                  sockets=[("latent", "LATENT", (cond, 1)), ("audio_vae", "VAE", (audio_vae, 0))],
                  outputs=[("LATENT", "LATENT")])
    sample = g.node("SamplerCustomAdvanced",
                    sockets=[("noise", "NOISE", (noise, 0)), ("guider", "GUIDER", (guider, 0)),
                             ("sampler", "SAMPLER", (sampler, 0)), ("sigmas", "SIGMAS", (sigmas, 0)),
                             ("latent_image", "LATENT", (lock, 0))],
                    outputs=[("output", "LATENT"), ("denoised_output", "LATENT")])
    frames = g.node("VAEDecode", sockets=[("samples", "LATENT", (sample, 0)), ("vae", "VAE", (vae, 0))],
                    outputs=[("IMAGE", "IMAGE")])
    sound = g.node("VAEDecodeAudio", sockets=[("samples", "LATENT", (sample, 0)), ("vae", "VAE", (audio_vae, 0))],
                   outputs=[("AUDIO", "AUDIO")])
    video = g.node("CreateVideo", [("fps", "FLOAT", 24.0), ("bit_depth", "INT", 8)],
                   sockets=[("images", "IMAGE", (frames, 0)), ("audio", "AUDIO", (sound, 0))], outputs=[("VIDEO", "VIDEO")])
    g.node("SaveVideo", [("filename_prefix", "STRING", name), ("format", "COMBO", "auto"), ("codec", "COMBO", "auto")],
           sockets=[("video", "VIDEO", (video, 0))], outputs=[("video", "VIDEO")])

    def field(node_id, input_name, local, index, default, help_text, minimum=None, maximum=None):
        wf.add_field_mapping(node_id=node_id, node_input_name=input_name, local_field=local, node_input_index=index,
                             node_name=g.api[str(node_id)]["class_type"], default_value=default, help_text=help_text,
                             minimum_value=minimum, maximum_value=maximum)

    field(prompt, "prompt", "prompt_positive", 0, DEFAULT_PROMPT, PROMPT_HELP)
    for index, source in enumerate(sources):
        field(image, source, source, index, "", "Reference picture of the character (not the first frame).")
    for n, node in enumerate(extras, 2):
        field(node, "image", f"image{n}", 0, "", f"Optional reference picture {n}. Call it image{n} in your text.")
    if voice:
        field(loader, "audio_source", "init_audio_url", 0, "", "Voice reference clip. Not delivered over the API: use /audio1:URL.")
        field(loader, "audio_source_alt", "audio1", 1, "", "Voice reference clip (a few seconds of speech). Over the API send /audio1:URL.")
        field(loader, "audio_source_filename", "init_audio_filename", 2, "", "Voice reference clip, as a file name from an attached or replied-to audio.")
    field(settings, "width", "width", 0, 640, "Width, rounded to a multiple of 32.")
    field(settings, "height", "height", 1, 640, "Height, rounded to a multiple of 32.")
    # Measured 2026-12-12 on a 5090 (audio2ref-realita v17): 640x960 = ~2.5 s per 17-frame chunk + ~35 s decode,
    # 800 frames -> Prompt executed 167 s, delivered on Max. 768x1152 x 800 frames (3.7 s/chunk) timed out at
    # 372 s elapsed: a cold runner spends ~130-200 s on the cu130 wheels before ComfyUI starts. /length:999 and
    # /length:1000 are refused at submit ("unknown `/length:N`"), /length:800 is accepted.
    field(settings, "frames", "length", 2, 124,
          "Frames at 24 fps, rounded up to the 17k+5 grid: 124 (5 s), 243 (10 s), 481 (20 s), 804 (33.5 s). "
          "/length above about 800 is refused by the platform. Cost grows with frames x size: 800 frames at 640x960 "
          "took 167 s (Max plan); 800 at 768x1152 timed out even on Max. Split ACTION lines to fill the length.", 22)
    field(lock, "enable", "slot1", 1, 1,
          "1 (default): an ACTION with no quoted line is given quiet ambience instead of generated sound, so no gibberish. "
          "0: H3 makes the sound there itself (footsteps and other effects, but it may invent speech).", 0, 1)
    field(noise, "noise_seed", "seed", 0, 42, "Random seed.")

    wf.add_concept_mapping("https://huggingface.co/Comfy-Org/SenseNova-Realita/resolve/main/diffusion_models/" + UNET,
                           "diffusion_models/" + UNET)
    for folder, filename in (("text_encoders", TEXT_ENCODER), ("vae", VIDEO_VAE), ("vae", AUDIO_VAE)):
        wf.add_concept_mapping(f"{HF_H3}{folder}/{filename}", f"{folder}/{filename}")
    for wheel in CU130:
        wf.add_pip_requirement(wheel)
    wf.add_github_requirement(PACK)
    if voice:
        wf.add_github_requirement(AUDIO_UTILS)
    wf.set_flag("supports_txt2vid", False)
    wf.set_flag("supports_txt2img", False)
    wf.set_flag("split_prompt_pos_neg", False)
    wf.set_flag("supports_img2vid", True)
    wf.set_flag("install_detected_nodes", False)
    wf.avg_elapsed = 150
    wf.set_workflows(g.standard(), g.api)
    # The linter's schema only lists autogrow slot 0. Slots 1-3 were checked against ComfyUI c21722a
    # (MiniMaxH3ReferenceToVideo, up to 9 ref_images). Bypass for those keys only.
    errors = [i for i in lint_workflow(wf.to_dict())[1] if i.level == "ERROR"]
    unexpected = [i for i in errors if not any(f"input 'ref_images.ref_image_{n}'" in i.message for n in (1, 2, 3))]
    assert not unexpected, [i.message for i in unexpected]
    wf.save(os.path.join(HERE, f"GraydientWorkflow-{name}-v1.json"), force=True)


for with_voice in (False, True):
    build(with_voice)
