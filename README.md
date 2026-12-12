# ComfyUI-RealitaStream

[SenseNova-Realita V1.0](https://huggingface.co/sensenova/SenseNova-Realita-V1.0) streaming on ComfyUI builds that
don't ship [PR #18366](https://github.com/Comfy-Org/ComfyUI/pull/18366) yet (tested on v0.38.0).
A temporary pack: retire it once core includes the support.

## Nodes

| Node | Does |
|---|---|
| Realita Model Loader | Loads the Realita transformer as an H3 model with the streaming forward path |
| Realita Split Prompt | `scene ACTION: ... ACTION 51: ...` into scene and motion prompts |
| Realita Reference Image | The main picture, from `image1`, a replied-to file or a URL; placeholder if none |
| Realita Optional Reference Image | An extra reference picture; blank outputs nothing |
| Realita Settings | Size (multiples of 32, 0 = 640) and length in frames at 24 fps, on H3's 17k+5 grid (default 124, no maximum) |
| Realita Streaming Sampler | Block-causal chunk sampler with an int8 KV cache |

Use `simple`, 4 steps, `MiniMaxH3SigmaShift` 5 / 3, `BasicGuider` (cfg 1).

An `ACTION` number is the frames it plays (default 85, switches land on 17-frame chunks).

## Weights

- `diffusion_models/`: `minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors` from `Comfy-Org/SenseNova-Realita`
- Text encoder and VAEs: stock files from `Comfy-Org/MiniMax-H3`

## Graydient

`graydient/gen_realita.py` writes the two backup JSONs, `realita` (image only) and `audio2ref-realita` (image + voice
clip; called `realita-voice` up to v15), using
`graydient-workflow-tooling-unofficial`.

## Status

- CPU tests with a tiny model match the PR's output (about 1e-6) on v0.38.0.
- Parameter names and shapes match the published INT8 weight file.
- Both graphs pass ComfyUI v0.38.0 prompt validation.
- **Not yet run on a GPU with the real weights.** Timing, VRAM and output quality are unknown.
- Driving audio (RefA2V) is not wired up.

## Credits and licence

`realita_h3_model.py` is derived from ComfyUI (GPL-3.0), including kijai's PR #18366; the streaming design is from
OpenSenseNova/SenseNova-Realita (Apache-2.0). This pack is GPL-3.0-or-later. Model weights are under the
MiniMax H3 Community License.
